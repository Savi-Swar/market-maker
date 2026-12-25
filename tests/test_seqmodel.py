"""Sequence model: windows by hand, numpy inference against PyTorch, learning a lagged
pattern, no reads past the training cut, and the online window against the offline one."""

from __future__ import annotations

import dataclasses
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from market_maker import main
from market_maker.book import Book
from market_maker.config import Config, make_agents, make_fair
from market_maker.events import Add, Delete, Event, Gap, Side
from market_maker.fairvalue import SeqModel
from market_maker.features import FeatureConfig, build_rows, feature_names
from market_maker.ml import (
    Standardizer,
    block_bootstrap,
    choose_lambda,
    evaluate,
    hit_rate,
    r2_vs_zero,
    ridge_fit,
    to_arrays,
)
from market_maker.seqmodel import (
    SeqConfig,
    SeqSpec,
    evaluate_seq,
    fit_seq,
    gather,
    need_gap,
    seq_gap_us,
    window_ends,
)
from tests.test_fairvalue import _flow
from tests.test_features import LOT, SEC, snap

torch = pytest.importorskip("torch")

STEP = 200_000
FEATURES = {"sample_us": STEP, "horizons_us": [SEC, 2 * SEC], "windows_us": [SEC], "vol_window_us": SEC}
SMALL = SeqConfig(window=12, conv_channels=8, kernel=3, hidden=16, epochs=12, batch=128, lr=5e-3, threads=1)
NAMES = ("a", "b", "c")
# Smallest gap for these features and a 12-sample model: 2 s label + 1 s feature window + 11
# samples (2.2 s) = 5.2 s. The tests use 6 s (30 samples).
GAP = 6 * SEC
Data = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
Fitted = tuple[SeqSpec, Data, int, int]


def test_window_ends_by_hand() -> None:
    # rows:        0  1  2  3     4  5  6 | 7  8  9   (| = new segment; a sample is missing after row 3)
    ts = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9, 10], dtype=np.int64) * STEP
    seg = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    assert window_ends(ts, seg, 3, STEP).tolist() == [2, 3, 6, 9]
    assert window_ends(ts, seg, 4, STEP).tolist() == [3]
    assert window_ends(ts, seg, 1, STEP).tolist() == list(range(10))
    assert window_ends(ts[:2], seg[:2], 3, STEP).tolist() == []
    x = np.arange(20, dtype=np.float64).reshape(10, 2)
    assert gather(x, np.array([3]), 3).tolist() == [[[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]]


def lagged(n: int = 6000, seed: int = 1) -> Data:
    """Labels that depend on features 3 and 6 samples back and on nothing in the current row."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y0 = np.zeros(n)
    y0[6:] = x[3:-3, 0] + 0.5 * x[:-6, 1]
    y = np.stack([y0 + 0.3 * rng.normal(size=n), rng.normal(size=n)], axis=1)
    ts = np.arange(n, dtype=np.int64) * STEP
    return x, y, ts, np.zeros(n, dtype=np.int64)


def fit_at_4000(data: Data) -> Fitted:
    """A model trained up to sample 4000 (800 s), and the first split it may be scored at: its
    last training row is sample 3990 (798 s), so the split is a gap later, sample 4020."""
    cut = int(data[2][4000])
    spec = fit_seq(*data, cut, GAP, NAMES, FEATURES, SMALL)
    return spec, data, cut, cut - 2 * SEC + GAP


@pytest.fixture(scope="module")
def trained() -> Fitted:
    return fit_at_4000(lagged())


def test_numpy_inference_equals_pytorch(trained: Fitted) -> None:
    spec, (x, _, ts, seg), _, _ = trained
    a = {k: torch.tensor(v, dtype=torch.float64) for k, v in spec.arrays().items()}
    conv = torch.nn.Conv1d(3, SMALL.conv_channels, SMALL.kernel).double()
    gru = torch.nn.GRU(SMALL.conv_channels, SMALL.hidden, batch_first=True).double()
    head = torch.nn.Linear(SMALL.hidden, 2).double()
    with torch.no_grad():
        conv.weight.copy_(a["conv_w"])
        conv.bias.copy_(a["conv_b"])
        gru.weight_ih_l0.copy_(a["w_ih"])
        gru.weight_hh_l0.copy_(a["w_hh"])
        gru.bias_ih_l0.copy_(a["b_ih"])
        gru.bias_hh_l0.copy_(a["b_hh"])
        head.weight.copy_(a["head_w"])
        head.bias.copy_(a["head_b"])
        w = gather(x, window_ends(ts, seg, spec.window, STEP)[:500], spec.window)
        z = (torch.tensor(w) - a["mean"]) / a["scale"]
        _, h = gru(torch.relu(conv(z.transpose(1, 2))).transpose(1, 2))
        want = (head(h[-1]) * a["y_scale"]).numpy()
    got = spec.predict(w)
    assert got.shape == (500, 2) and float(np.abs(want).max()) > 0.1
    assert np.allclose(got, want, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="expected"):
        spec.predict(w[:, :-1, :])


def test_learns_a_lagged_pattern_that_a_ridge_on_the_current_row_cannot(trained: Fitted) -> None:
    spec, data, cut, split = trained
    out = evaluate_seq(spec, *data, split, GAP, NAMES, FEATURES, block_us=20 * SEC, reps=200)
    h1, h2 = out["horizons"]["1s"], out["horizons"]["2s"]
    # test windows end at samples 4020..5999; the ridge is fitted on samples 0..3990, the
    # rows a gap or more before the split, which are the model's own training rows
    assert out["test_windows"] == 1980 and out["train_rows"] == 3991
    assert h1["seq_r2"] > 0.6 and abs(h1["ridge_r2"]) < 0.05, h1
    lo, hi = h1["seq_minus_ridge_r2_ci95"]
    assert 0.5 < lo <= h1["seq_minus_ridge_r2"] <= hi
    assert h2["seq_r2"] < 0.05  # the second label is noise: nothing to learn
    t = spec.trained
    assert t["until_ts"] == cut and t["val_start_ts"] < cut
    # The cut is at sample 4000 and the longest label is 2 s (10 samples), so the development
    # rows are samples 0..3990: the last one's label is read exactly at the cut.
    assert t["last_ts"] == cut - 2 * SEC and t["last_label_ts"] == cut
    assert (t["horizon_us"], t["gap_us"]) == (2 * SEC, GAP)
    # Validation is the last 20% of that time: samples 3192..3990, 799 windows. Fitting stops
    # a purge gap (6 s = 30 samples) before it: windows ending at samples 11..3161, 3,151.
    assert (t["fit_windows"], t["val_windows"]) == (3151, 799)
    # validation loss averages both labels; the noise one stays near 1, so 0.6 is the bar
    assert min(t["val_mse_by_epoch"]) < 0.6 * t["val_mse_zero"] and t["val_skill"] > 0.4


def test_a_model_fitted_to_noise_reports_no_skill() -> None:
    x, y, ts, seg = lagged(n=3000, seed=2)
    noise = np.random.default_rng(5).normal(size=y.shape)
    spec = fit_seq(x, noise, ts, seg, int(ts[-1]) + 1, GAP, NAMES, FEATURES, SMALL)
    t = spec.trained
    assert abs(t["val_skill"]) < 0.03, t["val_skill"]
    assert t["val_skill"] == pytest.approx(1 - min(t["val_mse_by_epoch"]) / t["val_mse_zero"])


def test_training_reads_no_row_whose_label_is_read_after_the_cut(trained: Fitted) -> None:
    spec, (x, y, ts, seg), cut, _ = trained
    late = ts + 2 * SEC > cut  # the longest label of these rows is read after the cut
    assert (late & (ts < cut)).sum() == 9  # samples 3991..3999: before the cut, label after it
    x2, y2 = x.copy(), y.copy()
    x2[late] = 1e6
    y2[late] = -1e6
    again = fit_seq(x2, y2, ts, seg, cut, GAP, NAMES, FEATURES, SMALL)
    assert strip(again) == strip(spec)
    # the row whose label is read exactly at the cut is inside: changing it changes the result
    y3 = y.copy()
    y3[ts + 2 * SEC == cut] += 50.0
    edge = fit_seq(x, y3, ts, seg, cut, GAP, NAMES, FEATURES, SMALL)
    assert edge.trained["val_mse_by_epoch"] != spec.trained["val_mse_by_epoch"]
    with pytest.raises(ValueError, match="too few windows"):
        fit_seq(x, y, ts, seg, int(ts[50]), GAP, NAMES, FEATURES, SMALL)


def strip(s: SeqSpec) -> SeqSpec:
    return dataclasses.replace(s, trained={k: v for k, v in s.trained.items() if k != "seconds"})


def test_the_gap_counts_the_label_the_feature_window_and_the_models_own_window(trained: Fitted) -> None:
    """DECISIONS D-20 for this model: a training label must be read before anything a later
    row reads, and a later row reads its 12 samples, the oldest with its 1 s feature window."""
    spec, (x, y, ts, seg), cut, split = trained
    assert seq_gap_us(FEATURES, 12) == 2 * SEC + SEC + 11 * STEP == 5_200_000
    assert seq_gap_us(FEATURES, 1) == 3 * SEC  # a one-sample model: the linear models' gap
    assert seq_gap_us({**FEATURES, "vol_window_us": 4 * SEC}, 12) == 8_200_000
    need_gap(5_200_000, FEATURES, 12)
    for gap in (5_199_999, 3 * SEC, 2 * SEC + 11 * STEP):  # each leaves one of the three parts out
        with pytest.raises(ValueError, match=r"plus the model's 12 samples \(5.2 s\)"):
            need_gap(gap, FEATURES, 12)
    with pytest.raises(ValueError, match="plus the model's 12 samples"):
        fit_seq(x, y, ts, seg, cut, 5 * SEC, NAMES, FEATURES, SMALL)
    with pytest.raises(ValueError, match="plus the model's 12 samples"):
        evaluate_seq(spec, x, y, ts, seg, split, 5 * SEC, NAMES, FEATURES)
    # with a wider model the same gap is too small
    with pytest.raises(ValueError, match=r"plus the model's 20 samples \(6.8 s\)"):
        fit_seq(x, y, ts, seg, cut, GAP, NAMES, FEATURES, dataclasses.replace(SMALL, window=20))


def test_a_model_is_scored_only_a_gap_after_its_last_training_row(trained: Fitted) -> None:
    """The split the ridge is given also binds the model: its cut must not be after the split,
    and its last training row must be a gap or more before it."""
    spec, (x, y, ts, seg), cut, split = trained
    last = spec.trained["last_ts"]
    assert (last, split) == (cut - 2 * SEC, cut - 2 * SEC + GAP)
    args = (GAP, NAMES, FEATURES, 20 * SEC, 5)
    assert evaluate_seq(spec, x, y, ts, seg, split, *args)["test_windows"] == 1980
    with pytest.raises(ValueError, match="less than the gap before the split"):
        evaluate_seq(spec, x, y, ts, seg, split - 1, *args)
    with pytest.raises(ValueError, match="less than the gap before the split"):
        evaluate_seq(spec, x, y, ts, seg, cut, *args)  # split at the training cut itself
    with pytest.raises(ValueError, match="after the split"):
        evaluate_seq(spec, x, y, ts, seg, cut - 1, *args)
    # with a longer gap the same split is too early again
    with pytest.raises(ValueError, match="less than the gap before the split"):
        evaluate_seq(spec, x, y, ts, seg, split, GAP + 1, *args[1:])
    # the cut itself may sit on the split (the last row before it can be much earlier)
    at = dataclasses.replace(spec, trained={**spec.trained, "until_ts": split})
    assert evaluate_seq(at, x, y, ts, seg, split, *args)["test_windows"] == 1980
    past = dataclasses.replace(spec, trained={**spec.trained, "until_ts": split + 1})
    with pytest.raises(ValueError, match="after the split"):
        evaluate_seq(past, x, y, ts, seg, split, *args)
    # a model file that does not say where its training ended is not scored
    blank = dataclasses.replace(spec, trained={})
    with pytest.raises(ValueError, match="after the split"):
        evaluate_seq(blank, x, y, ts, seg, split, *args)
    no_last = dataclasses.replace(spec, trained={"until_ts": cut})
    with pytest.raises(ValueError, match="less than the gap before the split"):
        evaluate_seq(no_last, x, y, ts, seg, split, *args)
    # a split after the last row, or before any row a gap away, leaves nothing to score
    with pytest.raises(ValueError, match="nothing to score: 6000 training rows, 0 test windows"):
        evaluate_seq(spec, x, y, ts, seg, int(ts[-1]) + GAP + 1, *args)


def test_rows_that_are_not_the_models_are_refused(trained: Fitted) -> None:
    spec, (x, y, ts, seg), _, split = trained
    args = (20 * SEC, 5)
    with pytest.raises(ValueError, match="feature names are not the model's"):
        evaluate_seq(spec, x, y, ts, seg, split, GAP, ("b", "a", "c"), FEATURES, *args)
    with pytest.raises(ValueError, match="feature names are not the model's"):
        evaluate_seq(spec, x[:, :2], y, ts, seg, split, GAP, NAMES, FEATURES, *args)
    for other in (
        {**FEATURES, "horizons_us": [2 * SEC, SEC]},  # label columns in another order
        {**FEATURES, "windows_us": [SEC // 2]},  # other feature windows
        {**FEATURES, "sample_us": STEP // 2},  # another clock
        {**FEATURES, "depth_n": 3},  # a field the model's config does not have
    ):
        with pytest.raises(ValueError, match="feature config is not the model's"):
            evaluate_seq(spec, x, y, ts, seg, split, GAP, NAMES, other, *args)
    # a tuple where the model file has a list is the same config
    same = {**FEATURES, "horizons_us": (SEC, 2 * SEC), "windows_us": (SEC,)}
    assert evaluate_seq(spec, x, y, ts, seg, split, GAP, NAMES, same, *args)["test_windows"] == 1980
    with pytest.raises(ValueError, match="labels do not match the model's horizons"):
        evaluate_seq(spec, x, y[:, :1], ts, seg, split, GAP, NAMES, FEATURES, *args)
    # rows out of time order: the split and the windows mean nothing
    swap = np.r_[3000:6000, 0:3000]
    with pytest.raises(ValueError, match="not in time order"):
        evaluate_seq(spec, x[swap], y[swap], ts[swap], seg, split, GAP, NAMES, FEATURES, *args)
    with pytest.raises(ValueError, match="not in time order"):
        fit_seq(x[swap], y[swap], ts[swap], seg, split, GAP, NAMES, FEATURES, SMALL)
    with pytest.raises(ValueError, match="feature columns do not match"):
        fit_seq(x, y, ts, seg, split, GAP, ("a", "b"), FEATURES, SMALL)
    with pytest.raises(ValueError, match="horizons"):
        fit_seq(x, y[:, :1], ts, seg, split, GAP, NAMES, FEATURES, SMALL)
    with pytest.raises(ValueError, match=r"2 samples is shorter than the kernel \(3\)"):
        fit_seq(x, y, ts, seg, split, GAP, NAMES, FEATURES, dataclasses.replace(SMALL, window=2))


def mixed(n: int = 6000, seed: int = 11) -> Data:
    """Two labels that differ: each has a lagged part (for the sequence model) and a part in
    the current row (for the ridge), on different features."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y0 = 0.6 * x[:, 2] + 0.3 * rng.normal(size=n)
    y0[6:] += x[3:-3, 0]
    y1 = -0.8 * x[:, 0] + 0.3 * rng.normal(size=n)
    y1[4:] += 0.7 * x[:-4, 1]
    ts = np.arange(n, dtype=np.int64) * STEP
    return x, np.stack([y0, y1], axis=1), ts, np.zeros(n, dtype=np.int64)


@pytest.fixture(scope="module")
def fitted() -> Fitted:
    return fit_at_4000(mixed())


def test_the_evaluation_table_recomputed_by_hand(fitted: Fitted) -> None:
    """Every number `evaluate_seq` prints, from the pieces: the model's forecasts on the test
    windows, and a ridge standardized and fitted on the rows a gap before the split with the
    penalty walk-forward picks inside them."""
    spec, (x, y, ts, seg), _, split = fitted
    block, reps = 20 * SEC, 40
    out = evaluate_seq(spec, x, y, ts, seg, split, GAP, NAMES, FEATURES, block_us=block, reps=reps)
    tr = ts + GAP <= split
    ends = np.flatnonzero(ts >= split)
    pred = spec.predict(gather(x, ends, spec.window))
    st = Standardizer.fit(x[tr])
    assert out["test_windows"] == len(ends) == 1980 and out["train_rows"] == int(tr.sum()) == 3991
    tables = {}
    for j, name in enumerate(["1s", "2s"]):
        yte, sp = y[ends, j], pred[:, j]
        lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], GAP)
        w, b = ridge_fit(st(x[tr]), y[tr, j], lam)
        rp = st(x[ends]) @ w + b
        want = {
            "seq_r2": r2_vs_zero(yte, sp),
            "seq_r2_ci95": block_bootstrap(
                ts[ends], lambda i, yte=yte, sp=sp: r2_vs_zero(yte[i], sp[i]), block, reps
            ),
            "seq_hit": hit_rate(yte, sp),
            "ridge_r2": r2_vs_zero(yte, rp),
            "ridge_hit": hit_rate(yte, rp),
            "ridge_lambda": lam,
            "ridge_lambda_folds": folds,
            "seq_minus_ridge_r2": r2_vs_zero(yte, sp) - r2_vs_zero(yte, rp),
            "seq_minus_ridge_r2_ci95": block_bootstrap(
                ts[ends],
                lambda i, yte=yte, sp=sp, rp=rp: r2_vs_zero(yte[i], sp[i]) - r2_vs_zero(yte[i], rp[i]),
                block,
                reps,
            ),
        }
        got = out["horizons"][name]
        assert sorted(got) == sorted(want)
        for k, v in want.items():
            assert got[k] == pytest.approx(v, rel=1e-12, abs=1e-12), (name, k)
        assert folds == 4
        tables[name] = want
    a, b2 = tables["1s"], tables["2s"]
    # the case tells the fields apart: the two horizons differ, and so do the two models
    assert abs(a["seq_r2"] - b2["seq_r2"]) > 0.005 and abs(a["ridge_r2"] - b2["ridge_r2"]) > 0.02
    assert abs(a["seq_hit"] - a["ridge_hit"]) > 0.02 and a["seq_r2_ci95"] != a["seq_minus_ridge_r2_ci95"]
    assert a["seq_minus_ridge_r2"] > 0.1 and a["seq_r2"] > a["ridge_r2"] > 0.1


def test_the_ridge_beside_the_model_is_the_baseline_commands_ridge(fitted: Fitted) -> None:
    """Labels that are linear in the current row: the ridge must get all of it. A fixed penalty
    of 1.0 (times the row count) halves the weights and showed the sequence model "beating"
    ridge on a plain linear relation."""
    spec, (x, _, ts, seg), _, split = fitted
    rng = np.random.default_rng(21)
    lin = x @ np.array([0.5, -0.3, 0.2])
    y = np.stack([lin + 0.3 * rng.normal(size=len(x)), -lin + 0.3 * rng.normal(size=len(x))], axis=1)
    out = evaluate_seq(spec, x, y, ts, seg, split, GAP, NAMES, FEATURES, block_us=20 * SEC, reps=5)
    base = evaluate(x, y, ts, split, GAP, ["1s", "2s"], block_us=20 * SEC, reps=5)
    assert out["train_rows"] == base["train_rows"] and out["test_windows"] == base["test_rows"]
    tr, te = ts + GAP <= split, ts >= split
    for j, name in enumerate(["1s", "2s"]):
        got, want = out["horizons"][name], base["horizons"][name]
        assert got["ridge_r2"] == pytest.approx(want["ridge_r2"], rel=1e-12)
        assert got["ridge_hit"] == want["ridge_hit"]
        assert (got["ridge_lambda"], got["ridge_lambda_folds"]) == (want["lambda"], want["lambda_folds"])
        assert got["ridge_lambda"] < 1.0
        # and that ridge is least squares to within a hair
        a = np.c_[x[tr], np.ones(int(tr.sum()))]
        coef = np.linalg.lstsq(a, y[tr, j], rcond=None)[0]
        ols = r2_vs_zero(y[te, j], np.c_[x[te], np.ones(int(te.sum()))] @ coef)
        assert ols > 0.55 and abs(got["ridge_r2"] - ols) < 0.005, (got["ridge_r2"], ols)


def test_the_ridges_scaler_and_penalty_come_from_before_the_split(fitted: Fitted) -> None:
    spec, (x, y, ts, seg), _, split = fitted
    x2, y2 = x.copy(), y.copy()
    x2[ts >= split] = x2[ts >= split] * 3.0 + 2.0  # the test period has another level and spread
    out = evaluate_seq(spec, x2, y, ts, seg, split, GAP, NAMES, FEATURES, block_us=20 * SEC, reps=5)
    tr, ends = ts + GAP <= split, np.flatnonzero(ts >= split)
    st = Standardizer.fit(x2[tr])
    lam, _ = choose_lambda(x2[tr], y[tr, 0], ts[tr], GAP)
    w, b = ridge_fit(st(x2[tr]), y[tr, 0], lam)
    want = r2_vs_zero(y[ends, 0], st(x2[ends]) @ w + b)
    assert out["horizons"]["1s"]["ridge_r2"] == pytest.approx(want, rel=1e-12)
    # rows inside the gap and after the split do not move the ridge: the same forecasts on
    # the same test features, whatever the labels there are
    y2[~tr] = 1.0 - 2.0 * y2[~tr]
    again = evaluate_seq(spec, x2, y2, ts, seg, split, GAP, NAMES, FEATURES, block_us=20 * SEC, reps=5)
    assert again["horizons"]["1s"]["ridge_lambda"] == lam
    assert again["horizons"]["1s"]["ridge_r2"] == pytest.approx(
        r2_vs_zero(y2[ends, 0], st(x2[ends]) @ w + b), rel=1e-12
    )


def test_scalers_are_fitted_on_fit_rows_only() -> None:
    """D-20: fitted on training data only, which here is the rows before the purge gap."""
    x, y, ts, seg = mixed(seed=12)
    cut = int(ts[4000])
    base = fit_seq(x, y, ts, seg, cut, GAP, NAMES, FEATURES, SMALL)
    val_start = base.trained["val_start_ts"]
    fit_rows = ts < val_start - GAP
    x2, y2 = x.copy(), y.copy()
    x2[~fit_rows] += 7.0  # purge rows, validation rows and everything later
    y2[~fit_rows] *= 5.0
    spec = fit_seq(x2, y2, ts, seg, cut, GAP, NAMES, FEATURES, SMALL)
    assert spec.trained["val_start_ts"] == val_start
    assert np.allclose(spec.mean, x[fit_rows].mean(axis=0), rtol=0, atol=1e-12)
    assert np.allclose(spec.scale, x[fit_rows].std(axis=0), rtol=0, atol=1e-12)
    assert np.allclose(spec.y_scale, y[fit_rows].std(axis=0), rtol=0, atol=1e-12)


def test_the_zero_forecast_loss_is_taken_on_the_validation_rows() -> None:
    x, y, ts, seg = mixed(seed=13)
    cut = int(ts[4000])
    y2 = y.copy()
    y2[3000:] *= 3.0  # validation labels are larger than fit labels
    spec = fit_seq(x, y2, ts, seg, cut, GAP, NAMES, FEATURES, SMALL)
    t = spec.trained
    val = (ts >= t["val_start_ts"]) & (ts + 2 * SEC <= cut)
    want = float(((y2[val] / np.asarray(spec.y_scale)) ** 2).mean())
    assert t["val_windows"] == int(val.sum()) and t["val_mse_zero"] == pytest.approx(want, rel=1e-9)


def test_the_subsample_is_drawn_from_the_whole_fit_period() -> None:
    """max_train under the number of fit windows: the windows of an epoch are a random draw.
    Here the oldest 1,000 rows carry no pattern (labels 0); a model fed only those learns
    nothing."""
    x, y, ts, seg = mixed(seed=14)
    y2 = y.copy()
    y2[:1000] = 0.0
    cfg = dataclasses.replace(SMALL, max_train=640, epochs=40, patience=40)
    t = fit_seq(x, y2, ts, seg, int(ts[4000]), GAP, NAMES, FEATURES, cfg).trained
    assert t["fit_windows"] > 3000 and t["val_skill"] > 0.3, t["val_skill"]


def test_a_constant_label_column_does_not_break_training() -> None:
    x, y, ts, seg = mixed(n=3000)
    y2 = y.copy()
    y2[:, 1] = 0.0
    spec = fit_seq(x, y2, ts, seg, int(ts[-1]) + 1, GAP, NAMES, FEATURES, SMALL)
    assert spec.y_scale[1] == 1.0 and np.isfinite(spec.trained["val_mse_by_epoch"]).all()


def test_stated_defaults() -> None:
    """The numbers the README and DECISIONS D-19 give."""
    c = SeqConfig()
    assert (c.window, c.conv_channels, c.kernel, c.hidden, c.epochs, c.val_frac) == (50, 16, 5, 32, 8, 0.2)
    assert Config().seq_horizon_s == 10
    sig = inspect.signature(SeqModel.__init__).parameters
    assert sig["clip_bps"].default == 5.0 and sig["max_age_us"].default == 1_000_000
    # the commands' default gap covers the default features and the default 50-sample model
    assert seq_gap_us(dataclasses.asdict(FeatureConfig()), 50) == 129_800_000


def test_command_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """fit-seq and eval-seq with nothing but the required arguments pass the stated defaults
    (the end-to-end test below holds each argument when it is given)."""
    import market_maker.seqmodel as sq

    seen: dict[str, tuple[object, ...]] = {}

    def fake_fit(*a: object) -> SeqSpec:
        cfg = a[8]
        assert isinstance(cfg, SeqConfig)
        seen["fit"] = (a[5], cfg.window, cfg.epochs, cfg.max_train, cfg.threads)
        raise SystemExit(0)

    def fake_eval(*a: object) -> dict[str, object]:
        seen["eval"] = a[6:]
        return {}

    monkeypatch.setattr(sq, "fit_seq", fake_fit)
    monkeypatch.setattr(sq, "evaluate_seq", fake_eval)
    monkeypatch.setattr(sq.SeqSpec, "load", staticmethod(lambda p: None))
    x, y, ts, seg = mixed(n=100)
    cfg = json.loads(json.dumps(dataclasses.asdict(FeatureConfig())))
    p = tmp_path / "f.npz"
    y3 = np.c_[y, y[:, :1]]  # three label columns, as the default config has three horizons
    np.savez(p, x=x, y=y3, ts=ts, seg=seg, x_names=list(NAMES), cfg=json.dumps(cfg))
    with pytest.raises(SystemExit):
        main(["fit-seq", str(p), "--out", str(tmp_path / "m.json"), "--until-unix", "10"])
    assert main(["eval-seq", str(p), "--model", "x", "--split-unix", "10"]) == 0
    assert seen["fit"] == (130 * SEC, 50, 8, 400_000, 0)
    assert seen["eval"] == (130 * SEC, NAMES, cfg, 3600 * SEC, 1000)
    # the default gap is the smallest for the default model (129.8 s for 50 samples): the real
    # fit_seq refuses it for a 52-sample model and takes it for 51 (and then finds no rows)
    monkeypatch.undo()
    with pytest.raises(ValueError, match=r"plus the model's 52 samples \(130.2 s\)"):
        main(["fit-seq", str(p), "--out", str(tmp_path / "m.json"), "--until-unix", "10", "--window", "52"])
    with pytest.raises(ValueError, match="no rows before the cut"):
        main(["fit-seq", str(p), "--out", str(tmp_path / "m.json"), "--until-unix", "10", "--window", "51"])
    assert not (tmp_path / "m.json").exists()


FCFG = FeatureConfig(
    sample_us=SEC // 5,
    windows_us=(SEC, 10 * SEC),
    horizons_us=(SEC, 2 * SEC),
    depth_n=2,
    vol_window_us=10 * SEC,
)
BOOK_GAP = 14 * SEC  # 2 s label + 10 s feature window + 7 samples of an 8-sample model = 13.4 s
FDICT = json.loads(json.dumps(dataclasses.asdict(FCFG)))  # as a model file holds it


def book_spec(seed: int, n: int = 3000) -> tuple[SeqSpec, list, np.ndarray, np.ndarray, np.ndarray]:  # type: ignore[type-arg]
    events = _flow(seed, n=n)
    x, y, ts, seg = to_arrays(list(build_rows(events, FCFG)))
    cfg = dataclasses.replace(SMALL, window=8, epochs=1)
    spec = fit_seq(x, y, ts, seg, int(ts.max()) + 1, BOOK_GAP, tuple(feature_names(FCFG)), FDICT, cfg)
    return spec, events, x, ts, seg


def test_online_window_is_the_offline_window() -> None:
    """Every offline training window reappears, value for value, as the online model's window
    at that sample time, and the online forecast equals the offline one."""
    spec, events, x, ts, seg = book_spec(3)
    ends = window_ends(ts, seg, spec.window, FCFG.sample_us)
    assert len(ends) > 200
    offline = {int(ts[i]): gather(x, np.array([i]), spec.window)[0] for i in ends}
    model = SeqModel(spec, SEC, clip_bps=1e9)
    seen = 0
    done: set[int] = set()
    for ev in events:
        model.on_event(ev)
        w = model.window()
        if w is None or w[0] in done or w[0] not in offline:
            continue
        assert w[0] <= ev.ts  # causal
        assert np.array_equal(np.asarray(w[1]), offline[w[0]])
        want = float(spec.predict(offline[w[0]][None])[0, 0])
        assert model.offset_bps(ev.ts, Book()) == pytest.approx(want, abs=1e-12)
        done.add(w[0])
        seen += 1
    assert seen == len(ends)


def test_seq_model_is_quiet_without_a_whole_window_and_after_a_gap(tmp_path: Path) -> None:
    spec, events, _, _, _ = book_spec(4, n=1500)
    model = SeqModel(spec, SEC)
    assert model.offset_bps(0, Book()) == 0.0 and model.stats["no_window"] == 1
    for ev in events:
        model.on_event(ev)
    assert model.window() is not None
    last = events[-1].ts
    far = SeqModel(spec, 2 * SEC, clip_bps=1e9)  # the model's second output
    for ev in events:
        far.on_event(ev)
    w = far.window()
    assert w is not None
    both = spec.predict(np.asarray([w[1]]))[0]
    assert both[0] != both[1] and far.offset_bps(last, Book()) == pytest.approx(float(both[1]), abs=1e-12)
    tight = SeqModel(spec, SEC, clip_bps=1e-12)
    for ev in events:
        tight.on_event(ev)
    assert abs(tight.offset_bps(last, Book())) == 1e-12 and tight.stats["clipped"] == 1
    assert model.offset_bps(last + 2 * SEC, Book()) == 0.0 and model.stats["stale"] == 1
    model.on_event(Gap(last, "test"))
    assert model.window() is None and model.offset_bps(last, Book()) == 0.0
    p = tmp_path / "seq.json"
    spec.save(p)
    assert SeqSpec.load(p) == spec
    with pytest.raises(ValueError, match="feature names"):
        SeqModel(dataclasses.replace(spec, names=("x", *spec.names[1:])), SEC)
    with pytest.raises(ValueError, match="horizon"):
        SeqModel(spec, 7 * SEC)
    cfg = Config(
        pairs=("btcusd",), fair_values=("micro", "seq"), seq_models={"btcusd": str(p)}, seq_horizon_s=1
    )
    fair = make_fair(cfg, "btcusd")
    assert list(fair) == ["micro", "seq"] and list(make_fair(cfg, "ethusd")) == ["micro"]
    assert [a.name for a in make_agents(cfg, "btcusd", fair)][-2:] == ["as:micro/l3", "as:seq/l3"]


def test_a_sample_exactly_max_age_old_is_still_used_and_is_forecast_once() -> None:
    spec, events, _, _, _ = book_spec(4, n=1500)
    m = SeqModel(spec, SEC, clip_bps=1e9)
    for ev in events:
        m.on_event(ev)
    w = m.window()
    assert w is not None
    want = float(spec.predict(np.asarray([w[1]]))[0, 0])
    assert want != 0.0
    assert m.offset_bps(w[0], Book()) == pytest.approx(want, abs=1e-12)
    assert m.offset_bps(w[0] + 1, Book()) == pytest.approx(want, abs=1e-12)
    assert m.offset_bps(w[0] + SEC, Book()) == pytest.approx(want, abs=1e-12)
    assert m.stats == {"samples": 1, "stale": 0, "clipped": 0, "no_window": 0}  # one forecast per sample
    assert m.offset_bps(w[0] + SEC + 1, Book()) == 0.0 and m.stats["stale"] == 1
    # what a session reports about the model: where it was trained, not the per-epoch losses
    r = m.report()
    assert "val_mse_by_epoch" not in r["trained"] and "val_mse_by_epoch" in spec.trained
    assert r["trained"]["val_skill"] == spec.trained["val_skill"] and r["horizon_us"] == SEC
    assert r["samples"] == 1 and r["stale"] == 1


def test_a_missing_sample_breaks_the_online_window() -> None:
    """While one side of the book is empty there is no mid and no sample. The model must not
    stitch the samples before and after into one window."""
    spec, _, _, _, _ = book_spec(5, n=1500)
    assert spec.window == 8
    model = SeqModel(spec, SEC)
    step = SEC // 5
    ev: list[Event] = [snap()]
    oid = 100
    for i in range(1, 16):  # 3 s of a two-sided book: a whole window
        ev.append(Add(i * step, oid, Side.BID, 95, LOT))
        oid += 1
    ev += [Delete(15 * step + 1, 3, Side.ASK, 102, 0), Delete(15 * step + 2, 4, Side.ASK, 103, 0)]
    ev.append(Add(17 * step + 1, oid, Side.ASK, 102, LOT))  # samples 16 and 17 had no mid
    for i in range(18, 30):
        ev.append(Add(i * step + 5, oid + i, Side.BID, 94, LOT))
    states: dict[int, bool] = {}
    for e in ev:
        model.on_event(e)
        if model.fb.latest is not None:
            states[model.fb.latest[0] // step] = model.window() is not None
    assert model.fb.stats["skipped"] == 2
    assert states[15] is True  # samples 8..15
    assert all(states[k] is False for k in range(18, 25)), states  # 18..24: fewer than 8 since the hole
    assert states[25] is True  # samples 18..25


def test_fit_seq_and_eval_seq_commands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The two commands on a features file in the default config (labels at 1, 10 and 60 s):
    the model file is what `fit_seq` gives for the arguments on the command line, and the
    score is what `evaluate_seq` gives."""
    n = 6000
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 3))
    y = np.stack([np.roll(x[:, 0], 3), np.roll(x[:, 1], 6), np.roll(x[:, 2], 2)], axis=1)
    y += 0.3 * rng.normal(size=(n, 3))
    ts = 1000 * SEC + np.arange(n, dtype=np.int64) * STEP  # 1000 s .. 2200 s
    seg = np.zeros(n, dtype=np.int64)
    fcfg = json.loads(json.dumps(dataclasses.asdict(FeatureConfig())))
    path, out = tmp_path / "f.npz", tmp_path / "m.json"
    np.savez(path, x=x, y=y, ts=ts, seg=seg, x_names=["a", "b", "c"], cfg=json.dumps(fcfg))
    args = ["--window", "12", "--epochs", "2", "--threads", "1", "--max-train", "2000", "--gap-s", "130"]
    assert main(["fit-seq", str(path), "--out", str(out), "--until-unix", "2000", *args]) == 0
    capsys.readouterr()
    got = SeqSpec.load(out)
    cfg = SeqConfig(window=12, epochs=2, threads=1, max_train=2000)
    want = fit_seq(x, y, ts, seg, 2000 * SEC, 130 * SEC, ("a", "b", "c"), fcfg, cfg)
    assert strip(got) == strip(want)
    t = got.trained
    # rows whose 60 s label is read by 2000 s: samples 0..4700 (1000 s .. 1940 s)
    assert (t["until_ts"], t["horizon_us"], t["gap_us"]) == (2000 * SEC, 60 * SEC, 130 * SEC)
    assert t["last_ts"] == 1940 * SEC and t["last_label_ts"] == 2000 * SEC
    # validation: the last 20% of 940 s, samples 3760..4700 (941 windows); fitting stops 130 s
    # (650 samples) before it: windows ending at samples 11..3109
    assert (t["fit_windows"], t["val_windows"]) == (3099, 941)
    assert t["config"]["window"] == 12 and t["config"]["epochs"] == 2 and len(t["val_mse_by_epoch"]) == 2
    assert t["config"]["max_train"] == 2000 and t["config"]["threads"] == 1
    assert got.horizons_us == (SEC, 10 * SEC, 60 * SEC) and got.names == ("a", "b", "c")

    # scored from 2070 s: the model's last training row (1940 s) is then a gap before the split
    score_args = ["--split-unix", "2070", "--gap-s", "130", "--block-s", "20", "--reps", "30"]
    assert main(["eval-seq", str(path), "--model", str(out), *score_args]) == 0
    shown = json.loads(capsys.readouterr().out)
    direct = evaluate_seq(
        got, x, y, ts, seg, 2070 * SEC, 130 * SEC, ("a", "b", "c"), fcfg, block_us=20 * SEC, reps=30
    )
    assert shown == json.loads(json.dumps(direct))
    # test rows are samples 5350..5999, every one with a whole window; training rows for the
    # ridge are those 130 s or more before the split, samples 0..4700 (the model's own)
    assert (shown["test_windows"], shown["train_rows"]) == (650, 4701)
    assert sorted(shown["horizons"]) == ["10s", "1s", "60s"]
    with pytest.raises(ValueError, match="after the split"):
        main(["eval-seq", str(path), "--model", str(out), "--split-unix", "1999", "--gap-s", "130"])
    with pytest.raises(ValueError, match="less than the gap before the split"):
        main(["eval-seq", str(path), "--model", str(out), "--split-unix", "2000", "--gap-s", "130"])
    # 60 s label + 60 s feature window + 11 samples = 122.2 s
    with pytest.raises(ValueError, match=r"plus the model's 12 samples \(122.2 s\)"):
        main(["eval-seq", str(path), "--model", str(out), "--split-unix", "2070", "--gap-s", "122"])
    with pytest.raises(ValueError, match=r"plus the model's 12 samples \(122.2 s\)"):
        main(
            [
                "fit-seq",
                str(path),
                "--out",
                str(tmp_path / "n.json"),
                "--until-unix",
                "2000",
                *args[:-1],
                "122",
            ]
        )
    assert not (tmp_path / "n.json").exists()
    # a features file that is not the model's: columns named in another order, or another config
    for key, val in (("x_names", ["b", "a", "c"]), ("cfg", json.dumps({**fcfg, "depth_n": 9}))):
        other = tmp_path / f"other-{key}.npz"
        np.savez(
            other,
            **{
                "x": x,
                "y": y,
                "ts": ts,
                "seg": seg,
                "x_names": ["a", "b", "c"],
                "cfg": json.dumps(fcfg),
                key: val,
            },
        )
        with pytest.raises(ValueError, match="not the model's"):
            main(["eval-seq", str(other), "--model", str(out), *score_args])
