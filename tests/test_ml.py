"""Phase 2 baselines on synthetic data with a known signal: split hygiene, recovery, metrics."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from market_maker import main
from market_maker.features import FeatureConfig
from market_maker.ml import (
    Standardizer,
    block_bootstrap,
    choose_lambda,
    evaluate,
    fit_linear,
    hit_rate,
    logistic_fit,
    min_gap_us,
    purged_split,
    r2_vs_zero,
    require_gap,
    ridge_fit,
    walk_forward,
)

SEC = 1_000_000


def synth(n: int = 4000, beta: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = beta * x[:, 0] + rng.normal(size=n)
    ts = np.arange(n, dtype=np.int64) * SEC
    return x, y[:, None], ts


def test_purged_split_and_walk_forward_leave_the_gap() -> None:
    ts = np.arange(100, dtype=np.int64) * SEC
    tr, te = purged_split(ts, 60 * SEC, gap_us=10 * SEC)
    assert ts[tr].max() + 10 * SEC <= 60 * SEC and ts[te].min() == 60 * SEC
    assert not (tr & te).any()
    folds = walk_forward(ts, 3, gap_us=5 * SEC)
    assert len(folds) == 3
    for a, b in folds:
        assert ts[a].max() + 5 * SEC <= ts[b].min()
    # each fold validates on its own part only: 25 rows, and no row validates twice
    assert [int(b.sum()) for _, b in folds] == [25, 25, 25]
    assert not (folds[0][1] & folds[1][1]).any() and not (folds[1][1] & folds[2][1]).any()


def test_a_split_never_shares_a_row_even_with_no_gap() -> None:
    ts = np.arange(100, dtype=np.int64) * SEC
    tr, te = purged_split(ts, 60 * SEC, gap_us=0)
    assert not (tr & te).any() and int(tr.sum()) == 60 and int(te.sum()) == 40
    assert ts[tr].max() == 59 * SEC and ts[te].min() == 60 * SEC
    for a, b in walk_forward(ts, 3, gap_us=0):
        assert not (a & b).any() and ts[a].max() < ts[b].min()
    with pytest.raises(ValueError, match="negative"):
        purged_split(ts, 60 * SEC, gap_us=-1)


def test_a_gap_under_the_longest_horizon_plus_window_is_refused() -> None:
    cfg = dataclasses.asdict(FeatureConfig())
    assert min_gap_us(cfg) == 120 * SEC  # 60 s label + 60 s window: the CLI default
    require_gap(120 * SEC, cfg)
    for gap in (0, 60 * SEC, 120 * SEC - 1):
        with pytest.raises(ValueError, match="under the longest horizon plus the longest window"):
            require_gap(gap, cfg)
    # the volatility window counts as a window, and each maximum is taken on its own
    odd = {"horizons_us": [5 * SEC, 30 * SEC], "windows_us": [SEC, 10 * SEC], "vol_window_us": 40 * SEC}
    assert min_gap_us(odd) == 70 * SEC
    odd["vol_window_us"] = SEC
    assert min_gap_us(odd) == 40 * SEC


def test_commands_refuse_a_small_gap(tmp_path: Path) -> None:
    x, y, ts = synth(400)
    cfg = dataclasses.asdict(FeatureConfig())
    path = tmp_path / "f.npz"
    np.savez(
        path, x=x, y=np.repeat(y, 3, axis=1), ts=ts, x_names=["a", "b", "c"], y_names=["1", "10", "60"],
        cfg=json.dumps(cfg),
    )  # fmt: skip
    with pytest.raises(ValueError, match="under the longest horizon"):
        main(["baseline", str(path), "--gap-s", "59"])
    with pytest.raises(ValueError, match="under the longest horizon"):
        main(
            [
                "fit-linear",
                str(path),
                "--out",
                str(tmp_path / "m.json"),
                "--until-unix",
                "300",
                "--gap-s",
                "0",
            ]
        )
    assert not (tmp_path / "m.json").exists()
    assert main(["baseline", str(path), "--reps", "20"]) == 0  # the default gap is accepted


def test_no_usable_fold_is_reported_not_hidden() -> None:
    x, y, ts = synth(400)
    assert choose_lambda(x, y[:, 0], ts, gap_us=10 * SEC)[1] == 4
    lam0, folds0 = choose_lambda(x, y[:, 0], ts, gap_us=1000 * SEC)  # the gap eats every fold
    assert (lam0, folds0) == (1e-4, 0)


def test_ridge_recovers_the_signal_and_r2_matches_theory() -> None:
    x, y, _ = synth(20000, beta=0.5)
    st = Standardizer.fit(x[:10000])
    w, b = ridge_fit(st(x[:10000]), y[:10000, 0], 1e-4)
    coef = w / st.scale
    assert abs(coef[0] - 0.5) < 0.03 and np.abs(coef[1:]).max() < 0.03
    pred = st(x[10000:]) @ w + b
    # population R^2 against zero: 0.25 / (0.25 + 1) = 0.2
    assert abs(r2_vs_zero(y[10000:, 0], pred) - 0.2) < 0.03


def test_logistic_gets_the_sign() -> None:
    x, y, _ = synth(6000, beta=2.0, seed=1)
    w, b = logistic_fit(x, (y[:, 0] > 0).astype(float), 1e-3)
    assert w[0] > 0 and abs(w[0]) > 5 * np.abs(w[1:]).max()
    assert hit_rate(y[:, 0], x @ w + b) > 0.8


def test_evaluate_finds_signal_and_none_where_there_is_none() -> None:
    x, y, ts = synth(6000, beta=0.5, seed=2)
    split = int(ts[4000])
    out = evaluate(x, y, ts, split, gap_us=10 * SEC, horizon_names=["h"], block_us=200 * SEC, reps=200)
    h = out["horizons"]["h"]
    lo, hi = h["ridge_r2_ci95"]
    assert h["lambda_folds"] == 4
    assert 0.1 < h["ridge_r2"] < 0.3 and lo < h["ridge_r2"] < hi and lo > 0
    assert out["train_rows"] == 3991  # ts 0..3990: ts + 10 s <= 4000 s and out["test_rows"] == 2000
    x0, y0, ts0 = synth(6000, beta=0.0, seed=3)
    h0 = evaluate(x0, y0, ts0, split, 10 * SEC, ["h"], 200 * SEC, 200)["horizons"]["h"]
    assert h0["ridge_r2"] < 0.01 and h0["ridge_r2_ci95"][0] < 0


def test_test_labels_never_reach_the_fit() -> None:
    """Scrambling every test-period label changes test metrics, not lambda or train rows."""
    x, y, ts = synth(6000, beta=0.5, seed=4)
    split = int(ts[4000])
    a = evaluate(x, y, ts, split, 10 * SEC, ["h"], 200 * SEC, 50)
    y2 = y.copy()
    y2[ts >= split] = np.random.default_rng(9).normal(size=(int((ts >= split).sum()), 1))
    b = evaluate(x, y2, ts, split, 10 * SEC, ["h"], 200 * SEC, 50)
    assert a["horizons"]["h"]["lambda"] == b["horizons"]["h"]["lambda"]
    assert a["train_rows"] == b["train_rows"]
    assert a["horizons"]["h"]["ridge_r2"] != b["horizons"]["h"]["ridge_r2"]


def test_r2_is_against_the_zero_forecast_and_hits_ignore_zero_moves() -> None:
    # against the mean this would be undefined (the labels are constant); against zero it is 3/4
    assert r2_vs_zero(np.array([2.0, 2.0]), np.array([1.0, 1.0])) == 0.75
    assert hit_rate(np.array([0.0, 0.0, 1.0, -1.0]), np.array([1.0, 1.0, 1.0, 1.0])) == 0.5
    assert np.isnan(hit_rate(np.zeros(3), np.ones(3))) and np.isnan(r2_vs_zero(np.zeros(3), np.ones(3)))


def test_bootstrap_resamples_whole_blocks_and_reports_the_95_percent_interval() -> None:
    """Three blocks whose statistic is 0, 1 and 2. A replicate's mean is 0 only when block 0 is
    drawn three times (1 in 27, 3.7%), so the 2.5th percentile is 0 and the 97.5th is 2.
    Resampling rows instead of blocks would put every replicate near 1."""
    ts = np.arange(300, dtype=np.int64)
    v = (ts // 100).astype(float)
    lo, hi = block_bootstrap(ts, lambda i: float(v[i].mean()), block_us=100, reps=4000)
    assert (lo, hi) == (0.0, 2.0)
    assert np.isnan(block_bootstrap(ts[:100], lambda i: 1.0, block_us=100)[0])  # one block: no interval


def test_a_constant_feature_does_not_break_the_scaling() -> None:
    x = np.column_stack([np.arange(5.0), np.full(5, 7.0)])
    st = Standardizer.fit(x)
    assert st.scale[1] == 1.0 and np.isfinite(st(x)).all() and (st(x)[:, 1] == 0.0).all()


def test_both_baselines_are_fitted_on_training_rows_only() -> None:
    """The relation flips sign in the test period. Models fitted before the split get the test
    period wrong; a model that had seen the test rows would get it right."""
    n = 6000
    rng = np.random.default_rng(5)
    x = rng.normal(size=(n, 3))
    ts = np.arange(n, dtype=np.int64) * SEC
    split = int(ts[4000])
    y = 0.5 * x[:, 0] + 0.2 * rng.normal(size=n)
    y[ts >= split] *= -1.0
    h = evaluate(x, y[:, None], ts, split, 10 * SEC, ["h"], 200 * SEC, 20)["horizons"]["h"]
    assert h["ridge_r2"] < 0 and h["ridge_hit"] < 0.2 and h["logistic_hit"] < 0.2


def test_fit_linear_chooses_its_penalty_before_the_cut() -> None:
    """Labels read after the cut are shrunk and flipped, which would change the penalty chosen
    on all rows. The whole fit, penalty included, must not move."""
    n, horizon = 6000, 10 * SEC
    rng = np.random.default_rng(6)
    x = rng.normal(size=(n, 3))
    ts = np.arange(n, dtype=np.int64) * SEC
    cut = int(ts[3600])
    y = 0.5 * x[:, 0] + 0.5 * rng.normal(size=n)
    a = fit_linear(x, y, ts, cut, 20 * SEC, horizon)
    late = ts + horizon > cut
    y2 = y.copy()
    y2[late] = -0.01 * y[late]
    assert fit_linear(x, y2, ts, cut, 20 * SEC, horizon) == a
    assert (
        fit_linear(x, y2, ts, int(ts[-1]) + horizon + 1, 20 * SEC, horizon)["trained"]["lambda"]
        != a["trained"]["lambda"]
    )


def features_file(tmp_path: Path, seed: int) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray]:
    """A features file in the default config (labels at 1, 10 and 60 s), 200 ms clock, starting
    at unix time 1000 s. Each label column depends on another feature."""
    n = 6000
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    ts = 1000 * SEC + np.arange(n, dtype=np.int64) * (SEC // 5)
    y = np.stack([0.1 * x[:, 0], 0.5 * x[:, 1], -0.3 * x[:, 2]], axis=1) + 0.1 * rng.normal(size=(n, 3))
    path = tmp_path / "f.npz"
    np.savez(
        path, x=x, y=y, ts=ts, x_names=["a", "b", "c"], y_names=["1", "10", "60"],
        cfg=json.dumps(dataclasses.asdict(FeatureConfig())),
    )  # fmt: skip
    return path, x, y, ts


def test_fit_linear_command_fits_the_asked_horizon_up_to_the_cut(tmp_path: Path) -> None:
    path, x, y, ts = features_file(tmp_path, 7)
    out = tmp_path / "m.json"
    until = 2000.0
    assert main(["fit-linear", str(path), "--out", str(out), "--until-unix", str(until)]) == 0
    m = json.loads(out.read_text())
    want = fit_linear(x, y[:, 1], ts, int(until * 1e6), 120 * SEC, 10 * SEC)  # the default: 10 s
    assert m["horizon_us"] == 10 * SEC and m["weights"] == want["weights"] and m["trained"] == want["trained"]
    t = m["trained"]
    assert t["rows"] == int((ts + 10 * SEC <= until * 1e6).sum()) == 4951
    assert (t["until_ts"], t["horizon_us"], t["gap_us"]) == (2000 * SEC, 10 * SEC, 120 * SEC)
    assert t["last_label_ts"] == 2000 * SEC and t["last_ts"] == 1990 * SEC
    assert m["names"] == ["a", "b", "c"] and m["features"] == dataclasses.asdict(FeatureConfig()) | {
        k: list(v) for k, v in dataclasses.asdict(FeatureConfig()).items() if isinstance(v, tuple)
    }
    # another horizon reads another label column and moves the cut with it
    assert (
        main(["fit-linear", str(path), "--out", str(out), "--until-unix", str(until), "--horizon-s", "60"])
        == 0
    )
    m60 = json.loads(out.read_text())
    want60 = fit_linear(x, y[:, 2], ts, int(until * 1e6), 120 * SEC, 60 * SEC)
    assert m60["horizon_us"] == 60 * SEC and m60["weights"] == want60["weights"]
    assert m60["trained"]["rows"] == 4701 and m60["weights"] != m["weights"]


def test_baseline_command_splits_where_it_is_told(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path, _, _, ts = features_file(tmp_path, 8)
    assert main(["baseline", str(path), "--reps", "5", "--split-unix", "1900"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["test_rows"] == int((ts >= 1900 * SEC).sum()) == 1500
    assert out["train_rows"] == int((ts + 120 * SEC <= 1900 * SEC).sum()) == 3901
    assert sorted(out["horizons"]) == ["1", "10", "60"]
    assert main(["baseline", str(path), "--reps", "5", "--gap-s", "200"]) == 0  # default: 70% of the rows
    out = json.loads(capsys.readouterr().out)
    # the 0.7 quantile of the times falls between rows 4199 and 4200: test rows 4200..5999,
    # training rows those 200 s (1,000 rows) or more before it, 0..3199
    assert out["test_rows"] == 1800 and out["train_rows"] == 3200
