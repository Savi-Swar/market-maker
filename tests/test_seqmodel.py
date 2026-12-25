"""Sequence model: windows by hand, numpy inference against PyTorch, learning a lagged
pattern, no reads past the training cut, and the online window against the offline one."""

from __future__ import annotations

import dataclasses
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
from market_maker.ml import to_arrays
from market_maker.seqmodel import SeqConfig, SeqSpec, evaluate_seq, fit_seq, gather, window_ends
from tests.test_fairvalue import _flow
from tests.test_features import LOT, SEC, snap

torch = pytest.importorskip("torch")

STEP = 200_000
FEATURES = {"sample_us": STEP, "horizons_us": [SEC, 2 * SEC]}
SMALL = SeqConfig(window=12, conv_channels=8, kernel=3, hidden=16, epochs=12, batch=128, lr=5e-3, threads=1)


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


def lagged(n: int = 6000, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Labels that depend on features 3 and 6 samples back and on nothing in the current row."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y0 = np.zeros(n)
    y0[6:] = x[3:-3, 0] + 0.5 * x[:-6, 1]
    y = np.stack([y0 + 0.3 * rng.normal(size=n), rng.normal(size=n)], axis=1)
    ts = np.arange(n, dtype=np.int64) * STEP
    return x, y, ts, np.zeros(n, dtype=np.int64)


@pytest.fixture(scope="module")
def trained() -> tuple[SeqSpec, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]:
    data = lagged()
    cut = int(data[2][4000])
    spec = fit_seq(*data, cut, 2 * SEC, ("a", "b", "c"), FEATURES, SMALL)
    return spec, data, cut


def test_numpy_inference_equals_pytorch(
    trained: tuple[SeqSpec, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int],
) -> None:
    spec, (x, _, ts, seg), _ = trained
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


def test_learns_a_lagged_pattern_that_a_ridge_on_the_current_row_cannot(
    trained: tuple[SeqSpec, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int],
) -> None:
    spec, data, cut = trained
    out = evaluate_seq(spec, *data, cut, 2 * SEC, block_us=20 * SEC, reps=200)
    h1, h2 = out["horizons"]["1s"], out["horizons"]["2s"]
    assert out["test_windows"] == 2000 and out["train_rows"] == 4000 - 10 + 1  # ts <= cut - 2 s
    assert h1["seq_r2"] > 0.6 and abs(h1["ridge_r2"]) < 0.05, h1
    lo, hi = h1["seq_minus_ridge_r2_ci95"]
    assert 0.5 < lo <= h1["seq_minus_ridge_r2"] <= hi
    assert h2["seq_r2"] < 0.05  # the second label is noise: nothing to learn
    t = spec.trained
    assert t["until_ts"] == cut and t["val_start_ts"] < cut
    # The cut is at sample 4000 and the longest label is 2 s (10 samples), so the development
    # rows are samples 0..3990: the last one's label is read exactly at the cut.
    assert t["last_ts"] == cut - 2 * SEC and t["last_label_ts"] == cut
    assert (t["horizon_us"], t["gap_us"]) == (2 * SEC, 2 * SEC)
    # Validation is the last 20% of that time: samples 3192..3990, 799 windows. Fitting stops
    # a purge gap (2 s = 10 samples) before it: windows ending at samples 11..3181, 3,171.
    assert (t["fit_windows"], t["val_windows"]) == (3171, 799)
    # validation loss averages both labels; the noise one stays near 1, so 0.6 is the bar
    assert min(t["val_mse_by_epoch"]) < 0.6 * t["val_mse_zero"] and t["val_skill"] > 0.4


def test_a_model_fitted_to_noise_reports_no_skill() -> None:
    x, y, ts, seg = lagged(n=3000, seed=2)
    noise = np.random.default_rng(5).normal(size=y.shape)
    spec = fit_seq(x, noise, ts, seg, int(ts[-1]) + 1, 2 * SEC, ("a", "b", "c"), FEATURES, SMALL)
    t = spec.trained
    assert abs(t["val_skill"]) < 0.03, t["val_skill"]
    assert t["val_skill"] == pytest.approx(1 - min(t["val_mse_by_epoch"]) / t["val_mse_zero"])


def test_training_reads_no_row_whose_label_is_read_after_the_cut(
    trained: tuple[SeqSpec, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int],
) -> None:
    spec, (x, y, ts, seg), cut = trained
    late = ts + 2 * SEC > cut  # the longest label of these rows is read after the cut
    assert (late & (ts < cut)).sum() == 9  # samples 3991..3999: before the cut, label after it
    x2, y2 = x.copy(), y.copy()
    x2[late] = 1e6
    y2[late] = -1e6
    again = fit_seq(x2, y2, ts, seg, cut, 2 * SEC, ("a", "b", "c"), FEATURES, SMALL)
    strip = lambda s: dataclasses.replace(s, trained={k: v for k, v in s.trained.items() if k != "seconds"})  # noqa: E731
    assert strip(again) == strip(spec)
    # the row whose label is read exactly at the cut is inside: changing it changes the result
    y3 = y.copy()
    y3[ts + 2 * SEC == cut] += 50.0
    edge = fit_seq(x, y3, ts, seg, cut, 2 * SEC, ("a", "b", "c"), FEATURES, SMALL)
    assert edge.trained["val_mse_by_epoch"] != spec.trained["val_mse_by_epoch"]
    with pytest.raises(ValueError, match="after the split"):
        evaluate_seq(spec, x, y, ts, seg, cut - 1, 2 * SEC)
    with pytest.raises(ValueError, match="too few windows"):
        fit_seq(x, y, ts, seg, int(ts[50]), 2 * SEC, ("a", "b", "c"), FEATURES, SMALL)


def test_a_gap_under_the_longest_horizon_is_refused(
    trained: tuple[SeqSpec, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], int],
    tmp_path: Path,
) -> None:
    spec, (x, y, ts, seg), cut = trained
    with pytest.raises(ValueError, match=r"under the longest horizon \(2 s\)"):
        fit_seq(x, y, ts, seg, cut, 2 * SEC - 1, ("a", "b", "c"), FEATURES, SMALL)
    with pytest.raises(ValueError, match=r"under the longest horizon \(2 s\)"):
        evaluate_seq(spec, x, y, ts, seg, cut, 2 * SEC - 1)
    # the commands ask for the longest horizon plus the longest window of the features file
    # (60 s + 60 s for the defaults); 61 s passes the functions' own check, so it is the
    # commands' check that refuses it, before the model file is opened
    cfg = dataclasses.asdict(FeatureConfig())
    path = tmp_path / "f.npz"
    np.savez(path, x=x, y=y, ts=ts, seg=seg, x_names=["a", "b", "c"], cfg=json.dumps(cfg))
    with pytest.raises(ValueError, match="plus the longest window"):
        main(
            ["fit-seq", str(path), "--out", str(tmp_path / "m.json"), "--until-unix", "800", "--gap-s", "61"]
        )
    with pytest.raises(ValueError, match="plus the longest window"):
        main(
            [
                "eval-seq",
                str(path),
                "--model",
                str(tmp_path / "none.json"),
                "--split-unix",
                "800",
                "--gap-s",
                "61",
            ]
        )
    assert not (tmp_path / "m.json").exists()


FCFG = FeatureConfig(sample_us=SEC // 5, windows_us=(SEC, 10 * SEC), horizons_us=(SEC, 2 * SEC), depth_n=2)
FDICT = json.loads(json.dumps(dataclasses.asdict(FCFG)))  # as a model file holds it


def book_spec(seed: int, n: int = 3000) -> tuple[SeqSpec, list, np.ndarray, np.ndarray, np.ndarray]:  # type: ignore[type-arg]
    events = _flow(seed, n=n)
    x, y, ts, seg = to_arrays(list(build_rows(events, FCFG)))
    cfg = dataclasses.replace(SMALL, window=8, epochs=1)
    spec = fit_seq(x, y, ts, seg, int(ts.max()) + 1, 2 * SEC, tuple(feature_names(FCFG)), FDICT, cfg)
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
    strip = lambda s: dataclasses.replace(s, trained={k: v for k, v in s.trained.items() if k != "seconds"})  # noqa: E731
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

    score_args = ["--split-unix", "2000", "--gap-s", "130", "--block-s", "20", "--reps", "30"]
    assert main(["eval-seq", str(path), "--model", str(out), *score_args]) == 0
    shown = json.loads(capsys.readouterr().out)
    direct = evaluate_seq(got, x, y, ts, seg, 2000 * SEC, 130 * SEC, block_us=20 * SEC, reps=30)
    assert shown == json.loads(json.dumps(direct))
    # test rows are samples 5000..5999, every one with a whole window; training rows for the
    # ridge are those 130 s or more before the split, samples 0..4350
    assert (shown["test_windows"], shown["train_rows"]) == (1000, 4351)
    assert sorted(shown["horizons"]) == ["10s", "1s", "60s"]
    with pytest.raises(ValueError, match="after the split"):
        main(["eval-seq", str(path), "--model", str(out), "--split-unix", "1999", "--gap-s", "130"])
