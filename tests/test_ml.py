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
    choose_lambda,
    evaluate,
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
