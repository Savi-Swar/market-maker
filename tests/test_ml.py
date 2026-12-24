"""Phase 2 baselines on synthetic data with a known signal: split hygiene, recovery, metrics."""

from __future__ import annotations

import numpy as np

from market_maker.ml import (
    Standardizer,
    evaluate,
    hit_rate,
    logistic_fit,
    purged_split,
    r2_vs_zero,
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
