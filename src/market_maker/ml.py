"""Phase 2 baselines: purged time split, ridge regression and L2 logistic regression.

Rules (DECISIONS.md D-20, proposed):

- **Strict time split.** Training rows end before the split; test rows start at it. The gap
  is the longest label horizon plus the longest feature window, so no training label is read
  inside the test period and no test feature is computed from the time a training label
  covers. ``require_gap`` refuses a smaller gap, and the split is disjoint whatever the gap.
- **The cut applies to labels.** A row belongs to the development window only if its label is
  read at or before the cut (``ts + horizon <= cut``): the book after the cut must not move
  the model either.
- **Fit on training data only.** Standardization statistics, the ridge penalty (chosen by
  walk-forward folds inside the training window) and the model weights never see test rows.
- **Out-of-sample R²** is against the zero forecast (no mid move), the honest benchmark for
  short-horizon returns. Intervals are a block bootstrap over contiguous time blocks.

The sequence model (D-19) comes later and plugs into the same split and metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from market_maker.features import Row

F = NDArray[np.float64]
B = NDArray[np.bool_]


def to_arrays(rows: Sequence[Row]) -> tuple[F, F, NDArray[np.int64], NDArray[np.int64]]:
    x = np.asarray([r.x for r in rows], dtype=np.float64).reshape(len(rows), -1)
    y = np.asarray([r.y for r in rows], dtype=np.float64).reshape(len(rows), -1)
    ts = np.asarray([r.ts for r in rows], dtype=np.int64)
    seg = np.asarray([r.seg for r in rows], dtype=np.int64)
    return x, y, ts, seg


def min_gap_us(cfg: dict[str, Any]) -> int:
    """Longest label horizon plus longest feature window of a feature config (the ``cfg`` a
    features file carries)."""
    windows = [int(w) for w in cfg["windows_us"]] + [int(cfg["vol_window_us"])]
    return max(int(h) for h in cfg["horizons_us"]) + max(windows)


def require_gap(gap_us: int, cfg: dict[str, Any]) -> None:
    need = min_gap_us(cfg)
    if gap_us < need:
        raise ValueError(
            f"gap {gap_us / 1e6:g} s is under the longest horizon plus the longest window ({need / 1e6:g} s)"
        )


def purged_split(ts: NDArray[np.int64], split_ts: int, gap_us: int) -> tuple[B, B]:
    """Train: rows with ts + gap <= split_ts and ts < split_ts. Test: rows with ts >= split_ts.
    The two never share a row; a negative gap is refused."""
    if gap_us < 0:
        raise ValueError("gap must not be negative")
    return (ts + gap_us <= split_ts) & (ts < split_ts), (ts >= split_ts)


def walk_forward(ts: NDArray[np.int64], folds: int, gap_us: int) -> list[tuple[B, B]]:
    """Expanding-window folds over the rows given: fold k trains on the first k parts (purged)
    and validates on part k + 1."""
    lo, hi = int(ts.min()), int(ts.max()) + 1
    edges = [lo + (hi - lo) * i // (folds + 1) for i in range(folds + 2)]
    out = []
    for k in range(1, folds + 1):
        tr, at_or_after = purged_split(ts, edges[k], gap_us)
        va = at_or_after & (ts < edges[k + 1])
        if tr.any() and va.any():
            out.append((tr, va))
    return out


@dataclass(frozen=True, slots=True)
class Standardizer:
    mean: F
    scale: F

    @staticmethod
    def fit(x: F) -> Standardizer:
        sd = x.std(axis=0)
        return Standardizer(x.mean(axis=0), np.where(sd > 0, sd, 1.0))

    def __call__(self, x: F) -> F:
        return np.asarray((x - self.mean) / self.scale, dtype=np.float64)


def ridge_fit(x: F, y: F, lam: float) -> tuple[F, float]:
    """Ridge on standardized x (intercept unpenalized). Returns (weights, intercept)."""
    xm, ym = x.mean(axis=0), float(y.mean())
    xc = x - xm
    a = xc.T @ xc + lam * len(x) * np.eye(x.shape[1])
    w = np.linalg.solve(a, xc.T @ (y - ym))
    return w, ym - float(xm @ w)


def logistic_fit(x: F, y01: F, lam: float, iters: int = 50) -> tuple[F, float]:
    """L2 logistic regression by Newton's method (intercept unpenalized)."""
    n, d = x.shape
    xa = np.hstack([x, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = lam * n * np.eye(d + 1)
    reg[d, d] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(xa @ w, -30, 30)))
        g = xa.T @ (p - y01) + reg @ w
        h = (xa * (p * (1 - p))[:, None]).T @ xa + reg + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(h, g)
        w -= step
        if float(np.abs(step).max()) < 1e-8:
            break
    return w[:d], float(w[d])


def r2_vs_zero(y: F, pred: F) -> float:
    den = float((y**2).sum())
    return float("nan") if den == 0 else 1.0 - float(((y - pred) ** 2).sum()) / den


def hit_rate(y: F, pred: F) -> float:
    """Share of nonzero moves whose sign the forecast gets right."""
    nz = y != 0
    return float("nan") if not nz.any() else float((np.sign(pred[nz]) == np.sign(y[nz])).mean())


def block_bootstrap(
    ts: NDArray[np.int64], stat: Any, block_us: int, reps: int = 1000, seed: int = 20261224
) -> tuple[float, float]:
    """95% percentile interval of ``stat(mask)`` resampling contiguous time blocks."""
    blocks = (ts - ts.min()) // block_us
    ids = np.unique(blocks)
    if len(ids) < 2:
        return (float("nan"), float("nan"))
    idx_by_block = [np.flatnonzero(blocks == b) for b in ids]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(ids), len(ids))
        v = stat(np.concatenate([idx_by_block[i] for i in pick]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def fit_linear(
    x: F, y: F, ts: NDArray[np.int64], until_ts: int, gap_us: int, horizon_us: int
) -> dict[str, Any]:
    """Ridge on the development window only: the rows whose label (read at ``ts + horizon_us``)
    is known at or before ``until_ts``. Nothing at or after the cut, features or book, moves
    the model. The penalty is chosen by walk-forward inside those rows. Returns plain lists,
    ready for ``fairvalue.LinearSpec``."""
    if horizon_us <= 0:
        raise ValueError("the label horizon must be positive")
    tr = ts + horizon_us <= until_ts
    if int(tr.sum()) < 10 * x.shape[1]:
        raise ValueError(f"only {int(tr.sum())} training rows before the cut")
    lam, folds = choose_lambda(x[tr], y[tr], ts[tr], gap_us)
    st = Standardizer.fit(x[tr])
    w, b = ridge_fit(st(x[tr]), y[tr], lam)
    return {
        "mean": [float(v) for v in st.mean],
        "scale": [float(v) for v in st.scale],
        "weights": [float(v) for v in w],
        "intercept": float(b),
        "trained": {
            "rows": int(tr.sum()),
            "first_ts": int(ts[tr].min()),
            "last_ts": int(ts[tr].max()),
            "last_label_ts": int(ts[tr].max()) + int(horizon_us),
            "until_ts": int(until_ts),
            "horizon_us": int(horizon_us),
            "gap_us": int(gap_us),
            "lambda": float(lam),
            "lambda_folds": folds,
            "train_r2": r2_vs_zero(y[tr], st(x[tr]) @ w + b),
        },
    }


def choose_lambda(x: F, y: F, ts: NDArray[np.int64], gap_us: int, folds: int = 4) -> tuple[float, int]:
    """Ridge penalty with the best mean walk-forward R² inside the training rows, and the
    number of folds that had both training and validation rows. With no such fold there is
    nothing to choose by: the result is the smallest penalty and 0."""
    best, best_r2 = LAMBDAS[0], -np.inf
    splits = walk_forward(ts, folds, gap_us)
    for lam in LAMBDAS:
        scores = []
        for tr, va in splits:
            st = Standardizer.fit(x[tr])
            w, b = ridge_fit(st(x[tr]), y[tr], lam)
            scores.append(r2_vs_zero(y[va], st(x[va]) @ w + b))
        m = float(np.mean(scores)) if scores else -np.inf
        if m > best_r2:
            best, best_r2 = lam, m
    return best, len(splits)


def evaluate(
    x: F,
    y: F,
    ts: NDArray[np.int64],
    split_ts: int,
    gap_us: int,
    horizon_names: Sequence[str],
    block_us: int = 3_600_000_000,
    reps: int = 1000,
) -> dict[str, Any]:
    """Fit both baselines on rows before the split, score them on rows after it. The logistic
    fit uses the penalty chosen for the ridge (``lambda``; ``lambda_folds`` says on how many
    walk-forward folds, 0 = not chosen, the smallest penalty)."""
    tr, te = purged_split(ts, split_ts, gap_us)
    out: dict[str, Any] = {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "horizons": {}}
    if not tr.any() or not te.any():
        return out
    st = Standardizer.fit(x[tr])
    xtr, xte = st(x[tr]), st(x[te])
    for j, name in enumerate(horizon_names):
        ytr, yte = y[tr, j], y[te, j]
        lam, folds = choose_lambda(x[tr], ytr, ts[tr], gap_us)
        w, b = ridge_fit(xtr, ytr, lam)
        pred = xte @ w + b
        nz = ytr != 0
        lw, lb = logistic_fit(xtr[nz], (ytr[nz] > 0).astype(np.float64), lam)
        p_up = 1.0 / (1.0 + np.exp(-(xte @ lw + lb)))
        logit_pred = p_up - 0.5
        tte = ts[te]
        out["horizons"][name] = {
            "lambda": lam,
            "lambda_folds": folds,
            "ridge_r2": r2_vs_zero(yte, pred),
            "ridge_r2_ci95": block_bootstrap(
                tte, lambda i, yte=yte, pred=pred: r2_vs_zero(yte[i], pred[i]), block_us, reps
            ),
            "ridge_hit": hit_rate(yte, pred),
            "logistic_hit": hit_rate(yte, logit_pred),
            "logistic_hit_ci95": block_bootstrap(
                tte, lambda i, yte=yte, lp=logit_pred: hit_rate(yte[i], lp[i]), block_us, reps
            ),
            "test_nonzero_share": float((yte != 0).mean()),
        }
    return out
