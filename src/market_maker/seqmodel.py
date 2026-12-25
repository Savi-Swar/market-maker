"""Phase 2 sequence model (DECISIONS D-19): a small 1-D convolution + GRU over the last
``window`` feature samples, forecasting the mid's move at every horizon.

Two halves, kept apart on purpose:

- **Training** (``fit_seq``) uses PyTorch, which is a training-only dependency group. It reads
  rows before ``until_ts`` only, holds out the last part of them (after a purge gap) for
  early stopping, and returns a ``SeqSpec``: plain lists of weights, no market data.
- **The gap** (``seq_gap_us``, DECISIONS D-20): a row of this model reads ``window`` samples,
  each with its own feature windows, so two sets of rows are apart only if their times differ
  by the longest label horizon + the longest feature window + (window - 1) samples. That one
  gap separates fitting from validation inside ``fit_seq``, and the model's last training row
  from the first test row in ``evaluate_seq``.
- **Inference** (``SeqSpec.predict``) is numpy only, so a live session needs no PyTorch. A
  test checks it against the PyTorch forward pass.

A window is ``window`` consecutive samples of one segment on the sampling clock; a missing
sample or a feed gap breaks it (``window_ends``), offline and online alike.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from market_maker.ml import (
    Standardizer,
    block_bootstrap,
    choose_lambda,
    hit_rate,
    min_gap_us,
    purged_split,
    r2_vs_zero,
    ridge_fit,
)

F = NDArray[np.float64]
IA = NDArray[np.int64]


def window_ends(ts: IA, seg: IA, window: int, sample_us: int) -> IA:
    """Row indices i such that rows i-window+1..i are one segment and consecutive samples."""
    n = len(ts)
    if n < window:
        return np.zeros(0, dtype=np.int64)
    step_ok = (np.diff(ts) == sample_us) & (np.diff(seg) == 0)  # row j -> j+1 is one clock step
    run = np.zeros(n, dtype=np.int64)  # consecutive good steps ending at each row
    for j in range(1, n):
        run[j] = run[j - 1] + 1 if step_ok[j - 1] else 0
    return np.flatnonzero(run >= window - 1).astype(np.int64)


def gather(x: F, ends: IA, window: int) -> F:
    """(len(ends), window, d): the window ending at each index, oldest sample first."""
    idx = ends[:, None] + np.arange(-window + 1, 1)[None, :]
    return np.asarray(x[idx], dtype=np.float64)


def _sigmoid(v: F) -> F:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(v, -60, 60))), dtype=np.float64)


@dataclass(frozen=True)
class SeqConfig:
    window: int = 50  # samples (10 s at 200 ms)
    conv_channels: int = 16
    kernel: int = 5
    hidden: int = 32
    epochs: int = 8
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-5
    val_frac: float = 0.2
    patience: int = 2
    max_train: int = 400_000  # windows per epoch (seeded subsample above this)
    seed: int = 20261224
    threads: int = 0  # 0: PyTorch's default; 1 makes a run repeatable bit for bit


@dataclass(frozen=True)
class SeqSpec:
    """A trained model as plain lists (JSON). No market data."""

    names: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    y_scale: tuple[float, ...]  # one per horizon: outputs are multiplied by it (bps)
    horizons_us: tuple[int, ...]
    window: int
    features: dict[str, Any]  # FeatureConfig fields
    conv_w: list[list[list[float]]]  # [channel][feature][tap]
    conv_b: list[float]
    w_ih: list[list[float]]  # [3 * hidden][channel], gates in the order r, z, n
    w_hh: list[list[float]]
    b_ih: list[float]
    b_hh: list[float]
    head_w: list[list[float]]  # [horizon][hidden]
    head_b: list[float]
    trained: dict[str, Any] = field(default_factory=dict)

    def arrays(self) -> dict[str, F]:
        cache: dict[str, F] | None = self.__dict__.get("_arrays")
        if cache is None:
            cache = {
                k: np.asarray(getattr(self, k), dtype=np.float64)
                for k in (
                    "mean",
                    "scale",
                    "y_scale",
                    "conv_w",
                    "conv_b",
                    "w_ih",
                    "w_hh",
                    "b_ih",
                    "b_hh",
                    "head_w",
                    "head_b",
                )
            }
            object.__setattr__(self, "_arrays", cache)
        return cache

    def predict(self, windows: F) -> F:
        """Forecast in bps for raw feature windows of shape (n, window, d) -> (n, horizons)."""
        a = self.arrays()
        if windows.ndim != 3 or windows.shape[1] != self.window or windows.shape[2] != len(self.names):
            raise ValueError(f"expected (n, {self.window}, {len(self.names)}), got {windows.shape}")
        z = (windows - a["mean"]) / a["scale"]
        k = a["conv_w"].shape[2]
        cols = np.lib.stride_tricks.sliding_window_view(z, k, axis=1)  # (n, T-k+1, d, k)
        c = np.maximum(0.0, np.einsum("ntik,cik->ntc", cols, a["conv_w"]) + a["conv_b"])
        hid = a["w_hh"].shape[1]
        h = np.zeros((len(windows), hid))
        for t in range(c.shape[1]):
            gi = c[:, t, :] @ a["w_ih"].T + a["b_ih"]
            gh = h @ a["w_hh"].T + a["b_hh"]
            r = _sigmoid(gi[:, :hid] + gh[:, :hid])
            u = _sigmoid(gi[:, hid : 2 * hid] + gh[:, hid : 2 * hid])
            n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])
            h = (1.0 - u) * n + u * h
        return np.asarray((h @ a["head_w"].T + a["head_b"]) * a["y_scale"], dtype=np.float64)

    def save(self, path: str | Path) -> None:
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        Path(path).write_text(json.dumps(d) + "\n")

    @staticmethod
    def load(path: str | Path) -> SeqSpec:
        d = json.loads(Path(path).read_text())
        return SeqSpec(
            tuple(d["names"]),
            tuple(float(v) for v in d["mean"]),
            tuple(float(v) for v in d["scale"]),
            tuple(float(v) for v in d["y_scale"]),
            tuple(int(v) for v in d["horizons_us"]),
            int(d["window"]),
            dict(d["features"]),
            d["conv_w"],
            d["conv_b"],
            d["w_ih"],
            d["w_hh"],
            d["b_ih"],
            d["b_hh"],
            d["head_w"],
            d["head_b"],
            dict(d.get("trained", {})),
        )


def seq_gap_us(features: dict[str, Any], window: int) -> int:
    """Smallest gap that keeps a training label out of everything a later row reads: longest
    horizon + longest feature window (``ml.min_gap_us``) + the model's own look-back."""
    return min_gap_us(features) + (window - 1) * int(features["sample_us"])


def need_gap(gap_us: int, features: dict[str, Any], window: int) -> None:
    need = seq_gap_us(features, window)
    if gap_us < need:
        raise ValueError(
            f"gap {gap_us / 1e6:g} s is under the longest horizon plus the longest feature "
            f"window plus the model's {window} samples ({need / 1e6:g} s)"
        )


def _in_time_order(ts: IA) -> None:
    if len(ts) > 1 and bool((np.diff(ts) < 0).any()):
        raise ValueError("rows are not in time order")


def same_features(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two feature configs as JSON (a tuple and a list are the same)."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def fit_seq(
    x: F,
    y: F,
    ts: IA,
    seg: IA,
    until_ts: int,
    gap_us: int,
    names: tuple[str, ...],
    features: dict[str, Any],
    cfg: SeqConfig | None = None,
) -> SeqSpec:
    """Train on the development window only: the rows whose labels, at every horizon, are read
    at or before ``until_ts`` (``ts + longest horizon <= until_ts``). The last ``val_frac`` of
    that time, after a purge gap of at least ``seq_gap_us``, picks the epoch to keep (early
    stopping). Nothing at or after ``until_ts``, features or book, is read."""
    import torch
    from torch import nn

    c: SeqConfig = cfg or SeqConfig()
    sample_us = int(features["sample_us"])
    horizons = tuple(int(h) for h in features["horizons_us"])
    if y.shape[1] != len(horizons):
        raise ValueError("labels do not match the feature config's horizons")
    if x.shape[1] != len(names):
        raise ValueError("feature columns do not match the feature names")
    if c.window < c.kernel:
        raise ValueError(f"a window of {c.window} samples is shorter than the kernel ({c.kernel})")
    _in_time_order(ts)
    horizon = max(horizons)
    need_gap(gap_us, features, c.window)
    dev = ts + horizon <= until_ts
    if not dev.any():
        raise ValueError("no rows before the cut")
    t0, t1 = int(ts[dev].min()), int(ts[dev].max())
    val_start = t1 - int(c.val_frac * (t1 - t0))
    fit_rows = dev & (ts < val_start - gap_us)
    ends = window_ends(ts, seg, c.window, sample_us)
    ends = ends[dev[ends]]
    fit_ends = ends[ts[ends] < val_start - gap_us]
    val_ends = ends[ts[ends] >= val_start]
    if len(fit_ends) < c.batch or len(val_ends) == 0:
        raise ValueError(
            f"too few windows before the cut: {len(fit_ends)} to fit, {len(val_ends)} to validate"
        )
    st = Standardizer.fit(x[fit_rows])
    xs = st(x)
    y_sd = y[fit_rows].std(axis=0)
    y_scale = np.where(y_sd > 0, y_sd, 1.0)
    ys = y / y_scale

    torch.manual_seed(c.seed)
    if c.threads:
        torch.set_num_threads(c.threads)
    d = x.shape[1]

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv1d(d, c.conv_channels, c.kernel)
            self.gru = nn.GRU(c.conv_channels, c.hidden, batch_first=True)
            self.head = nn.Linear(c.hidden, len(horizons))

        def forward(self, w: torch.Tensor) -> torch.Tensor:  # w: (n, T, d)
            a = torch.relu(self.conv(w.transpose(1, 2))).transpose(1, 2)
            _, h = self.gru(a)
            out: torch.Tensor = self.head(h[-1])
            return out

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    rng = np.random.default_rng(c.seed)

    def batches(idx: IA) -> Any:
        for i in range(0, len(idx), c.batch):
            b = idx[i : i + c.batch]
            yield (
                torch.from_numpy(gather(xs, b, c.window).astype(np.float32)),
                torch.from_numpy(ys[b].astype(np.float32)),
            )

    def val_loss() -> float:
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for wb, yb in batches(val_ends):
                tot += float(((net(wb) - yb) ** 2).sum())
                n += yb.numel()
        return tot / max(1, n)

    started = time.time()
    best, best_state, bad = float("inf"), None, 0
    history = []
    for _ in range(c.epochs):
        order = rng.permutation(fit_ends)[: c.max_train]
        net.train()
        for wb, yb in batches(order):
            opt.zero_grad()
            loss = ((net(wb) - yb) ** 2).mean()
            loss.backward()
            opt.step()
        v = val_loss()
        history.append(v)
        if v < best - 1e-9:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= c.patience:
                break
    assert best_state is not None
    zero = float((ys[val_ends] ** 2).mean())  # validation loss of a zero forecast
    w = {k: t.double().numpy() for k, t in best_state.items()}
    return SeqSpec(
        names,
        tuple(float(v) for v in st.mean),
        tuple(float(v) for v in st.scale),
        tuple(float(v) for v in y_scale),
        horizons,
        c.window,
        dict(features),
        w["conv.weight"].tolist(),
        w["conv.bias"].tolist(),
        w["gru.weight_ih_l0"].tolist(),
        w["gru.weight_hh_l0"].tolist(),
        w["gru.bias_ih_l0"].tolist(),
        w["gru.bias_hh_l0"].tolist(),
        w["head.weight"].tolist(),
        w["head.bias"].tolist(),
        {
            "fit_windows": len(fit_ends),
            "val_windows": len(val_ends),
            "first_ts": t0,
            "last_ts": t1,
            "last_label_ts": t1 + horizon,
            "until_ts": int(until_ts),
            "horizon_us": horizon,
            "gap_us": int(gap_us),
            "val_start_ts": int(val_start),
            "val_mse_by_epoch": [float(v) for v in history],
            "val_mse_zero": zero,
            # share of the validation loss of a zero forecast that the kept epoch removes
            # (0 or below: no better than forecasting 0 on its own validation rows)
            "val_skill": 1.0 - best / zero if zero > 0 else 0.0,
            "config": asdict(c),
            "torch": str(torch.__version__),
            "seconds": round(time.time() - started, 1),
        },
    )


def evaluate_seq(
    spec: SeqSpec,
    x: F,
    y: F,
    ts: IA,
    seg: IA,
    split_ts: int,
    gap_us: int,
    names: tuple[str, ...],
    features: dict[str, Any],
    block_us: int = 3_600_000_000,
    reps: int = 1000,
) -> dict[str, Any]:
    """Out-of-sample score of a trained model on rows after ``split_ts``, beside the ridge the
    ``baseline`` command would fit on rows before it (same purged split, penalty chosen by
    walk-forward inside the training rows), both on the same test rows (those with a whole
    window).

    Refuses: rows that are not the model's (other feature names or feature config, ``names``
    and ``features`` being the file's own); a gap under ``seq_gap_us``; a model whose training
    cut is after the split, or whose last training row is less than the gap before it (the
    ridge's own training rows stop there too); a split with nothing to fit or to score."""
    if tuple(names) != spec.names or x.shape[1] != len(spec.names):
        raise ValueError("the rows' feature names are not the model's")
    if not same_features(features, spec.features):
        raise ValueError("the rows' feature config is not the model's")
    if y.shape[1] != len(spec.horizons_us):
        raise ValueError("labels do not match the model's horizons")
    _in_time_order(ts)
    need_gap(gap_us, spec.features, spec.window)
    until = int(spec.trained.get("until_ts", 2**62))
    if until > split_ts:
        raise ValueError(f"model was trained up to {until}, after the split {split_ts}")
    last = int(spec.trained.get("last_ts", 2**62))
    if last + gap_us > split_ts:
        raise ValueError(
            f"the model's last training row ({last}) is less than the gap before the split {split_ts}"
        )
    tr, te = purged_split(ts, split_ts, gap_us)
    ends = window_ends(ts, seg, spec.window, int(spec.features["sample_us"]))
    ends = ends[te[ends]]
    out: dict[str, Any] = {"train_rows": int(tr.sum()), "test_windows": len(ends), "horizons": {}}
    if not tr.any() or len(ends) == 0:
        raise ValueError(f"nothing to score: {int(tr.sum())} training rows, {len(ends)} test windows")
    pred = np.concatenate(
        [spec.predict(gather(x, ends[i : i + 4096], spec.window)) for i in range(0, len(ends), 4096)]
    )
    st = Standardizer.fit(x[tr])
    tte = ts[ends]
    for j, h in enumerate(spec.horizons_us):
        yte = y[ends, j]
        lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], gap_us)
        w, b = ridge_fit(st(x[tr]), y[tr, j], lam)
        rp = st(x[ends]) @ w + b
        sp = pred[:, j]

        def delta(i: IA, yte: F = yte, sp: F = sp, rp: F = rp) -> float:
            return r2_vs_zero(yte[i], sp[i]) - r2_vs_zero(yte[i], rp[i])

        out["horizons"][f"{h // 1_000_000}s"] = {
            "seq_r2": r2_vs_zero(yte, sp),
            "seq_r2_ci95": block_bootstrap(
                tte, lambda i, yte=yte, sp=sp: r2_vs_zero(yte[i], sp[i]), block_us, reps
            ),
            "seq_hit": hit_rate(yte, sp),
            "ridge_r2": r2_vs_zero(yte, rp),
            "ridge_hit": hit_rate(yte, rp),
            "ridge_lambda": lam,
            "ridge_lambda_folds": folds,
            "seq_minus_ridge_r2": r2_vs_zero(yte, sp) - r2_vs_zero(yte, rp),
            "seq_minus_ridge_r2_ci95": block_bootstrap(tte, delta, block_us, reps),
        }
    return out
