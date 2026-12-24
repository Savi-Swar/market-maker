"""Fair-value sources for a quoting strategy (phase 2, DECISIONS D-21).

A source answers one question: how far from the mid, in basis points, is the price a strategy
should centre its quotes on? ``Mid`` says 0. ``Microprice`` leans toward the side with less
size at the touch. ``LinearModel`` is a fitted forecast of the mid's move over one horizon,
computed online from the same ``FeatureBuilder`` that made its training rows, so the features
a quote uses are the features the model was fitted on (a test checks they are equal).

One source object is shared by every agent of a pair; the engine feeds it each event once.
Everything here is causal: an offset at time t uses only events at or before t.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from market_maker.book import Book
from market_maker.events import Event, Side
from market_maker.features import FeatureBuilder, FeatureConfig, feature_names
from market_maker.seqmodel import SeqSpec


class FairValue:
    name: ClassVar[str] = "mid"

    def on_event(self, ev: Event) -> None:
        """Every sequenced event of the pair, before the strategies run."""

    def offset_bps(self, ts: int, book: Book) -> float:
        """Fair value minus mid, in basis points of the mid, at exchange time ``ts``."""
        return 0.0

    def report(self) -> dict[str, Any]:
        return {}


class Mid(FairValue):
    pass


class Microprice(FairValue):
    """Size-weighted mid of the best quotes: (bid * ask size + ask * bid size) / total size."""

    name = "micro"

    def offset_bps(self, ts: int, book: Book) -> float:
        b, a = book.best_bid(), book.best_ask()
        if b is None or a is None or b >= a:
            return 0.0
        qb, qa = book.level_qty(Side.BID, b), book.level_qty(Side.ASK, a)
        mid = (a + b) / 2
        micro = (b * qa + a * qb) / (qa + qb)
        return 1e4 * (micro - mid) / mid


def feature_config(f: dict[str, Any]) -> FeatureConfig:
    """The ``FeatureConfig`` a model file was trained with."""
    return FeatureConfig(
        sample_us=int(f["sample_us"]),
        windows_us=tuple(int(v) for v in f["windows_us"]),
        horizons_us=tuple(int(v) for v in f["horizons_us"]),
        depth_n=int(f["depth_n"]),
        vol_window_us=int(f["vol_window_us"]),
    )


@dataclass(frozen=True)
class LinearSpec:
    """A fitted linear forecast: ``intercept + sum(w * (x - mean) / scale)`` in bps of the mid.

    Holds model parameters only, never market data. ``trained`` records where it came from
    (rows, time window, penalty), so a frozen prediction can name the exact model.
    """

    names: tuple[str, ...]
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float
    horizon_us: int
    features: dict[str, Any]  # FeatureConfig fields
    trained: dict[str, Any] = field(default_factory=dict)

    def predict(self, x: list[float]) -> float:
        return self.intercept + sum(
            w * (v - m) / s for w, v, m, s in zip(self.weights, x, self.mean, self.scale, strict=True)
        )

    def feature_config(self) -> FeatureConfig:
        return feature_config(self.features)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")

    @staticmethod
    def load(path: str | Path) -> LinearSpec:
        d = json.loads(Path(path).read_text())
        return LinearSpec(
            tuple(d["names"]),
            tuple(float(v) for v in d["mean"]),
            tuple(float(v) for v in d["scale"]),
            tuple(float(v) for v in d["weights"]),
            float(d["intercept"]),
            int(d["horizon_us"]),
            dict(d["features"]),
            dict(d.get("trained", {})),
        )


class LinearModel(FairValue):
    """A ``LinearSpec`` evaluated on the latest feature sample (at most ``max_age_us`` old;
    otherwise 0, the mid). The forecast is clipped to ``+-clip_bps``."""

    name = "linear"

    def __init__(self, spec: LinearSpec, max_age_us: int = 1_000_000, clip_bps: float = 5.0) -> None:
        cfg = spec.feature_config()
        if tuple(feature_names(cfg)) != spec.names:
            raise ValueError("model feature names do not match this code's features")
        if spec.horizon_us not in cfg.horizons_us:
            raise ValueError("model horizon is not one of its feature config's horizons")
        self.spec = spec
        self.fb = FeatureBuilder(cfg)
        self.max_age_us = max_age_us
        self.clip_bps = clip_bps
        self._at: int | None = None
        self._pred = 0.0
        self.stats = {"samples": 0, "stale": 0, "clipped": 0}

    def on_event(self, ev: Event) -> None:
        self.fb.push(ev)  # finished rows are not needed here

    def offset_bps(self, ts: int, book: Book) -> float:
        lat = self.fb.latest
        if lat is None or ts - lat[0] > self.max_age_us:
            self.stats["stale"] += 1
            return 0.0
        if lat[0] != self._at:
            raw = self.spec.predict(lat[1])
            self._pred = max(-self.clip_bps, min(self.clip_bps, raw))
            self.stats["samples"] += 1
            self.stats["clipped"] += raw != self._pred
            self._at = lat[0]
        return self._pred

    def report(self) -> dict[str, Any]:
        return {**self.stats, "trained": self.spec.trained, "horizon_us": self.spec.horizon_us}


class SeqModel(FairValue):
    """A ``SeqSpec`` evaluated on the last ``window`` feature samples. It answers 0 (the mid)
    until it holds a whole window of consecutive samples, and when its newest sample is more
    than ``max_age_us`` old. The forecast at ``horizon_us`` is clipped to ``+-clip_bps``."""

    name = "seq"

    def __init__(
        self, spec: SeqSpec, horizon_us: int, max_age_us: int = 1_000_000, clip_bps: float = 5.0
    ) -> None:
        cfg = feature_config(spec.features)
        if tuple(feature_names(cfg)) != spec.names:
            raise ValueError("model feature names do not match this code's features")
        if horizon_us not in spec.horizons_us:
            raise ValueError("the horizon is not one of the model's outputs")
        self.spec = spec
        self.col = spec.horizons_us.index(horizon_us)
        self.horizon_us = horizon_us
        self.fb = FeatureBuilder(cfg)
        self.fb.history = deque(maxlen=spec.window)
        self.sample_us = cfg.sample_us
        self.max_age_us = max_age_us
        self.clip_bps = clip_bps
        self._at: int | None = None
        self._pred = 0.0
        self.stats = {"samples": 0, "stale": 0, "clipped": 0, "no_window": 0}

    def on_event(self, ev: Event) -> None:
        self.fb.push(ev)

    def window(self) -> tuple[int, list[list[float]]] | None:
        """(time of the newest sample, the window oldest first), or None without a whole one."""
        h = self.fb.history
        assert h is not None
        if len(h) < self.spec.window:
            return None
        first, last = h[0][0], h[-1][0]
        if last - first != (self.spec.window - 1) * self.sample_us:  # a sample is missing
            return None
        return last, [x for _, x in h]

    def offset_bps(self, ts: int, book: Book) -> float:
        w = self.window()
        if w is None:
            self.stats["no_window"] += 1
            return 0.0
        if ts - w[0] > self.max_age_us:
            self.stats["stale"] += 1
            return 0.0
        if w[0] != self._at:
            raw = float(self.spec.predict(np.asarray([w[1]], dtype=np.float64))[0, self.col])
            self._pred = max(-self.clip_bps, min(self.clip_bps, raw))
            self.stats["samples"] += 1
            self.stats["clipped"] += raw != self._pred
            self._at = w[0]
        return self._pred

    def report(self) -> dict[str, Any]:
        trained = {k: v for k, v in self.spec.trained.items() if k != "val_mse_by_epoch"}
        return {**self.stats, "trained": trained, "horizon_us": self.horizon_us}
