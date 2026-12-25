"""Fair-value sources: microprice by hand, the Avellaneda-Stoikov centre, and the online
linear model against the offline fit (no train/serve skew)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from market_maker.book import Book
from market_maker.config import Config, make_agents, make_fair
from market_maker.engine import PairEngine
from market_maker.events import Add, Delete, Event, Gap, Side, Snapshot, Trade
from market_maker.fairvalue import FairValue, LinearModel, LinearSpec, Microprice, Mid
from market_maker.features import FeatureConfig, build_rows, feature_names
from market_maker.ml import fit_linear, to_arrays
from market_maker.strategy import AvellanedaStoikov, EwmaVol
from tests.test_features import LOT, SEC, snap

B, S = Side.BID, Side.ASK
CFG = FeatureConfig(sample_us=SEC // 5, windows_us=(SEC, 10 * SEC), horizons_us=(SEC, 2 * SEC), depth_n=2)
H0 = CFG.horizons_us[0]


def _flow(seed: int, n: int = 400) -> list[Event]:
    """Random adds, cancels and prints in which the best quotes move (the snapshot's own
    orders can be cancelled, and new orders may improve the touch without crossing)."""
    rng = random.Random(seed)
    ev: list[Event] = [snap()]
    oid, ts = 100, 0
    live: dict[int, tuple[Side, int]] = {1: (B, 100), 2: (B, 99), 3: (S, 102), 4: (S, 103)}
    for _ in range(n):
        ts += rng.randrange(1, 120_000)
        r = rng.random()
        bids = [px for sd, px in live.values() if sd is B]
        asks = [px for sd, px in live.values() if sd is S]
        if r < 0.5 or len(bids) < 2 or len(asks) < 2:
            side = B if len(bids) < 2 or (len(asks) >= 2 and rng.random() < 0.5) else S
            if side is B:
                px = rng.randrange(94, min(asks, default=103))
            else:
                px = rng.randrange(max(bids, default=99) + 1, 109)
            ev.append(Add(ts, oid, side, px, rng.randrange(1, 5) * LOT))
            live[oid] = (side, px)
            oid += 1
        elif r < 0.85:
            k = rng.choice(list(live))
            side, px = live.pop(k)
            ev.append(Delete(ts, k, side, px, 0))
        else:
            ev.append(Trade(ts, ts, 101, LOT, B if rng.random() < 0.5 else S, 1, 2))
    return ev


def book_of(bid: tuple[int, int], ask: tuple[int, int]) -> Book:
    b = Book()
    b.load(Snapshot(0, ((bid[0], bid[1], 1),), ((ask[0], ask[1], 2),)))
    return b


def test_microprice_leans_toward_the_thin_side() -> None:
    m = Microprice()
    # 3 on the bid, 1 on the ask: the ask is thin, fair value is above the mid
    assert math.isclose(m.offset_bps(0, book_of((100, 3), (102, 1))), 1e4 * (101.5 - 101) / 101)
    assert m.offset_bps(0, book_of((100, 2), (102, 2))) == 0.0
    assert math.isclose(m.offset_bps(0, book_of((100, 1), (102, 3))), -1e4 * 0.5 / 101)
    assert m.offset_bps(0, Book()) == 0.0 and Mid().offset_bps(0, Book()) == 0.0


class Fixed(FairValue):
    name = "fixed"

    def __init__(self, bps: float) -> None:
        self.bps = bps

    def offset_bps(self, ts: int, book: Book) -> float:
        return self.bps


def test_avellaneda_stoikov_centres_its_quotes_on_the_fair_value() -> None:
    book = book_of((4_999_900, 5), (5_000_100, 5))  # mid 50,000.00 in cents; 1 bp = 500 ticks

    def quotes(fair: FairValue | None) -> tuple[int, int]:
        vol = EwmaVol()
        vol.var, vol.n = 4.0, vol.warmup
        q = AvellanedaStoikov(1000, 5, 1, vol=vol, fair=fair).quotes(0, book, 0)
        assert q.bid is not None and q.ask is not None
        return q.bid.px, q.ask.px

    b0, a0 = quotes(None)
    assert quotes(Mid()) == (b0, a0)
    b2, a2 = quotes(Fixed(2.0))
    assert (b2 - b0, a2 - a0) == (1000, 1000)  # 2 bp of 50,000.00 = 10.00 = 1000 ticks
    bm, am = quotes(Fixed(-0.5))
    assert (bm - b0, am - a0) == (-250, -250)
    # post-only still holds: a fair value far above the ask cannot make the bid cross it
    bx, _ = quotes(Fixed(50.0))
    assert bx == 5_000_100 - 1


def make_spec(events: list[Event]) -> tuple[LinearSpec, dict[int, list[float]], np.ndarray, np.ndarray]:
    rows = list(build_rows(events, CFG))
    x, y, ts, _ = to_arrays(rows)
    fit = fit_linear(x, y[:, 0], ts, int(ts.max()) + H0 + 1, 2 * SEC, H0)
    spec = LinearSpec(
        tuple(feature_names(CFG)),
        tuple(fit["mean"]),
        tuple(fit["scale"]),
        tuple(fit["weights"]),
        fit["intercept"],
        SEC,
        {
            "sample_us": CFG.sample_us,
            "windows_us": list(CFG.windows_us),
            "horizons_us": list(CFG.horizons_us),
            "depth_n": CFG.depth_n,
            "vol_window_us": CFG.vol_window_us,
        },
        fit["trained"],
    )
    offline = (x - np.array(fit["mean"])) / np.array(fit["scale"]) @ np.array(fit["weights"]) + fit[
        "intercept"
    ]
    return spec, {r.ts: r.x for r in rows}, ts, offline


def test_online_model_uses_the_features_it_was_fitted_on() -> None:
    """Every training row's features reappear, bit for bit, as the online builder's latest
    sample, and the online forecast equals the offline one. The sample a quote sees is never
    from the future and never more than one sample period plus the idle time old."""
    events = _flow(3, n=3000)
    spec, rows, ts, offline = make_spec(events)
    assert len(rows) > 300
    model = LinearModel(spec, clip_bps=1e9)
    seen: dict[int, float] = {}
    book = Book()
    for ev in events:
        model.on_event(ev)
        lat = model.fb.latest
        if lat is None:
            continue
        assert lat[0] <= ev.ts  # causal
        if lat[0] in rows:
            assert lat[1] == rows[lat[0]]
            seen[lat[0]] = model.offset_bps(ev.ts, book)
    assert set(rows) <= set(seen)
    for t, want in zip(ts, offline, strict=True):
        assert math.isclose(seen[int(t)], float(want), rel_tol=1e-9, abs_tol=1e-9)


def test_linear_model_clips_goes_quiet_when_stale_and_resets_on_a_gap() -> None:
    events = _flow(4, n=1500)
    spec, _, _, offline = make_spec(events)
    big = float(np.abs(offline).max())
    assert big > 0
    model = LinearModel(spec, max_age_us=SEC, clip_bps=big / 2)
    book = Book()
    outs = []
    for ev in events:
        model.on_event(ev)
        outs.append(model.offset_bps(ev.ts, book))
    assert max(abs(v) for v in outs) == big / 2 and model.stats["clipped"] >= 1
    last = events[-1].ts
    assert model.fb.latest is not None
    sampled = model.fb.latest[0]
    stale = model.stats["stale"]
    fresh = model.offset_bps(sampled + SEC, book)  # exactly max_age old: still used
    assert fresh == max(-big / 2, min(big / 2, spec.predict(model.fb.latest[1]))) and fresh != 0.0
    assert model.stats["stale"] == stale
    assert model.offset_bps(sampled + SEC + 1, book) == 0.0 and model.stats["stale"] == stale + 1
    assert model.offset_bps(last + SEC + SEC // 5, book) == 0.0  # the newest sample is too old
    model.on_event(Gap(last, "test"))
    assert model.fb.latest is None and model.offset_bps(last, book) == 0.0
    assert model.stats["stale"] >= 2


def test_spec_round_trips_and_refuses_other_features(tmp_path: Path) -> None:
    spec, _, _, _ = make_spec(_flow(5, n=1500))
    p = tmp_path / "m.json"
    spec.save(p)
    assert LinearSpec.load(p) == spec
    text = p.read_text()
    assert '"weights"' in text and len(json.loads(text)["weights"]) == len(feature_names(CFG))
    renamed = LinearSpec(
        ("x", *spec.names[1:]),
        *[getattr(spec, f) for f in ("mean", "scale", "weights")],
        spec.intercept,
        spec.horizon_us,
        spec.features,
    )
    with pytest.raises(ValueError, match="feature names"):
        LinearModel(renamed)
    with pytest.raises(ValueError, match="horizon"):
        LinearModel(
            LinearSpec(
                spec.names, spec.mean, spec.scale, spec.weights, spec.intercept, 7 * SEC, spec.features
            )
        )


def test_fit_linear_trains_only_on_labels_read_by_the_cut() -> None:
    rows = list(build_rows(_flow(6, n=3000), CFG))
    x, y, ts, _ = to_arrays(rows)
    cut = int(ts[int(0.6 * len(ts))]) + H0  # one row's label is read exactly at the cut
    a = fit_linear(x, y[:, 0], ts, cut, 2 * SEC, H0)
    inside = ts + H0 <= cut
    late = (ts < cut) & ~inside  # sampled before the cut, label read after it
    assert late.any() and (ts + H0 == cut).any()  # the test has rows on both sides of the edge
    y2 = y[:, 0].copy()
    y2[~inside] = 1e6  # change every label read after the cut: the fit must not move
    x2 = x.copy()
    x2[~inside] = -1e6
    b = fit_linear(x2, y2, ts, cut, 2 * SEC, H0)
    assert a == b
    t = a["trained"]
    assert t["rows"] == int(inside.sum()) and t["last_ts"] == cut - H0 and t["last_label_ts"] == cut
    assert (t["until_ts"], t["horizon_us"], t["gap_us"]) == (cut, H0, 2 * SEC)
    assert t["lambda_folds"] == 4
    # a label read exactly at the cut is inside: moving it moves the fit
    y3 = y[:, 0].copy()
    y3[ts + H0 == cut] += 50.0
    assert fit_linear(x, y3, ts, cut, 2 * SEC, H0)["weights"] != a["weights"]
    with pytest.raises(ValueError, match="training rows"):
        fit_linear(x, y[:, 0], ts, int(ts.min()) + H0, 2 * SEC, H0)
    with pytest.raises(ValueError, match="horizon must be positive"):
        fit_linear(x, y[:, 0], ts, cut, 2 * SEC, 0)


def test_config_adds_fair_value_agents_and_the_engine_feeds_the_sources(tmp_path: Path) -> None:
    spec, _, _, _ = make_spec(_flow(7, n=1500))
    p = tmp_path / "btc.json"
    spec.save(p)
    cfg = Config(pairs=("btcusd",), fair_values=("micro", "linear"), linear_models={"btcusd": str(p)})
    fair = make_fair(cfg, "btcusd")
    assert list(fair) == ["micro", "linear"]
    assert list(make_fair(Config(pairs=("ethusd",), fair_values=("micro", "linear")), "ethusd")) == ["micro"]
    assert list(make_fair(cfg, "ethusd")) == ["micro"]  # a model for one pair is not a model for another
    agents = make_agents(cfg, "btcusd", fair)
    names = [a.name for a in agents]
    assert names[-2:] == ["as:micro/l3", "as:linear/l3"]
    assert len(names) == len(make_agents(cfg, "btcusd")) + 2
    eng = PairEngine("btcusd", 2, agents, list(fair.values()))
    for ev in _flow(7, n=300):
        eng.on_event(ev)
    eng.on_event(Add(10**9, 10**6, B, 90, LOT))
    linear = fair["linear"]
    assert isinstance(linear, LinearModel) and linear.fb.latest is not None
    rep = eng.report()
    assert (
        set(rep["fair_values"]) == {"micro", "linear"} and rep["fair_values"]["linear"]["trained"]["rows"] > 0
    )
