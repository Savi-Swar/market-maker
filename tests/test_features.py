"""Phase 2 features: hand-worked labels and flows, causality, gaps."""

from __future__ import annotations

import math
import random

from market_maker.events import QTY_SCALE, Add, Change, Delete, Event, Gap, Side, Snapshot, Trade
from market_maker.features import FeatureBuilder, FeatureConfig, build_rows, feature_names, label_names

B, S = Side.BID, Side.ASK
SEC = 1_000_000
CFG = FeatureConfig(sample_us=SEC, windows_us=(SEC, 10 * SEC), horizons_us=(SEC, 2 * SEC), depth_n=2)
LOT = QTY_SCALE  # 1.0 in base units


def snap(ts: int = 0) -> Snapshot:
    return Snapshot(ts, ((100, 2 * LOT, 1), (99, 4 * LOT, 2)), ((102, 3 * LOT, 3), (103, 1 * LOT, 4)))


def col(name: str) -> int:
    return feature_names(CFG).index(name)


def test_names_line_up_with_rows() -> None:
    rows = list(build_rows([snap(), Add(int(5.5 * SEC), 9, B, 98, LOT)], CFG))
    assert rows and all(len(r.x) == len(feature_names(CFG)) for r in rows)
    assert all(len(r.y) == len(label_names(CFG)) for r in rows)


def test_book_features_and_labels_by_hand() -> None:
    ev: list[Event] = [
        snap(),
        Delete(int(1.5 * SEC), 3, S, 102, 0),  # best ask 102 -> 103: mid 101 -> 101.5
        Add(int(9.5 * SEC), 9, B, 98, LOT),  # moves the clock on
    ]
    rows = {r.ts: r for r in build_rows(ev, CFG)}
    r1 = rows[SEC]
    assert math.isclose(r1.x[col("spread_bps")], 1e4 * 2 / 101)
    assert math.isclose(r1.x[col("imb1")], (2 - 3) / (2 + 3))
    assert math.isclose(r1.x[col("imb2")], (6 - 4) / (6 + 4))
    micro = (100 * 3 + 102 * 2) / 5
    assert math.isclose(r1.x[col("micro_bps")], 1e4 * (micro - 101) / 101)
    # sample at 1 s: mid at 2 s is 101.5 (both horizons land after the delete at 1.5 s)
    assert math.isclose(r1.y[0], 1e4 * 0.5 / 101) and math.isclose(r1.y[1], 1e4 * 0.5 / 101)
    r2 = rows[2 * SEC]
    assert r2.y == [0.0, 0.0]
    assert math.isclose(r2.x[col("since_change_s")], 0.5)


def test_flows_and_window_expiry_by_hand() -> None:
    ev: list[Event] = [
        snap(),
        Change(int(0.5 * SEC), 1, B, 100, 5 * LOT),  # bid queue 2 -> 5 at the same price: OFI +3
        Trade(int(0.6 * SEC), 1, 102, LOT, B, 77, 3),  # buy aggressor 1.0
        Change(int(0.6 * SEC), 3, S, 102, 2 * LOT),  # ask 3 -> 2: OFI +1, ask depletion 1
        Trade(int(0.7 * SEC), 2, 100, 2 * LOT, S, 1, 78),  # sell aggressor 2.0
        Change(int(0.7 * SEC), 1, B, 100, 3 * LOT),  # bid 5 -> 3: OFI -2, bid depletion 2
        Add(int(20.5 * SEC), 9, B, 98, LOT),
    ]
    rows = {r.ts: r for r in build_rows(ev, CFG)}
    r = rows[SEC]
    assert math.isclose(r.x[col("ofi_1s")], 3 + 1 - 2)
    assert math.isclose(r.x[col("tvol_1s")], 1.0 - 2.0)
    assert r.x[col("tcount_1s")] == 2
    assert math.isclose(r.x[col("depl_bid_1s")], 2) and math.isclose(r.x[col("depl_ask_1s")], 1)
    assert rows[2 * SEC].x[col("tcount_1s")] == 0  # out of the 1 s window
    assert rows[10 * SEC].x[col("tcount_10s")] == 2  # flows at 0.5-0.7 s are inside (0, 10]
    assert rows[11 * SEC].x[col("tcount_10s")] == 0


def test_gap_starts_a_segment_and_drops_unresolved_samples() -> None:
    fb = FeatureBuilder(CFG)
    out = []
    for e in [snap(), Add(int(1.5 * SEC), 9, B, 98, LOT), Gap(int(1.6 * SEC), "reconnect")]:
        out += fb.push(e)
    assert out == [] and fb.stats["dropped_unresolved"] == 1 and fb.seg == 1
    for e in [snap(5 * SEC), Add(int(8.5 * SEC), 10, B, 98, LOT)]:
        out += fb.push(e)
    assert [r.ts for r in out] == [6 * SEC] and out[0].seg == 1


def _flow(seed: int, n: int = 400) -> list[Event]:
    rng = random.Random(seed)
    ev: list[Event] = [snap()]
    oid, ts = 100, 0
    live: dict[int, tuple[Side, int]] = {}
    for _ in range(n):
        ts += rng.randrange(1, 120_000)
        r = rng.random()
        if r < 0.5 or not live:
            side = B if rng.random() < 0.5 else S
            px = rng.randrange(95, 101) if side is B else rng.randrange(102, 108)
            ev.append(Add(ts, oid, side, px, rng.randrange(1, 5) * LOT))
            live[oid] = (side, px)
            oid += 1
        elif r < 0.8:
            k = rng.choice(list(live))
            side, px = live.pop(k)
            ev.append(Delete(ts, k, side, px, 0))
        else:
            ev.append(Trade(ts, ts, 101, LOT, B if rng.random() < 0.5 else S, 1, 2))
    return ev


def test_features_are_causal() -> None:
    """Rewriting everything after t leaves every sample at or before t unchanged."""
    for seed in range(5):
        ev = _flow(seed)
        cut = ev[len(ev) // 2].ts
        other = [e for e in ev if e.ts < cut] + [
            e for e in _flow(seed + 100) if e.ts >= cut and not isinstance(e, Snapshot)
        ]
        cfg = FeatureConfig(sample_us=SEC, windows_us=(SEC, 10 * SEC), horizons_us=(SEC,))
        a = {r.ts: r.x for r in build_rows(ev, cfg)}
        b = {r.ts: r.x for r in build_rows(other, cfg)}
        shared = [t for t in a if t <= cut]
        assert shared, seed
        for t in shared:
            assert a[t] == b[t], (seed, t)
