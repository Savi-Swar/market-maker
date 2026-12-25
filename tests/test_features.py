"""Phase 2 features: hand-worked labels and flows, causality, gaps."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from market_maker.events import QTY_SCALE, Add, Change, Delete, Event, Gap, Side, Snapshot, Trade
from market_maker.features import FeatureBuilder, FeatureConfig, Row, build_rows, feature_names, label_names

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


def test_a_label_due_while_the_book_has_no_mid_drops_the_row() -> None:
    """Both asks go at 1.5 s and one comes back at 4.5 s (mid 105). The 1 s sample's labels are
    due at 2 s and 3 s, when there is no mid: the row is dropped and counted, not filled with
    the mid of 4.5 s. The 2 s, 3 s and 4 s samples are skipped (no mid at sample time)."""
    fb = FeatureBuilder(CFG)
    out = []
    ev: list[Event] = [
        snap(),
        Delete(int(1.5 * SEC), 3, S, 102, 0),
        Delete(int(1.5 * SEC), 4, S, 103, 0),
        Add(int(4.5 * SEC), 9, S, 110, LOT),
        Add(int(9.5 * SEC), 10, B, 98, LOT),
    ]
    for e in ev:
        out += fb.push(e)
    out += fb.finish()
    assert [r.ts for r in out] == [5 * SEC, 6 * SEC, 7 * SEC]  # 8 s and 9 s have no 2 s label yet
    assert all(r.y == [0.0, 0.0] for r in out)
    assert fb.stats == {"rows": 3, "dropped_unresolved": 2, "dropped_no_mid": 1, "skipped": 3}


def test_a_row_with_one_label_resolved_and_the_next_without_a_mid_is_dropped_once() -> None:
    """The 1 s label of the 1 s sample resolves at 2 s; its 2 s label is due at 3 s, inside the
    stretch with no mid. One drop, no row, and a gap afterwards does not count it again."""
    fb = FeatureBuilder(CFG)
    out = []
    ev: list[Event] = [
        snap(),
        Delete(int(2.5 * SEC), 3, S, 102, 0),
        Delete(int(2.5 * SEC), 4, S, 103, 0),
        Add(int(3.5 * SEC), 9, S, 110, LOT),
        Gap(int(3.6 * SEC), "reconnect"),
    ]
    for e in ev:
        out += fb.push(e)
    # samples at 1 s and 2 s were taken; 1 s: label 1 resolved at 2 s, label 2 due at 3 s (no
    # mid) -> dropped. 2 s: label 1 due at 3 s (no mid) -> dropped. 3 s: skipped.
    assert out == []
    assert fb.stats == {"rows": 0, "dropped_unresolved": 0, "dropped_no_mid": 2, "skipped": 1}


def rows_of(ev: list[Event]) -> dict[tuple[int, int], Row]:
    return {(r.seg, r.ts): r for r in build_rows(ev, CFG)}


def test_a_sample_at_an_events_own_time_does_not_see_the_event() -> None:
    """The ask at 102 goes at exactly 1 s. The 1 s sample is the book before it (spread 2), and
    its 1 s label, read at 2 s, is the move the delete made."""
    r = rows_of([snap(), Delete(SEC, 3, S, 102, 0), Add(int(9.5 * SEC), 9, B, 98, LOT)])[(0, SEC)]
    assert math.isclose(r.x[col("spread_bps")], 1e4 * 2 / 101)
    assert math.isclose(r.y[0], 1e4 * 0.5 / 101)


def test_a_label_due_at_an_events_own_time_is_the_mid_before_it() -> None:
    """The training cut rests on this: a label read at t uses nothing stamped at t or later."""
    r = rows_of([snap(), Delete(2 * SEC, 3, S, 102, 0), Add(int(9.5 * SEC), 9, B, 98, LOT)])[(0, SEC)]
    assert r.y[0] == 0.0 and math.isclose(r.y[1], 1e4 * 0.5 / 101)


def test_a_window_drops_what_is_exactly_one_window_old() -> None:
    ev: list[Event] = [
        snap(),
        Trade(SEC, 1, 102, LOT, B, 77, 3),
        Change(SEC, 3, S, 102, 2 * LOT),
        Add(int(9.5 * SEC), 9, B, 98, LOT),
    ]
    r = rows_of(ev)[(0, 2 * SEC)]  # the print at 1 s is outside (1 s, 2 s) and inside (-8 s, 2 s)
    assert r.x[col("tvol_1s")] == 0.0 and r.x[col("tvol_10s")] == 1.0


def _after_a_gap() -> Row:
    """Flow, a price move and two prints before a gap (the last print's timestamp still open
    when the gap comes), then a new book at other prices: the first row of the new segment."""
    ev: list[Event] = [
        snap(),
        Delete(int(0.5 * SEC), 3, S, 102, 0),
        Trade(int(0.6 * SEC), 1, 103, LOT // 2, B, 77, 4),
        Change(int(0.6 * SEC), 4, S, 103, LOT // 2),
        Trade(int(1.1 * SEC), 2, 103, LOT // 4, B, 78, 4),
        Change(int(1.1 * SEC), 4, S, 103, LOT // 4),
        Gap(int(1.2 * SEC), "x"),
        Snapshot(
            int(1.5 * SEC), ((200, 2 * LOT, 11), (199, 4 * LOT, 12)), ((202, 3 * LOT, 13), (203, 1 * LOT, 14))
        ),
        Add(int(1.8 * SEC), 20, B, 150, LOT),
        Add(int(9.5 * SEC), 21, B, 149, LOT),
    ]
    return rows_of(ev)[(1, 2 * SEC)]


def test_no_row_carries_anything_across_a_gap() -> None:
    r = _after_a_gap()
    for w in ("1s", "10s"):
        for f in ("ofi", "tvol", "tcount", "depl_bid", "depl_ask"):
            assert r.x[col(f"{f}_{w}")] == 0.0, (f, w)  # windows and the open timestamp's flow
    assert r.x[col("vol_bps")] == 0.0  # no return from before the gap, none across it
    assert math.isclose(r.x[col("since_change_s")], 0.5)  # counted from the new snapshot
    assert math.isclose(r.x[col("spread_bps")], 1e4 * 2 / 201)


def test_a_resync_without_a_gap_starts_a_segment() -> None:
    fb = FeatureBuilder(CFG)
    out = []
    ev: list[Event] = [
        snap(),
        Snapshot(int(1.5 * SEC), ((200, 2 * LOT, 11),), ((202, 3 * LOT, 13),)),
        Add(int(9.5 * SEC), 21, B, 149, LOT),
    ]
    for e in ev:
        out += fb.push(e)
    out += fb.finish()
    # the old book's 1 s sample is never taken (no event came before the resync); the first
    # row is the new book's 2 s sample
    assert out and all(r.seg == 1 for r in out) and min(r.ts for r in out) == 2 * SEC
    assert fb.stats["dropped_unresolved"] == 2  # 8 s and 9 s, unresolved at the end


def test_a_size_change_at_the_best_is_not_a_price_change() -> None:
    ev: list[Event] = [snap(), Change(int(1.5 * SEC), 1, B, 100, 5 * LOT), Add(int(9.5 * SEC), 9, B, 98, LOT)]
    assert math.isclose(rows_of(ev)[(0, 2 * SEC)].x[col("since_change_s")], 2.0)


def test_a_price_move_is_not_depletion() -> None:
    ask_gone: list[Event] = [snap(), Delete(int(1.5 * SEC), 3, S, 102, 0), Add(int(9.5 * SEC), 9, B, 98, LOT)]
    assert rows_of(ask_gone)[(0, 2 * SEC)].x[col("depl_ask_1s")] == 0.0
    # the best bid (4 lots) goes and the next level holds 2: smaller, at another price
    book = Snapshot(0, ((100, 4 * LOT, 1), (99, 2 * LOT, 2)), ((102, 3 * LOT, 3), (103, 1 * LOT, 4)))
    bid_gone: list[Event] = [book, Delete(int(1.5 * SEC), 1, B, 100, 0), Add(int(9.5 * SEC), 9, B, 98, LOT)]
    assert rows_of(bid_gone)[(0, 2 * SEC)].x[col("depl_bid_1s")] == 0.0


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


def test_offline_stream_is_the_session_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """`exchange_order` (features) and the session must feed the same events in the same
    order, with late prints, a client gap and a message the parser refuses in the input."""
    import json

    from market_maker.bitstamp import PAIRS
    from market_maker.config import Config
    from market_maker.engine import PairEngine
    from market_maker.session import Session
    from market_maker.stream import exchange_order
    from tests.synth import make_flow, run_flow, to_records

    recs = to_records(run_flow(make_flow(11, n=1500), snap_after=30))
    late, n_prints = [], 0
    for r in recs:  # every print 40 ms late, every fifth one 700 ms: past the 500 ms hold
        is_print = r["c"] == "ws" and '"live_trades_btcusd"' in r["m"] and '"trade"' in r["m"]
        n_prints += is_print
        late.append({**r, "r": r["r"] + (700_000 if n_prints % 5 == 0 else 40_000)} if is_print else r)
    late.sort(key=lambda r: r["r"])
    bad = json.loads(late[1300]["m"])
    bad["event"], bad["data"]["price_str"] = "order_created", "1.23456"
    bad["data"].setdefault("id_str", "1")
    bad["data"].setdefault("order_type", 0)
    late[1300] = {**late[1300], "m": json.dumps(bad)}
    late.insert(1100, {"r": late[1100]["r"], "c": "gap", "pair": "btcusd", "m": "chain_break"})

    seen: list[object] = []
    real = PairEngine.on_event

    def spy(self: PairEngine, ev: object) -> None:
        seen.append(ev)
        real(self, ev)  # type: ignore[arg-type]

    monkeypatch.setattr(PairEngine, "on_event", spy)
    cfg = Config(pairs=("btcusd",), round_s=5)
    s = Session(cfg, None)
    for rec in late:
        s.feed_record(rec)
    s.close()
    offline = [e for _, e in exchange_order(late, {"btcusd": PAIRS["btcusd"]}, round(cfg.reorder_ms * 1000))]
    assert len(seen) > 500 and offline == seen
    assert s.reorder["btcusd"].stats["late"] > 0  # some events did miss their place, in both
    assert sum(isinstance(e, Gap) for e in seen) == 2  # the client's gap and the refused message


def test_feature_rows_from_late_prints_are_the_rows_in_exchange_order() -> None:
    """Rows built from a recording whose prints arrive 40 ms late are the rows of the same
    recording in order: the reader goes through the session's reorder hold by default."""
    from market_maker.features import rows_from_records
    from tests.synth import make_flow, run_flow, to_records

    cfg = FeatureConfig(
        sample_us=5_000, windows_us=(20_000, 100_000), horizons_us=(10_000, 50_000), depth_n=2
    )
    recs = to_records(run_flow(make_flow(11, n=1500), snap_after=30))
    late = []
    for r in recs:
        is_print = r["c"] == "ws" and '"live_trades_btcusd"' in r["m"] and '"trade"' in r["m"]
        late.append({**r, "r": r["r"] + 40_000} if is_print else r)
    late.sort(key=lambda r: r["r"])
    assert late != recs
    in_order, _ = rows_from_records(recs, ["btcusd"], cfg)
    fixed, _ = rows_from_records(late, ["btcusd"], cfg)
    assert len(in_order["btcusd"]) > 50 and fixed == in_order
    arrival, _ = rows_from_records(late, ["btcusd"], cfg, hold_us=0)
    assert arrival != in_order


def test_features_command_writes_the_rows_of_the_asked_clock(tmp_path: Path) -> None:
    """`features` on a recording file: the .npz holds exactly the rows `rows_from_records`
    gives for the clock asked on the command line, with the config that made them."""
    import dataclasses
    import json

    import numpy as np

    from market_maker import main
    from market_maker.features import rows_from_records
    from market_maker.ml import to_arrays
    from tests.synth import make_flow, run_flow, to_records

    recs = to_records(run_flow(make_flow(11, n=12000), snap_after=30))  # about 86 s of feed
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    args = ["features", str(src), "--out-dir", str(tmp_path), "--pairs", "btcusd", "--sample-ms", "500"]
    assert main(args) == 0
    d = np.load(tmp_path / "btcusd.npz")
    cfg = FeatureConfig(sample_us=500_000)
    rows, stats = rows_from_records(recs, ["btcusd"], cfg)
    x, y, ts, seg = to_arrays(rows["btcusd"])
    assert len(ts) == stats["btcusd"]["rows"] > 20
    assert (d["ts"] == ts).all() and (d["x"] == x).all() and (d["y"] == y).all() and (d["seg"] == seg).all()
    assert (d["ts"] % 500_000 == 0).all() and (d["ts"] % 1_000_000 != 0).any()
    assert [str(n) for n in d["x_names"]] == feature_names(cfg)
    assert (
        [str(n) for n in d["y_names"]] == label_names(cfg) == ["dmid_1s_bps", "dmid_10s_bps", "dmid_60s_bps"]
    )
    assert json.loads(str(d["cfg"])) == json.loads(json.dumps(dataclasses.asdict(cfg)))
    assert not (tmp_path / "ethusd.npz").exists()
