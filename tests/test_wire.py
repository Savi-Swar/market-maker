"""Wire parsing, the L3 book, the sequencer and the recorder."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import pytest

from market_maker.bitstamp import PAIRS, FeedError, parse_record, parse_snapshot, parse_ws, parses
from market_maker.book import Book
from market_maker.events import Add, Change, Delete, Gap, Side, Snapshot, Trade, to_units
from market_maker.recorder import RecordWriter, read_records
from market_maker.stream import Reorder, Sequencer
from tests.synth import order_msg, trade_msg

SPEC = PAIRS["btcusd"]


# ---- parsing ---------------------------------------------------------------------------------
def test_to_units_is_exact_and_rejects_extra_decimals() -> None:
    assert to_units("49744.61", 2) == 4974461
    assert to_units("0.00272124", 8) == 272124
    with pytest.raises(ValueError):
        to_units("0.001", 2)


def test_parse_each_message_kind() -> None:
    add = parse_ws(order_msg("order_created", 7, 0, 4974461, 272124, 1_000), SPEC)
    assert add == Add(1_000, 7, Side.BID, 4974461, 272124)
    ch = parse_ws(order_msg("order_changed", 7, 1, 4974462, 100, 2_000), SPEC)
    assert ch == Change(2_000, 7, Side.ASK, 4974462, 100)
    # the order type travels on created and changed messages (5 = maker-or-cancel)
    assert parse_ws(order_msg("order_created", 7, 0, 4974461, 272124, 1_000, sub=5), SPEC) == Add(
        1_000, 7, Side.BID, 4974461, 272124, 5
    )
    assert parse_ws(order_msg("order_changed", 7, 1, 4974462, 100, 2_000, sub=5), SPEC) == Change(
        2_000, 7, Side.ASK, 4974462, 100, 5
    )
    de = parse_ws(order_msg("order_deleted", 7, 1, 4974462, 55, 3_000), SPEC)
    assert de == Delete(3_000, 7, Side.ASK, 4974462, 55)
    tr = parse_ws(trade_msg(9, 4974461, 300, 1, 11, 12, 4_000), SPEC)
    assert tr == Trade(4_000, 9, 4974461, 300, Side.ASK, 11, 12)
    assert isinstance(tr, Trade) and tr.passive_side is Side.BID and tr.passive_oid == 11


def test_control_messages_and_errors() -> None:
    assert parse_ws({"event": "bts:subscription_succeeded", "channel": "x", "data": {}}, SPEC) is None
    assert parse_ws({"event": "bts:request_reconnect", "data": {}}, SPEC) == Gap(0, "request_reconnect")
    with pytest.raises(FeedError):
        parse_ws({"event": "bts:error", "data": {"message": "bad"}}, SPEC)


def test_parse_record_routes_by_channel_and_kind() -> None:
    specs = {"btcusd": SPEC}
    rec = {"r": 1, "c": "ws", "m": json.dumps(order_msg("order_created", 1, 0, 100, 5, 10))}
    assert parse_record(rec, specs)[0] == "btcusd"
    other = json.loads(rec["m"])
    other["channel"] = "live_orders_ethusd"
    assert parse_record({"r": 1, "c": "ws", "m": json.dumps(other)}, specs) == (None, None)
    snap = {"microtimestamp": "5", "bids": [["1.00", "0.5", "3"]], "asks": []}
    pair, ev = parse_record({"r": 1, "c": "rest", "pair": "btcusd", "m": json.dumps(snap)}, specs)
    assert pair == "btcusd" and ev == Snapshot(5, ((100, 50_000_000, 3),), ())
    assert parse_record({"r": 1, "c": "check", "pair": "btcusd", "m": "{}"}, specs) == (None, None)
    assert parse_record({"r": 1, "c": "gap", "pair": None, "m": "reconnect"}, specs)[1] == Gap(0, "reconnect")
    with pytest.raises(ValueError):
        parse_record({"r": 1, "c": "nope", "m": ""}, specs)


def test_parse_snapshot_keeps_listed_order() -> None:
    body = {
        "microtimestamp": "9",
        "bids": [["2.00", "1", "5"], ["2.00", "2", "4"]],
        "asks": [["3.00", "1", "6"]],
    }
    s = parse_snapshot(body, SPEC)
    assert s.bids == ((200, 100_000_000, 5), (200, 200_000_000, 4))


# ---- book ------------------------------------------------------------------------------------
def test_book_fifo_levels_and_best_prices() -> None:
    b = Book()
    b.add(Add(1, 1, Side.BID, 100, 5))
    b.add(Add(2, 2, Side.BID, 100, 7))
    b.add(Add(3, 3, Side.BID, 99, 1))
    b.add(Add(4, 4, Side.ASK, 102, 2))
    assert b.best_bid() == 100 and b.best_ask() == 102 and b.mid2() == 202
    assert b.level_ids(Side.BID, 100) == [1, 2] and b.level_qty(Side.BID, 100) == 12
    b.change(Change(5, 1, Side.BID, 100, 3))  # partial fill keeps priority
    assert b.level_ids(Side.BID, 100) == [1, 2] and b.level_qty(Side.BID, 100) == 10
    b.change(Change(6, 1, Side.BID, 100, 9))  # amended up: loses priority
    assert b.level_ids(Side.BID, 100) == [2, 1]
    b.delete(Delete(7, 2, Side.BID, 100))
    b.delete(Delete(8, 1, Side.BID, 100))
    assert b.best_bid() == 99  # lazy heap skips the emptied level
    b.check()


def test_book_counts_unknown_ids() -> None:
    b = Book()
    b.change(Change(1, 9, Side.BID, 1, 1))
    b.delete(Delete(1, 9, Side.BID, 1))
    assert b.anomalies["change_unknown"] == 1 and b.anomalies["delete_unknown"] == 1


def test_aggressive_add_is_held_aside_then_settled() -> None:
    b = Book()
    b.add(Add(1, 1, Side.BID, 100, 5))
    b.add(Add(1, 2, Side.ASK, 101, 5))
    b.add(Add(2, 3, Side.ASK, 99, 8))  # crosses the bid: aggressive
    assert 3 in b.aggressors and not b.crossed() and b.best_ask() == 101
    b.change(Change(2, 3, Side.ASK, 100, 3))  # execution report at the trade price
    assert b.aggressors[3].qty == 3 and b.aggressors[3].px == 99
    b.delete(Delete(2, 1, Side.BID, 100))  # the resting bid it consumed
    b.settle()  # remainder rests at its limit price
    assert b.best_ask() == 99 and b.level_qty(Side.ASK, 99) == 3
    b.add(Add(3, 4, Side.BID, 98, 1))
    b.add(Add(3, 5, Side.BID, 99, 1))  # aggressive again, then deleted (IOC)
    b.delete(Delete(3, 5, Side.BID, 99, 1))
    b.settle()
    assert b.level_qty(Side.ASK, 99) == 3 and 5 not in b.orders
    b.check()


def test_market_buy_without_a_size_is_held_aside_until_its_delete() -> None:
    """Created with size 0 above every ask; its reports give what is left (once, live, a
    report said 0 before the delete came). It never rests and none of its lines is an anomaly."""
    for reports in ([70, 10], [70, 0]):
        b = Book()
        b.load(Snapshot(1, ((100, 5, 1),), ((101, 5, 2),)))
        b.add(Add(10, 7, Side.BID, 99_999_999_900, 0, 1))
        assert 7 in b.aggressors and 7 not in b.orders and b.best_bid() == 100
        for left in reports:
            b.change(Change(10, 7, Side.BID, 101, left, 1))
            assert 7 in b.aggressors and b.best_bid() == 100
        b.delete(Delete(10, 7, Side.BID, 101, reports[-1], False))
        b.settle()
        assert not b.aggressors and not b.anomalies and b.counts["aggressor_adds"] == 1
        assert (b.best_bid(), b.best_ask()) == (100, 101)
    # one still open when its timestamp ends has no size to rest with: dropped and counted
    b = Book()
    b.load(Snapshot(1, ((100, 5, 1),), ((101, 5, 2),)))
    b.add(Add(10, 7, Side.BID, 99_999_999_900, 0, 1))
    b.settle()
    assert not b.aggressors and 7 not in b.orders and b.best_bid() == 100
    assert dict(b.anomalies) == {"aggressor_without_size": 1}


def test_book_matches_naive_model_under_random_ops() -> None:
    rng = random.Random(7)
    b = Book()
    naive: dict[int, tuple[Side, int, int]] = {}
    order: dict[tuple[Side, int], list[int]] = defaultdict(list)
    oid = 0
    for i in range(20_000):
        u = rng.random()
        if u < 0.5 or not naive:
            oid += 1
            side = Side(rng.randint(0, 1))
            px = rng.randint(90, 99) if side is Side.BID else rng.randint(101, 110)
            q = rng.randint(1, 100)
            b.add(Add(i, oid, side, px, q))
            naive[oid] = (side, px, q)
            order[(side, px)].append(oid)
        else:
            victim = rng.choice(list(naive))
            side, px, q = naive[victim]
            if rng.random() < 0.5:
                b.delete(Delete(i, victim, side, px))
                del naive[victim]
                order[(side, px)].remove(victim)
            else:
                nq = rng.randint(0, q + 20)
                b.change(Change(i, victim, side, px, nq))
                if nq == 0:
                    del naive[victim]
                    order[(side, px)].remove(victim)
                else:
                    naive[victim] = (side, px, nq)
                    if nq > q:  # amended up: back of the queue
                        order[(side, px)].remove(victim)
                        order[(side, px)].append(victim)
        if i % 997 == 0:
            b.check()
            for side in (Side.BID, Side.ASK):
                pxs = {p for (s, p), ids in order.items() if s is side and ids}
                want = (max(pxs) if side is Side.BID else min(pxs)) if pxs else None
                assert b.best(side) == want
                for p in pxs:
                    assert b.level_qty(side, p) == sum(naive[o][2] for o in order[(side, p)])
                    assert b.level_ids(side, p) == order[(side, p)]  # time priority
    b.check()


# ---- sequencer -------------------------------------------------------------------------------
def test_sequencer_buffers_replays_and_refuses_old_snapshots() -> None:
    s = Sequencer()
    early = Add(100, 1, Side.BID, 10, 1)
    late = Add(300, 2, Side.BID, 10, 1)
    assert list(s.push(early)) == [] and list(s.push(late)) == []
    too_old = Snapshot(50, (), ())  # predates the first buffered event: a hole
    assert list(s.push(too_old)) == [] and s.stats["snapshots_too_old"] == 1 and not s.live
    snap = Snapshot(200, (), ())
    out = list(s.push(snap))
    assert out == [snap, late] and s.live and s.stats["buffer_dropped"] == 1
    assert list(s.push(Snapshot(400, (), ()))) == []  # ignored while live
    t = Trade(500, 1, 10, 1, Side.BID, 3, 2)
    assert list(s.push(t)) == [t]
    out = list(s.push(Gap(0, "x")))
    assert isinstance(out[0], Gap) and out[0].ts == 500 and not s.live


def test_snapshot_must_reach_back_to_the_first_order_message_not_to_a_late_print() -> None:
    """A print can arrive late, behind order messages with later timestamps. A buffer that opens
    with such a print does not hold the order messages from the print's time on, so a snapshot
    stamped between the print and the first order message leaves a hole and is refused."""
    s = Sequencer()
    late_print = Trade(40, 1, 10, 1, Side.BID, 3, 2)
    first_order = Add(100, 1, Side.BID, 10, 1)
    assert list(s.push(late_print)) == [] and list(s.push(first_order)) == []
    assert list(s.push(Snapshot(50, (), ()))) == [] and s.stats["snapshots_too_old"] == 1 and not s.live
    snap = Snapshot(100, (), ())
    assert list(s.push(snap)) == [snap, first_order] and s.live
    # prints alone say nothing about the order messages: no snapshot is accepted on them
    t = Sequencer()
    assert list(t.push(late_print)) == []
    assert list(t.push(Snapshot(40, (), ()))) == [] and t.stats["snapshots_too_old"] == 1 and not t.live


def test_sequencer_counts_backwards_timestamps() -> None:
    s = Sequencer()
    list(s.push(Add(1, 1, Side.BID, 1, 1)))
    list(s.push(Snapshot(1, (), ())))
    list(s.push(Add(10, 2, Side.BID, 1, 1)))
    list(s.push(Add(9, 3, Side.BID, 1, 1)))
    assert s.stats["ts_backwards"] == 1


# ---- recorder --------------------------------------------------------------------------------
def test_recorder_roundtrip_across_frames(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl.zst"
    w = RecordWriter(p, flush_every=3)
    recs = [{"r": i, "c": "ws", "m": json.dumps({"i": i})} for i in range(10)]
    for r in recs:
        w.write(r)
    w.close()
    assert list(read_records(p)) == recs
    w2 = RecordWriter(p, flush_every=100)  # append a second session to the same file
    w2.write({"r": 99, "c": "gap", "pair": None, "m": "x"})
    w2.close()
    assert list(read_records(p))[-1]["r"] == 99


def test_recorder_plain_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "x.jsonl"
    p.write_text('{"r": 1, "c": "ws", "m": "{}"}\n\n')
    assert list(read_records(p)) == [{"r": 1, "c": "ws", "m": "{}"}]


# ---- missed-message detector ----------------------------------------------------------------
def _chained(channel: str, eid: str, pre: str) -> dict[str, object]:
    return {"channel": channel, "event": "order_created", "event_id": eid, "pre_event_id": pre, "data": {}}


def test_chain_check_flags_a_missing_message_per_channel() -> None:
    from market_maker.bitstamp import ChainCheck

    c = ChainCheck()
    a, b = "live_orders_btcusd", "live_orders_ethusd"
    assert not c.broke(_chained(a, "e1", "e0"))  # first on its channel: nothing to compare
    assert not c.broke(_chained(b, "x1", "x0"))  # channels chain separately
    assert not c.broke(_chained(a, "e2", "e1"))
    assert c.broke(_chained(a, "e4", "e3"))  # e3 was never delivered
    assert not c.broke(_chained(a, "e5", "e4"))  # the chain goes on from the message we did get
    assert not c.broke({"channel": "live_trades_btcusd", "event": "trade", "data": {}})  # no ids
    assert (c.checked[a], c.breaks[a], c.checked[b], c.breaks[b]) == (3, 1, 0, 0)
    c.reset()
    assert not c.broke(_chained(a, "e9", "e7"))  # new connection: no predecessor
    assert c.breaks[a] == 1
    # a null predecessor in mid-stream (the venue restarted): the book must be rebuilt
    assert c.broke({**_chained(a, "e10", "e9"), "pre_event_id": None})
    assert c.breaks[a] == 2
    # an order message whose id is gone or retyped cannot be checked: counted, never a break
    assert not c.unchecked
    assert not c.broke({"channel": a, "event": "order_created", "data": {}})
    assert not c.broke({**_chained(a, "e11", "e10"), "event_id": 11})
    assert not c.broke({"channel": a, "event": "bts:subscription_succeeded", "data": {}})
    assert dict(c.unchecked) == {a: 2} and c.breaks[a] == 2 and c.checked[a] == 4


def test_market_order_lines_parse_and_an_off_grid_delete_price_is_rounded_and_flagged() -> None:
    """A market buy as the venue sends it (seen live 2026-12-24): created with size 0 at
    999999999.00, deleted with its average execution price, which is off the tick grid."""
    made = order_msg("order_created", 7, 0, 99_999_999_900, 0, 1_000, sub=1)
    assert made["data"]["price_str"] == "999999999.00" and made["data"]["amount_str"] == "0E-8"
    made["data"]["amount_str"] = "0"
    assert parse_ws(made, SPEC) == Add(1_000, 7, Side.BID, 99_999_999_900, 0, 1)
    gone = order_msg("order_deleted", 7, 0, 153765, 100, 1_000, sub=1)
    gone["data"]["price_str"] = "1537.65063961"
    assert parse_ws(gone, SPEC) == Delete(1_000, 7, Side.BID, 153765, 100, False)
    gone["data"]["price_str"] = "1537.655"  # half-way: to the even tick
    assert parse_ws(gone, SPEC) == Delete(1_000, 7, Side.BID, 153766, 100, False)
    gone["data"]["price_str"] = "1537.65"
    ev = parse_ws(gone, SPEC)
    assert ev == Delete(1_000, 7, Side.BID, 153765, 100) and isinstance(ev, Delete) and ev.px_exact
    # a created or changed order's price is a book price: off the grid it is refused
    for kind in ("order_created", "order_changed"):
        bad = order_msg(kind, 8, 0, 153765, 100, 1_000)
        bad["data"]["price_str"] = "1537.65063961"
        with pytest.raises(ValueError):
            parse_ws(bad, SPEC)
        assert parses(bad, {"btcusd": SPEC}) is False
        assert parses(bad, {"ethusd": SPEC}) is True  # not one of our channels
    assert parses(gone, {"btcusd": SPEC}) and parses({"event": "bts:heartbeat"}, {"btcusd": SPEC})
    missing = order_msg("order_created", 8, 0, 153765, 100, 1_000)
    del missing["data"]["id_str"]
    assert parses(missing, {"btcusd": SPEC}) is False


def test_reorder_releases_in_exchange_time_after_the_hold() -> None:
    ro = Reorder(hold_us=500)
    a, b, c = Add(100, 1, Side.BID, 10, 1), Add(200, 2, Side.BID, 10, 1), Add(300, 3, Side.BID, 10, 1)
    late_print = Trade(100, 9, 10, 1, Side.ASK, 1, 5)  # same exchange time as a, arrives after c
    ro.push(a, 1_000)
    ro.push(b, 1_010)
    ro.push(c, 1_020)
    assert list(ro.release(1_499)) == []  # nothing is 500 old yet
    ro.push(late_print, 1_030)
    # the print goes ahead of a (same exchange time), so all three wait until it is due at 1,530
    assert list(ro.release(1_529)) == [] and len(ro) == 4
    assert list(ro.release(1_530)) == [(late_print, 1_030), (a, 1_000), (b, 1_010), (c, 1_020)]
    assert dict(ro.stats) == {"events": 4, "moved": 3}  # a, b and c left after a later arrival
    # inside one exchange timestamp: prints first, then order messages in arrival order
    ro = Reorder(hold_us=500)
    same: list[Add | Trade] = [Add(100, i, Side.BID, 10, 1) for i in range(4)]
    same.insert(2, Trade(100, 9, 10, 1, Side.ASK, 1, 5))
    for i, e in enumerate(same):
        ro.push(e, 1_000 + i)
    assert [e for e, _ in ro.release(None)] == [same[2], same[0], same[1], same[3], same[4]]
    # an earlier timestamp still goes before a later print
    ro = Reorder(hold_us=500)
    ro.push(Trade(200, 9, 10, 1, Side.ASK, 1, 5), 1_000)
    ro.push(a, 1_001)
    assert [e.ts for e, _ in ro.release(None)] == [100, 200]


def test_reorder_counts_an_event_that_misses_the_hold_and_zero_hold_is_arrival_order() -> None:
    ro = Reorder(hold_us=500)
    b = Add(200, 2, Side.BID, 10, 1)
    too_late = Trade(100, 9, 10, 1, Side.ASK, 1, 5)
    ro.push(b, 1_000)
    assert list(ro.release(1_500)) == [(b, 1_000)]
    ro.push(too_late, 1_600)  # its place in exchange time has gone by
    assert list(ro.release(2_100)) == [(too_late, 1_600)]
    assert dict(ro.stats) == {"events": 2, "late": 1}
    ro = Reorder(hold_us=0)
    out = []
    for r, e in ((1, b), (2, too_late)):
        ro.push(e, r)
        out += [x for x, _ in ro.release(r)]
    assert out == [b, too_late] and ro.stats["late"] == 1 and "moved" not in ro.stats
