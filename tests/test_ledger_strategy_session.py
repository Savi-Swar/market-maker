"""Attribution, strategies, and the session end to end (CLI entry point)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from market_maker import main
from market_maker.book import Book
from market_maker.events import QTY_SCALE, Add, Side, Snapshot
from market_maker.ledger import Fill, Ledger
from market_maker.recorder import RecordWriter
from market_maker.strategy import AvellanedaStoikov, EwmaVol, NaiveTouch
from tests.synth import make_flow, run_flow, to_records

S1 = 1_000_000


# ---- ledger ----------------------------------------------------------------------------------
def test_ledger_hand_example() -> None:
    led = Ledger(2, fee_bps={"base": 30.0, "zero": 0.0})
    led.advance(10 * S1, 20010)
    led.fill(Fill(10 * S1, Side.BID, 10000, QTY_SCALE, 20010))  # buy 1 at 100.00, mid 100.05
    led.advance(11 * S1, 20000)  # 1 s later mid 100.00
    led.advance(20 * S1, 20030)  # 10 s later mid 100.15
    snap = led.snapshot(30 * S1, 20020, final=True)  # end mid 100.10 (60 s markout clipped)
    assert snap["spread_usd"] == pytest.approx(0.05)
    assert snap["adverse_usd"]["1"] == pytest.approx(-0.05)
    assert snap["adverse_usd"]["10"] == pytest.approx(0.10)
    assert snap["adverse_usd"]["60"] == pytest.approx(0.05)  # clipped: marked at the end mid
    assert snap["inventory_usd"] == pytest.approx(0.0)
    assert snap["pnl_prefee_usd"] == pytest.approx(0.10)
    assert snap["fees_usd"] == {"base": pytest.approx(0.30), "zero": 0.0}
    assert snap["clipped_markouts"] == 1 and snap["identity_ok"]
    assert snap["inv_abs_time"] == pytest.approx(10.0)  # 1 unit held from 10 s to 20 s


def test_ledger_identity_and_total_on_random_fills() -> None:
    rng = random.Random(3)
    led = Ledger(2)
    mid2 = 2_000_000
    cash = 0.0
    inv = 0
    for i in range(5_000):
        ts = i * 200_000
        mid2 += rng.choice((-2, 0, 2))
        led.advance(ts, mid2)
        if rng.random() < 0.3:
            side = Side(rng.randint(0, 1))
            px = mid2 // 2 + rng.randint(-3, 3)
            q = rng.randint(1, 5) * 100_000
            led.fill(Fill(ts, side, px, q, mid2))
            cash -= side.sign * q * px
            inv += side.sign * q
    snap = led.snapshot(5_000 * 200_000, mid2)
    assert snap["identity_ok"]
    total = (cash + inv * mid2 / 2) / 100 / QTY_SCALE  # independent mark-to-market
    assert snap["pnl_prefee_usd"] == pytest.approx(total, abs=1e-9)
    parts = snap["spread_usd"] + snap["adverse_usd"]["60"] + snap["inventory_usd"]
    assert parts == pytest.approx(total, abs=1e-9)
    assert (
        led.snapshot(5_000 * 200_000, mid2)["pending_markouts"] == snap["pending_markouts"]
    )  # no side effects


# ---- strategies ------------------------------------------------------------------------------
def touch_book(bid: int = 10000, ask: int = 10001) -> Book:
    b = Book()
    b.load(Snapshot(1, ((bid, 10**8, 1),), ((ask, 10**8, 2),)))
    return b


def test_naive_joins_touch_and_respects_the_cap() -> None:
    s = NaiveTouch(lot=10, max_lots=2, tick=1)
    q = s.quotes(0, touch_book(), inv=0)
    assert q is not None and q.bid is not None and q.ask is not None
    assert (q.bid.px, q.ask.px, q.bid.qty) == (10000, 10001, 10)
    q = s.quotes(0, touch_book(), inv=20)
    assert q is not None and q.bid is None and q.ask is not None
    q = s.quotes(0, touch_book(), inv=-20)
    assert q is not None and q.ask is None and q.bid is not None


def test_ewma_vol() -> None:
    v = EwmaVol(sample_us=S1, half_life_s=10, warmup=3)
    for i in range(10):
        v.update(i * S1, 20000)
    assert v.ready and v.var == 0.0
    v2 = EwmaVol(sample_us=S1, half_life_s=1e9, warmup=1)
    mids = [20000, 20002, 20000, 20002, 20000]
    for i, m in enumerate(mids):
        v2.update(i * S1, m)
    r = math.log(20002 / 20000) * 1e4
    assert v2.var == pytest.approx(r * r, rel=1e-3)


def test_avellaneda_stoikov_skew_spread_and_clamp() -> None:
    s = AvellanedaStoikov(lot=10, max_lots=5, tick=1, gamma=0.1, k=1.0, tau_s=60)
    s.vol.var, s.vol.n = 0.5, 1000
    r0, h0 = s.offsets_bps(0)
    assert r0 == 0 and h0 == pytest.approx((0.1 * 0.5 * 60 + 20 * math.log(1.1)) / 2)
    r_long, _ = s.offsets_bps(2)
    assert r_long == pytest.approx(-2 * 0.1 * 0.5 * 60)  # long: reservation below mid
    b = touch_book(1_000_000, 1_000_002)  # mid 10000.01, 1 bp = 100 ticks
    flat = s.quotes(0, b, inv=0)
    long = s.quotes(0, b, inv=20)
    assert flat is not None and long is not None
    assert flat.bid is not None and flat.ask is not None and long.bid is not None and long.ask is not None
    assert long.bid.px < flat.bid.px and long.ask.px < flat.ask.px
    assert flat.bid.px < 1_000_002 and flat.ask.px > 1_000_000
    tight = AvellanedaStoikov(lot=10, max_lots=5, tick=1, gamma=0.1, k=1e9, tau_s=1e-9)
    tight.vol.var, tight.vol.n = 1e-9, 1000
    q = tight.quotes(0, b, inv=0)
    assert q is not None and q.bid is not None and q.ask is not None
    assert q.bid.px <= 1_000_001 and q.ask.px >= 1_000_001  # never crosses the book
    cold = AvellanedaStoikov(lot=10, max_lots=5, tick=1)
    q = cold.quotes(0, b, inv=0)
    assert q is not None and q.bid is None and q.ask is None  # not warmed up


# ---- session end to end ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def replay_out(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    tmp = tmp_path_factory.mktemp("replay")
    flow = make_flow(11, n=3000)
    ex = run_flow(flow, snap_after=30, check_after=(500, 1500, 2500))
    recs = to_records(ex)
    raw = tmp / "fixture.jsonl.zst"
    w = RecordWriter(raw)
    for r in recs:
        w.write(r)
    w.close()
    out = tmp / "agg.jsonl"
    assert main(["replay", str(raw), "--out", str(out), "--pairs", "btcusd", "--round-s", "5"]) == 0
    return [json.loads(x) for x in out.read_text().splitlines()], recs


def test_session_output_structure(
    replay_out: tuple[list[dict[str, object]], list[dict[str, object]]],
) -> None:
    lines, _ = replay_out
    kinds = [x["kind"] for x in lines]
    assert kinds[0] == "header" and kinds[-2:] == ["final", "end"] and kinds.count("round") >= 3
    final = lines[-2]
    pairs = final["pairs"]
    assert isinstance(pairs, dict)
    agents = pairs["btcusd"]["agents"]
    assert len(agents) == 2 * (6 + 3 + 2) + 1  # strategies x (models + 3 variants + 2 latencies) + as:micro
    assert all(a["identity_ok"] for a in agents.values())
    assert any(a["fills"] > 0 for a in agents.values())
    feed = final["feed"]
    assert isinstance(feed, dict)
    checks = feed["pairs"]["btcusd"]["book_checks"]
    assert checks["n"] == 3 and checks["exact"] == 3 and checks["skipped"] == 0
    assert checks["all_levels_qty_match"] == 1.0 and checks["order_id_jaccard"] == 1.0


def test_book_check_waits_for_feed_messages_sent_before_the_snapshot(tmp_path: Path) -> None:
    """A busy host can handle the REST reply before feed messages that were sent earlier.
    Here each reply is handled while 200 ms of earlier feed is still unread; the comparison
    must wait for the stream to pass the snapshot's time, and then it is exact."""
    ex = run_flow(make_flow(11, n=3000), snap_after=30, check_after=(500, 1500, 2500))
    recs = to_records(ex)
    early: list[dict[str, object]] = []
    held = 0
    checks = [r for r in recs if r["c"] == "check"]
    for r in recs:
        if r["c"] == "check":
            continue
        if r["c"] == "ws":
            ts = int(json.loads(r["m"]).get("data", {}).get("microtimestamp", 0))
            for c in list(checks):
                snap_ts = int(json.loads(c["m"])["microtimestamp"])
                if ts > snap_ts - 200_000:
                    early.append({**c, "r": r["r"]})
                    checks.remove(c)
                    held += ts <= snap_ts
        early.append(r)
    assert not checks and held == 3  # every reply really does jump ahead of earlier feed
    raw = tmp_path / "early.jsonl.zst"
    w = RecordWriter(raw)
    for r in early:
        w.write(r)
    w.close()
    out = tmp_path / "agg.jsonl"
    assert main(["replay", str(raw), "--out", str(out), "--pairs", "btcusd", "--round-s", "5"]) == 0
    final = [json.loads(x) for x in out.read_text().splitlines()][-2]
    got = final["feed"]["pairs"]["btcusd"]["book_checks"]
    assert got["n"] == 3 and got["exact"] == 3 and got["skipped"] == 0, got


def test_compare_books_measures_by_hand() -> None:
    """Each of the five measures on books that differ in exactly one way. 12 levels a side, so
    the top 10 and the whole book are different sets."""
    from market_maker.session import compare_books

    def rows(
        side: str, changes: dict[int, tuple[int, int]] | None = None
    ) -> tuple[tuple[int, int, int], ...]:
        """(px, qty, oid) for 12 levels; ``changes`` maps a level number to (qty, oid)."""
        out = []
        for i in range(12):
            px = 1000 - i if side == "bid" else 1002 + i
            qty, oid = (changes or {}).get(i, (10 + i, (1 if side == "bid" else 2) * 100 + i))
            out.append((px, qty, oid))
        return tuple(out)

    def book_of(bids: tuple[tuple[int, int, int], ...], asks: tuple[tuple[int, int, int], ...]) -> Book:
        b = Book()
        b.load(Snapshot(0, bids, asks))
        return b

    mine = book_of(rows("bid"), rows("ask"))
    same = {
        "top10_bid_qty_match": 1.0,
        "top10_ask_qty_match": 1.0,
        "all_levels_qty_match": 1.0,
        "order_id_jaccard": 1.0,
        "best_match": 1.0,
    }

    def got(
        bids: tuple[tuple[int, int, int], ...], asks: tuple[tuple[int, int, int], ...]
    ) -> dict[str, float]:
        return compare_books(mine, Snapshot(0, bids, asks))

    assert got(rows("bid"), rows("ask")) == same
    # one size among the top 10 asks: 9 of 10 there, 23 of 24 levels; ids and best unchanged
    assert got(rows("bid"), rows("ask", {3: (99, 203)})) == {
        **same,
        "top10_ask_qty_match": 0.9,
        "all_levels_qty_match": 23 / 24,
    }
    # the same on the bid side
    assert got(rows("bid", {3: (99, 103)}), rows("ask")) == {
        **same,
        "top10_bid_qty_match": 0.9,
        "all_levels_qty_match": 23 / 24,
    }
    # one size on the 12th ask level, outside the top 10: only the whole-book measure moves
    assert got(rows("bid"), rows("ask", {11: (99, 211)})) == {**same, "all_levels_qty_match": 23 / 24}
    # one order id differs (same size): 23 shared ids of 25 in the union
    assert got(rows("bid"), rows("ask", {5: (15, 999)})) == {**same, "order_id_jaccard": 23 / 25}
    # the venue's best ask is a level we do not have (and our last level is one it does not)
    asks = ((1001, 1, 777), *rows("ask")[:11])
    out = got(rows("bid"), asks)
    assert (
        out["best_match"] == 0.0 and out["top10_ask_qty_match"] == 0.9 and out["top10_bid_qty_match"] == 1.0
    )
    # the same for the best bid alone
    bids = ((1001, 1, 778), *rows("bid")[:11])
    out = compare_books(book_of(bids, rows("ask")), Snapshot(0, rows("bid"), rows("ask")))
    assert out["best_match"] == 0.0 and out["top10_ask_qty_match"] == 1.0


def test_book_check_counts_inexact_and_skipped_checks(tmp_path: Path) -> None:
    """Three checks: one true, one whose snapshot differs from the feed at a single level
    (every other measure still matches), one that arrives after the lagged book has passed
    its time (it cannot be compared any more). Reported: 2 compared, 1 exact, 1 skipped."""
    ex = run_flow(make_flow(11, n=3000), snap_after=30, check_after=(500, 1500, 2500))
    recs = to_records(ex)
    checks = [r for r in recs if r["c"] == "check"]
    assert len(checks) == 3
    wrong = json.loads(checks[1]["m"])
    px, amount, oid = wrong["bids"][-1]
    wrong["bids"][-1] = [px, f"{float(amount) + 1:.8f}", oid]
    checks[1]["m"] = json.dumps(wrong)
    # the first check's reply turns up at the very end, long after the lagged book passed it
    recs.remove(checks[0])
    recs.append({**checks[0], "r": int(recs[-1]["r"]) + 1})
    raw = tmp_path / "checks.jsonl.zst"
    w = RecordWriter(raw)
    for r in recs:
        w.write(r)
    w.close()
    out = tmp_path / "agg.jsonl"
    assert main(["replay", str(raw), "--out", str(out), "--pairs", "btcusd", "--round-s", "5"]) == 0
    final = [json.loads(x) for x in out.read_text().splitlines()][-2]
    got = final["feed"]["pairs"]["btcusd"]["book_checks"]
    assert (got["n"], got["exact"], got["skipped"]) == (2, 1, 1), got
    assert 0.0 < got["all_levels_qty_match"] < 1.0 and got["order_id_jaccard"] == 1.0, got
    assert got["best_match"] == 1.0, got


def test_default_agents_carry_the_flags_their_names_promise() -> None:
    """The session's agents come from ``make_agents``; an agent whose flags were wrong would
    report another model's numbers under its own name."""
    from market_maker.config import Config, make_agents

    cfg = Config()
    agents = {a.name: a for a in make_agents(cfg, "btcusd")}
    assert len(agents) == 2 * (6 + 3 + 2)
    lat = int(cfg.latency_ms * 1000)
    for s in ("naive", "as"):
        for m in cfg.models:
            a = agents[f"{s}/{m}"]
            assert (a.model.name, a.order_info, a.cross_passive, a.latency_us) == (m, True, True, lat)
            assert a.full == (m == "l3") and a.strategy.name == s
        a = agents[f"{s}/l3:aggr-only"]
        assert (a.model.name, a.order_info, a.cross_passive, a.full) == ("l3", True, False, True)
        a = agents[f"{s}/l3:queue-only"]
        assert (a.model.name, a.order_info, a.cross_passive, a.full) == ("l3", False, True, False)
        a = agents[f"{s}/l2_back:prints-only"]
        assert (a.model.name, a.order_info, a.cross_passive, a.full) == ("l2_back", True, False, False)
        for ms in cfg.latency_variants_ms:
            a = agents[f"{s}/l3@{ms:g}ms"]
            assert (a.model.name, a.full, a.cross_passive, a.latency_us) == ("l3", True, True, int(ms * 1000))
            assert a.latency_us != lat
    assert len({id(a.ledger) for a in agents.values()}) == len(agents)  # nothing shared
    assert len({id(a.model) for a in agents.values()}) == len(agents)


def test_session_output_holds_no_raw_market_data(
    replay_out: tuple[list[dict[str, object]], list[dict[str, object]]],
) -> None:
    """No order id and no price from the input may appear anywhere in the public output."""
    lines, recs = replay_out
    text = "\n".join(json.dumps(x) for x in lines)
    ids: set[str] = set()
    prices: set[str] = set()
    for r in recs:
        if r["c"] != "ws":
            continue
        m = json.loads(str(r["m"]))
        d = m.get("data") or {}
        for k in ("id_str", "buy_order_id", "sell_order_id"):
            if k in d:
                ids.add(str(d[k]))
        if "price_str" in d:
            prices.add(d["price_str"])
    assert ids and prices
    leaked = [x for x in ids | prices if f'"{x}"' in text or f": {x}," in text or f":{x}," in text]
    assert not leaked, leaked[:5]
    for key in ('"mid"', '"price"', '"px"', '"bids"', '"asks"', '"oid"'):
        assert key not in text


def test_replay_is_deterministic(tmp_path: Path) -> None:
    flow = make_flow(5, n=800)
    recs = to_records(run_flow(flow, snap_after=30))
    raw = tmp_path / "f.jsonl"
    raw.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    outs = []
    for i in range(2):
        out = tmp_path / f"o{i}.jsonl"
        main(["replay", str(raw), "--out", str(out), "--pairs", "btcusd"])
        final = [json.loads(x) for x in out.read_text().splitlines()][-2]
        outs.append(json.dumps(final["pairs"], sort_keys=True))
    assert outs[0] == outs[1]


def test_add_event_dataclass_is_hashable() -> None:
    assert {Add(1, 2, Side.BID, 3, 4)} == {Add(1, 2, Side.BID, 3, 4)}


def test_session_reports_chain_breaks_and_gap_reasons() -> None:
    from market_maker.config import Config
    from market_maker.session import Session

    def ws(r: int, eid: str, pre: str, pair: str = "btcusd") -> dict[str, object]:
        m = {
            "channel": f"live_orders_{pair}",
            "event": "bts:noop",
            "event_id": eid,
            "pre_event_id": pre,
            "data": {},
        }
        return {"r": r, "c": "ws", "m": json.dumps(m)}

    s = Session(Config(), None)
    for rec in [
        ws(1, "a1", "a0"),
        ws(2, "a2", "a1"),
        {"r": 3, "c": "gap", "pair": "btcusd", "m": "chain_break"},
        ws(3, "a4", "a3"),
        ws(4, "b1", "b0", "ethusd"),
        {"r": 5, "c": "gap", "pair": None, "m": "reconnect"},
        ws(6, "a9", "a7"),  # first after the reconnect: not a break
    ]:
        s.feed_record(rec)
    feed = s.feed_stats()["pairs"]
    assert feed["btcusd"]["chain"] == {"checked": 2, "breaks": 1, "unchecked": 0}
    assert feed["btcusd"]["gaps"] == {"chain_break": 1, "reconnect": 1}
    assert feed["ethusd"]["chain"] == {"checked": 0, "breaks": 0, "unchecked": 0}
    assert feed["ethusd"]["gaps"] == {"reconnect": 1}


def _replay_records(recs: list[dict[str, object]], reorder_ms: float = 500.0) -> tuple[Any, dict[str, Any]]:
    from market_maker.config import Config
    from market_maker.session import Session

    s = Session(Config(pairs=("btcusd",), round_s=5, reorder_ms=reorder_ms), None)
    for rec in recs:
        s.feed_record(rec)
    return s, s.close()


def test_a_refused_message_resets_its_pair_instead_of_ending_the_session() -> None:
    ex = run_flow(make_flow(11, n=1500), snap_after=30)
    recs = to_records(ex)
    clean, _ = _replay_records(recs)
    assert clean.seqs["btcusd"].live and clean.feed_stats()["pairs"]["btcusd"]["parse_errors"] == 0
    cut = 900
    bad = json.loads(str(recs[cut]["m"]))
    assert bad["event"].startswith("order_")
    bad["event"] = "order_created"
    bad["data"]["price_str"] = "49744.61063961"  # 8 decimals on a 2-decimal pair
    broken = [*recs[:cut], {**recs[cut], "m": json.dumps(bad)}, *recs[cut + 1 :]]
    s, final = _replay_records(broken)
    feed = final["feed"]["pairs"]["btcusd"]
    assert feed["parse_errors"] == 1 and feed["gaps"] == {}  # a gap line is the client's to write
    # the pair started over: unsynced (a replay has no new snapshot), every paper order withdrawn
    assert not s.seqs["btcusd"].live and feed["sequencer"]["gaps"] == 1
    assert all(not a.orders for a in s.engines["btcusd"].agents)
    assert all(a["identity_ok"] for a in final["pairs"]["btcusd"]["agents"].values())
    # nothing after the refused message reached the engine
    assert s.engines["btcusd"].stats["events"] < clean.engines["btcusd"].stats["events"]


def _two_pairs() -> list[dict[str, Any]]:
    """Two synthetic pairs in one recording, merged by arrival time, every order message with
    an event id that names its predecessor on the channel."""

    def one(seed: int, pair: str) -> list[dict[str, Any]]:
        out, last = [], None
        for i, rec in enumerate(to_records(run_flow(make_flow(seed, n=1500), snap_after=30))):
            rec = {**rec, "m": str(rec["m"]).replace("btcusd", pair)}
            if "pair" in rec:
                rec["pair"] = pair
            if rec["c"] == "ws":
                m = json.loads(rec["m"])
                if str(m.get("event", "")).startswith("order_"):
                    m["event_id"], m["pre_event_id"] = f"{pair}-{i}", last
                    last = m["event_id"]
                    rec["m"] = json.dumps(m)
            out.append(rec)
        return out

    return sorted([*one(11, "btcusd"), *one(12, "ethusd")], key=lambda r: int(r["r"]))


def test_a_refused_message_leaves_the_other_pair_and_the_chain_alone() -> None:
    from market_maker.config import Config
    from market_maker.session import Session

    def replay(recs: list[dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
        s = Session(Config(pairs=("btcusd", "ethusd"), round_s=5), None)
        for rec in recs:
            s.feed_record(rec)
        return s, s.close()

    recs = _two_pairs()
    clean, clean_final = replay(recs)
    assert clean.seqs["btcusd"].live and clean.seqs["ethusd"].live
    assert sum(a["fills"] for a in clean_final["pairs"]["ethusd"]["agents"].values()) > 0
    cut = next(
        i
        for i, r in enumerate(recs)
        if i > len(recs) // 2 and r["c"] == "ws" and '"order_created"' in r["m"] and "btcusd" in r["m"]
    )
    bad = json.loads(recs[cut]["m"])
    bad["data"]["price_str"] = "49744.61063961"
    s, final = replay([*recs[:cut], {**recs[cut], "m": json.dumps(bad)}, *recs[cut + 1 :]])
    feed = final["feed"]["pairs"]
    assert feed["btcusd"]["parse_errors"] == 1 and not s.seqs["btcusd"].live
    # the other pair: no gap, same book, same paper orders, same fills as without the bad message
    assert feed["ethusd"]["parse_errors"] == 0 and feed["ethusd"]["sequencer"].get("gaps", 0) == 0
    assert s.seqs["ethusd"].live and final["pairs"]["ethusd"] == clean_final["pairs"]["ethusd"]
    assert any(a.orders for a in s.engines["ethusd"].agents)
    # the chain is not restarted: every message after the first on its channel is still checked
    for p in ("btcusd", "ethusd"):
        assert feed[p]["chain"] == clean_final["feed"]["pairs"][p]["chain"]
        assert feed[p]["chain"]["checked"] > 1000 and feed[p]["chain"]["breaks"] == 0


def test_a_refused_record_that_is_not_a_pair_message_is_raised() -> None:
    """Only a WebSocket message on one of the session's pairs is turned into a gap. A REST
    body or a record kind the parser refuses is an error of the recording, not of the feed."""
    from market_maker.config import Config
    from market_maker.session import Session

    s = Session(Config(pairs=("btcusd",), round_s=5), None)
    with pytest.raises(KeyError):
        s.feed_record({"r": 1, "c": "rest", "pair": "btcusd", "m": json.dumps({"status": "error"})})
    with pytest.raises(ValueError, match="unknown record kind"):
        s.feed_record({"r": 2, "c": "zzz", "m": "{}"})


def test_session_reports_order_messages_the_chain_could_not_check() -> None:
    recs = to_records(run_flow(make_flow(11, n=300), snap_after=30))  # synthetic messages carry no ids
    n = sum(
        1
        for r in recs
        if r["c"] == "ws" and str(json.loads(str(r["m"])).get("event", "")).startswith("order_")
    )
    _, final = _replay_records(recs)
    assert n > 100 and final["feed"]["pairs"]["btcusd"]["chain"] == {
        "checked": 0,
        "breaks": 0,
        "unchecked": n,
    }


def test_delay_is_measured_at_arrival_not_at_release() -> None:
    """Every synthetic message arrives 50 ms after its exchange time. The 500 ms hold must not
    show in the delay histogram: it is the same with and without the hold."""
    from market_maker.session import DELAY_EDGES_MS

    recs = to_records(run_flow(make_flow(11, n=1500), snap_after=30))
    held, held_final = _replay_records(recs)
    _, plain_final = _replay_records(recs, reorder_ms=0.0)
    hist = held_final["feed"]["pairs"]["btcusd"]["delay_hist"]
    assert hist == plain_final["feed"]["pairs"]["btcusd"]["delay_hist"]
    b50 = DELAY_EDGES_MS.index(50) + 1  # the bucket [50, 100) ms
    replayed = held.seqs["btcusd"].stats["buffer_replayed"]  # waited for the snapshot, so later
    assert hist[b50] > 1000 and sum(hist) - hist[b50] <= replayed
    assert sum(hist[DELAY_EDGES_MS.index(500) + 1 :]) == 0


def test_session_counts_off_grid_delete_prices_and_keeps_going() -> None:
    ex = run_flow(make_flow(11, n=1500), snap_after=30)
    recs = to_records(ex)
    _, clean_final = _replay_records(recs)
    idx = next(
        i for i, r in enumerate(recs) if i > 600 and r["c"] == "ws" and '"order_deleted"' in str(r["m"])
    )
    odd = json.loads(str(recs[idx]["m"]))
    odd["data"]["price_str"] = odd["data"]["price_str"] + "063961"
    s, final = _replay_records([*recs[:idx], {**recs[idx], "m": json.dumps(odd)}, *recs[idx + 1 :]])
    feed = final["feed"]["pairs"]["btcusd"]
    assert feed["off_grid_delete_prices"] == 1 and feed["parse_errors"] == 0 and s.seqs["btcusd"].live
    # a deleted order's price is not used: the run is the same as without the odd price
    assert final["pairs"] == clean_final["pairs"]
    assert clean_final["feed"]["pairs"]["btcusd"]["off_grid_delete_prices"] == 0


def test_session_reorders_late_prints_and_reports_them() -> None:
    ex = run_flow(make_flow(11, n=1500), snap_after=30)
    recs = to_records(ex)
    _, in_order = _replay_records(recs)
    base = in_order["feed"]["pairs"]["btcusd"]["reorder"]
    assert base["events"] > 1000 and base["late"] == 0
    # deliver every print 40 ms late, behind order messages with later exchange timestamps
    late: list[dict[str, object]] = []
    for r in recs:
        if r["c"] == "ws" and '"live_trades_btcusd"' in str(r["m"]) and '"trade"' in str(r["m"]):
            late.append({**r, "r": int(str(r["r"])) + 40_000})
        else:
            late.append(r)
    late.sort(key=lambda r: int(str(r["r"])))  # stable: equal times keep their order
    _, fixed = _replay_records(late)
    moved = fixed["feed"]["pairs"]["btcusd"]["reorder"]
    assert moved["moved"] > 0 and moved["late"] == 0
    # with the buffer the late delivery changes nothing
    assert fixed["pairs"] == in_order["pairs"]
    # without it the level models count executions twice; the order-level model does not move
    _, raw = _replay_records(late, reorder_ms=0.0)
    a_fixed, a_raw = fixed["pairs"]["btcusd"]["agents"], raw["pairs"]["btcusd"]["agents"]
    assert a_raw["naive/l2_back"]["fills"] > a_fixed["naive/l2_back"]["fills"]
    assert raw["feed"]["pairs"]["btcusd"]["reorder"]["late"] > 0


def test_events_still_held_go_to_the_engine_ahead_of_a_gap() -> None:
    from market_maker.config import Config
    from market_maker.session import Session

    assert Config().reorder_ms == 500.0
    s = Session(Config(pairs=("btcusd",), round_s=5), None)
    assert s.reorder["btcusd"].hold_us == 500_000
    recs = to_records(run_flow(make_flow(11, n=1500), snap_after=30))
    cut = 900
    for rec in recs[:cut]:
        s.feed_record(rec)
    held = len(s.reorder["btcusd"])
    seen = s.engines["btcusd"].stats["events"]
    assert held > 0 and s.seqs["btcusd"].stats["events"] == seen + held
    s.feed_record({"r": recs[cut - 1]["r"], "c": "gap", "pair": "btcusd", "m": "chain_break"})
    # they arrived before the break, so they are applied before the book is dropped
    assert len(s.reorder["btcusd"]) == 0
    assert s.engines["btcusd"].stats["events"] == seen + held
    assert s.engines["btcusd"].stats["gaps"] == 1 and not s.seqs["btcusd"].live
