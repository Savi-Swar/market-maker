"""One scenario per fill rule. Each test fails if its rule is removed or changed.

Book: bids at 100 and below, asks at 101 and above, prices in ticks. Paper orders are placed
directly (no strategy) with zero latency unless a test says otherwise.
"""

from __future__ import annotations

from market_maker.engine import Agent, PairEngine
from market_maker.events import (
    SUB_FOK,
    SUB_IOC,
    SUB_MOC,
    Add,
    Change,
    Delete,
    Event,
    Gap,
    Side,
    Snapshot,
    Trade,
)
from market_maker.queue import MODELS
from market_maker.stream import Reorder
from tests.helpers import SPEC, filled, hold_agent, place

B, S = Side.BID, Side.ASK
T0 = 1_000


def book(*bids: tuple[int, int, int], asks: tuple[tuple[int, int, int], ...] = ((101, 10, 900),)) -> Snapshot:
    """bids/asks as (px, qty, oid)."""
    return Snapshot(T0, tuple(bids), asks)


def run(events: list[Event], agents: list[Agent]) -> PairEngine:
    eng = PairEngine("btcusd", SPEC.price_decimals, agents)
    for e in events:
        eng.on_event(e)
    eng.flush()
    return eng


def all_agents(**kw: bool) -> dict[str, Agent]:
    return {m: hold_agent(m, **kw) for m in MODELS}


def sell_print(ts: int, px: int, qty: int, passive: int, aggr: int = 999) -> Trade:
    return Trade(ts, ts, px, qty, S, passive, aggr)


def fills(agents: dict[str, Agent]) -> dict[str, int]:
    return {m: filled(a) for m, a in agents.items()}


# ---- L3: queue ahead -------------------------------------------------------------------------
def test_l3_fills_on_a_print_behind_us_only_after_the_queue_ahead_is_gone() -> None:
    ag = all_agents()
    for a in ag.values():
        place(a, B, 100, 2, active_ts=T0 + 1)
    ev: list[Event] = [
        book((100, 5, 1), (100, 3, 2)),
        Add(T0 + 1, 3, B, 100, 4),  # behind us (we activate at T0+1 before this event)
        sell_print(T0 + 2, 100, 5, passive=1),  # ahead order 1 filled: not us
        Delete(T0 + 2, 1, B, 100, 0),
        Delete(T0 + 3, 2, B, 100, 0),  # ahead order 2 cancelled
        sell_print(T0 + 4, 100, 2, passive=3),  # behind order printed: would have been us
        Change(T0 + 4, 3, B, 100, 2),
        Add(T0 + 5, 4, B, 99, 1),
    ]
    run(ev, list(ag.values()))
    got = fills(ag)
    assert got["l3"] == 2
    # L2 back-of-queue assumes the cancel came from behind: still 3 ahead, no fill
    assert got["l2_back"] == 0
    assert got["touch"] == 2  # any print at our price
    assert got["through"] == 0  # never at our own price
    assert got["pro_rata"] == 2 * 2 // (4 + 2)  # share of a 2-unit print: rounds down to 0


def test_l3_waits_for_same_timestamp_cancels_ahead() -> None:
    """The print behind us arrives before the cancel of the last order ahead, same microsecond."""
    a = hold_agent("l3")
    place(a, B, 100, 2, active_ts=T0 + 1)
    run(
        [
            book((100, 5, 1)),
            Add(T0 + 1, 3, B, 100, 4),
            sell_print(T0 + 2, 100, 2, passive=3),
            Delete(T0 + 2, 1, B, 100, 5),
            Change(T0 + 2, 3, B, 100, 2),
            Add(T0 + 3, 4, B, 99, 1),
        ],
        [a],
    )
    assert filled(a) == 2 and a.model.stats["priority_violations"] == 0


def test_l3_print_on_an_ahead_order_after_its_delete_is_not_ours() -> None:
    a = hold_agent("l3")
    place(a, B, 100, 2, active_ts=T0 + 1)
    run(
        [
            book((100, 5, 1)),
            Add(T0 + 1, 3, B, 100, 4),
            Delete(T0 + 2, 1, B, 100, 0),  # the fill's delete arrives before its print
            sell_print(T0 + 2, 100, 5, passive=1),
            Add(T0 + 3, 4, B, 99, 1),
        ],
        [a],
    )
    assert filled(a) == 0


def test_l3_counts_a_priority_violation_and_does_not_fill() -> None:
    a = hold_agent("l3")
    place(a, B, 100, 2, active_ts=T0 + 1)
    run(
        [
            book((100, 5, 1)),
            Add(T0 + 1, 3, B, 100, 4),
            sell_print(T0 + 2, 100, 2, passive=3),  # behind us printed while order 1 still rests
            Change(T0 + 2, 3, B, 100, 2),
            Add(T0 + 3, 4, B, 99, 1),
        ],
        [a],
    )
    assert filled(a) == 0 and a.model.stats["priority_violations"] == 1


def test_l3_order_amended_up_falls_behind_us() -> None:
    a = hold_agent("l3")
    place(a, B, 100, 2, active_ts=T0 + 1)
    run(
        [
            book((100, 5, 1)),
            Change(T0 + 1, 1, B, 100, 9),  # amended up: loses priority, now behind us
            sell_print(T0 + 2, 100, 3, passive=1),
            Change(T0 + 2, 1, B, 100, 6),
            Add(T0 + 3, 4, B, 99, 1),
        ],
        [a],
    )
    assert filled(a) == 2


def test_l3_partial_fills_of_ahead_orders_reduce_the_queue_once() -> None:
    """Change and print of the same execution, in either order, count once."""
    for change_first in (True, False):
        a = hold_agent("l3")
        place(a, B, 100, 2, active_ts=T0 + 1)
        pr = sell_print(T0 + 2, 100, 3, passive=1)
        ch = Change(T0 + 2, 1, B, 100, 2)
        run(
            [
                book((100, 5, 1)),
                Add(T0 + 1, 3, B, 100, 4),
                *([ch, pr] if change_first else [pr, ch]),
                sell_print(T0 + 3, 100, 2, passive=1),  # the remaining 2 ahead
                Delete(T0 + 3, 1, B, 100, 0),
                sell_print(T0 + 4, 100, 1, passive=3),  # now behind us
                Add(T0 + 5, 4, B, 99, 1),
            ],
            [a],
        )
        assert filled(a) == 1, change_first


# ---- L2 models ------------------------------------------------------------------------------
def test_l2_back_and_prop_differ_on_cancels() -> None:
    ag = {m: hold_agent(m) for m in ("l2_back", "l2_prop")}
    for a in ag.values():
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((100, 50, 1), (100, 50, 2)),
            Delete(T0 + 1, 1, B, 100, 50),  # half the level cancels (ahead of us, in fact)
            Add(T0 + 2, 5, B, 99, 1),
            sell_print(T0 + 3, 100, 60, passive=2),
            Change(T0 + 3, 2, B, 100, 0),
            Add(T0 + 4, 6, B, 99, 1),
        ],
        list(ag.values()),
    )
    # back-of-queue: ahead 100 capped to the level (50); print 60 -> 10 excess -> fill 10
    # proportional: cancel 50 of 100 removes half of ahead (50): ahead 50 -> capped 50 -> same
    got = fills(ag)
    assert got["l2_back"] == 10 and got["l2_prop"] == 10
    ag2 = {m: hold_agent(m) for m in ("l2_back", "l2_prop")}
    for a in ag2.values():
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((100, 50, 1), (100, 50, 2)),
            Add(T0 + 1, 3, B, 100, 100),  # behind us: level 200, ahead 100
            Delete(T0 + 2, 3, B, 100, 100),  # cancels 100 of 200
            sell_print(T0 + 3, 100, 60, passive=1),
            Change(T0 + 3, 1, B, 100, 0),
            Add(T0 + 4, 6, B, 99, 1),
        ],
        list(ag2.values()),
    )
    got2 = fills(ag2)
    assert got2["l2_back"] == 0  # ahead 100, print 60
    assert got2["l2_prop"] == 10  # ahead 100 * (1 - 100/200) = 50; print 60 -> 10 excess


def test_pro_rata_share() -> None:
    a = hold_agent("pro_rata")
    place(a, B, 100, 10, active_ts=T0 + 1)
    run([book((100, 90, 1)), sell_print(T0 + 2, 100, 50, passive=1), Add(T0 + 3, 4, B, 99, 1)], [a])
    assert filled(a) == 50 * 10 // 100


# ---- shared rules ---------------------------------------------------------------------------
def test_trade_through_fills_every_model() -> None:
    ag = all_agents()
    for a in ag.values():
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [book((100, 5, 1), (99, 5, 2)), sell_print(T0 + 2, 99, 4, passive=2), Add(T0 + 3, 4, B, 98, 1)],
        list(ag.values()),
    )
    got = fills(ag)
    assert got["touch"] == 10
    assert all(got[m] == 4 for m in MODELS if m != "touch"), got


def test_passive_crossing_order_fills_only_when_we_are_strictly_better() -> None:
    ag = all_agents()
    off = hold_agent("l3", cross_passive=False)
    for a in [*ag.values(), off]:
        place(a, B, 100, 10, active_ts=T0 + 1)  # better than the real best bid 99
    run(
        [book((99, 5, 1), asks=((102, 5, 900),)), Add(T0 + 2, 5, S, 100, 6), Add(T0 + 3, 6, B, 98, 1)],
        [*ag.values(), off],
    )
    got = fills(ag)
    assert got["touch"] == 10 and all(got[m] == 6 for m in MODELS if m != "touch"), got
    assert filled(off) == 0
    joined = all_agents()
    for a in joined.values():
        place(a, B, 99, 10, active_ts=T0 + 1)  # joins the real best bid: someone is ahead
    run(
        [book((99, 5, 1), asks=((102, 5, 900),)), Add(T0 + 2, 5, S, 100, 6), Add(T0 + 3, 6, B, 98, 1)],
        list(joined.values()),
    )
    assert all(v == 0 for v in fills(joined).values())


def test_aggressive_crossing_is_capped_by_the_aggressor_size_l3_only() -> None:
    ag = all_agents()
    for a in ag.values():
        place(a, B, 100, 10, active_ts=T0 + 1)  # better than the real best bid 99
    run(
        [
            book((99, 3, 1), asks=((102, 5, 900),)),
            sell_print(T0 + 2, 99, 3, passive=1, aggr=7),  # print first (as the live feed does)
            Add(T0 + 2, 7, S, 98, 5),  # aggressive sell, size 5, limit 98
            Change(T0 + 2, 7, S, 99, 2),
            Delete(T0 + 2, 1, B, 99, 0),
            Delete(T0 + 2, 7, S, 98, 2),  # IOC remainder 2
            Add(T0 + 3, 6, B, 97, 1),
        ],
        list(ag.values()),
    )
    got = fills(ag)
    assert got["l3"] == 5  # all of the aggressor, never more
    assert got["l2_back"] == 3 and got["through"] == 3  # L2 sees only the print
    assert got["touch"] == 10


def test_aggressor_remainder_l3_only() -> None:
    ag = all_agents()
    for a in ag.values():
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((100, 2, 1), asks=((102, 5, 900),)),
            sell_print(T0 + 2, 100, 2, passive=1, aggr=7),
            Add(T0 + 2, 7, S, 100, 6),  # IOC sell at our price: eats order 1 (ahead), then...
            Change(T0 + 2, 7, S, 100, 4),
            Delete(T0 + 2, 1, B, 100, 0),
            Delete(T0 + 2, 7, S, 100, 4),  # ...4 left, deleted: it would have hit us
            Add(T0 + 3, 6, B, 99, 1),
        ],
        list(ag.values()),
    )
    got = fills(ag)
    assert got["l3"] == 4
    assert got["l2_back"] == 0 and got["l2_prop"] == 0 and got["through"] == 0


def test_post_only_reject_and_latency() -> None:
    a = hold_agent("l3", latency_us=50)
    rej = place(a, B, 101, 1, active_ts=T0 + 10)  # would cross the ask: rejected
    o = place(a, B, 100, 4, active_ts=T0 + 100, cancel_ts=T0 + 300)
    eng = run(
        [
            book((100, 1, 1)),
            Add(T0 + 10, 2, B, 99, 1),
            sell_print(T0 + 50, 99, 4, passive=2),  # before activation: no fill
            Add(T0 + 100, 3, B, 98, 1),
            sell_print(T0 + 200, 99, 1, passive=2),  # active, cancel pending: fills 1
            sell_print(T0 + 400, 99, 1, passive=2),  # after the cancel took effect: nothing
            Add(T0 + 500, 4, B, 98, 1),
        ],
        [a],
    )
    assert rej.rejected and a.stats["post_only_rejects"] == 1
    assert filled(a) == 1 and o.rem == 3 and a.stats["fills_while_cancelling"] == 1
    assert eng.stats["trades"] == 3


# ---- tests added for rules that survived a hand-mutant sweep ----------------------------------
def test_l3_change_and_print_of_one_execution_leave_the_rest_ahead() -> None:
    """5 ahead, 3 traded (seen as a print and as a change to 2): exactly 2 stay ahead."""
    for change_first in (True, False):
        a = hold_agent("l3")
        o = place(a, B, 100, 2, active_ts=T0 + 1)
        pr = sell_print(T0 + 2, 100, 3, passive=1)
        ch = Change(T0 + 2, 1, B, 100, 2)
        run([book((100, 5, 1)), Add(T0 + 1, 3, B, 100, 4), *([ch, pr] if change_first else [pr, ch])], [a])
        assert a.model.ahead_qty(o) == 2, change_first


def test_aggressor_remainder_does_not_fill_while_orders_are_ahead() -> None:
    a = hold_agent("l3")
    place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((100, 5, 1), asks=((102, 5, 900),)),
            sell_print(T0 + 2, 100, 2, passive=1, aggr=7),
            Add(T0 + 2, 7, S, 100, 6),
            Change(T0 + 2, 1, B, 100, 3),  # 3 still ahead of us
            Delete(T0 + 2, 7, S, 100, 4),  # remainder deleted while the queue ahead is not empty
            Add(T0 + 3, 6, B, 99, 1),
        ],
        [a],
    )
    assert filled(a) == 0
    assert a.model.stats["remainder_with_ahead"] == 1


def test_submit_and_cancel_take_effect_after_the_latency() -> None:
    from market_maker.strategy import Quote

    a = hold_agent("l3", latency_us=70)
    a.submit(T0, B, Quote(100, 3))
    o = a.orders[-1]
    assert (o.submit_ts, o.active_ts) == (T0, T0 + 70)
    a.cancel(T0 + 5, B)
    assert o.cancel_ts == T0 + 75


def test_fills_are_marked_at_the_mid_in_force_when_the_timestamp_began() -> None:
    """Events earlier in the same microsecond (here: the best ask leaves) don't move the mark."""
    a = hold_agent("l3")
    place(a, B, 100, 1, active_ts=T0 + 1)
    run(
        [
            book((99, 1, 1), asks=((101, 1, 900), (103, 1, 901))),
            Add(T0 + 1, 3, B, 98, 1),
            Delete(T0 + 2, 900, S, 101, 0),  # same ts as the fill: mid 201 -> 202 (x2 units)
            sell_print(T0 + 2, 100, 1, passive=999_999, aggr=8),
            Add(T0 + 3, 4, B, 98, 1),
        ],
        [a],
    )
    assert filled(a) == 1
    # the real book's mid when T0+2 began: 99 + 101 = 200 (x2 units); after the delete it is 202
    assert a.ledger.spread2 == 1 * (200 - 2 * 100)


# ---- order types: what an incoming order can do to our quote ----------------------------------
L2_MODELS = [m for m in MODELS if m != "l3"]


def with_variants() -> tuple[dict[str, Agent], Agent, Agent, Agent]:
    """Every model, plus: L3 without passive crossings, L3 with queue position only, and L2
    back-of-queue filled by prints alone."""
    return (
        all_agents(),
        hold_agent("l3", cross_passive=False),
        hold_agent("l3", order_info=False),
        hold_agent("l2_back", cross_passive=False),
    )


def test_maker_or_cancel_order_resting_across_our_quote_fills_only_those_who_cannot_see_its_type() -> None:
    """A maker-or-cancel sell at our bid, which betters the real best bid: the venue would have
    cancelled it against our quote. In the real book it rests, and a level feed shows only a
    new ask at our price."""
    ag, off, qo, po = with_variants()
    everyone = [*ag.values(), off, qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((99, 5, 1), asks=((102, 5, 900),)),
            Add(T0 + 2, 5, S, 100, 6, SUB_MOC),
            Add(T0 + 3, 6, B, 98, 1),
        ],
        everyone,
    )
    got = fills(ag)
    assert got["l3"] == 0 and ag["l3"].stats["crossings_refused"] == 1
    assert got["touch"] == 10 and all(got[m] == 6 for m in L2_MODELS if m != "touch"), got
    assert filled(qo) == 6  # exact queue position does not help: the type is what matters
    assert filled(off) == 0
    assert filled(po) == 0  # an L2 model that trusts only prints is right here


def test_refused_maker_or_cancel_order_fills_nobody() -> None:
    """A maker-or-cancel sell that would cross a real bid is refused: created and deleted whole
    in one timestamp, no print. It took nothing, whether we are first at a better price (the
    crossing rule) or alone at its limit behind the bid it crossed (the remainder rule)."""
    for our_px, real_bid in ((100, 99), (99, 100)):
        ag, off, qo, po = with_variants()
        everyone = [*ag.values(), off, qo, po]
        for a in everyone:
            place(a, B, our_px, 10, active_ts=T0 + 1)
        eng = run(
            [
                book((real_bid, 5, 1), asks=((102, 5, 900),)),
                Add(T0 + 2, 5, S, 99, 6, SUB_MOC),
                Delete(T0 + 2, 5, S, 99, 6),
                Add(T0 + 3, 6, B, 98, 1),
            ],
            everyone,
        )
        assert all(filled(a) == 0 for a in everyone), (our_px, {a.name: filled(a) for a in everyone})
        assert eng.stats["aggressors_refused"] == 1


def test_aggressor_remainder_needs_an_execution() -> None:
    """We are alone at 99 behind a real bid at 100. A sell limited at 99 leaves a remainder.
    It reaches us only if it did trade its way down: a print, or a size below its created
    size. One that the rebuilt book says crosses, but that is deleted whole with no print
    (the book was stale, or the venue refused it), took nothing."""

    def l3_fill(events: list[Event]) -> int:
        a = hold_agent("l3")
        place(a, B, 99, 10, active_ts=T0 + 1)
        run([book((100, 5, 1), asks=((102, 5, 900),)), *events, Add(T0 + 3, 6, B, 98, 1)], [a])
        return filled(a)

    whole = [Add(T0 + 2, 5, S, 99, 6, SUB_IOC), Delete(T0 + 2, 5, S, 99, 6)]
    assert l3_fill(whole) == 0
    # the print is the evidence: the create already shows the size left, which then rests
    printed = [
        sell_print(T0 + 2, 100, 5, passive=1, aggr=5),
        Add(T0 + 2, 5, S, 99, 6),  # crosses the bid at 100, which its print has just emptied
        Delete(T0 + 2, 1, B, 100, 0),
    ]
    assert l3_fill(printed) == 6
    # no print seen: the shrinking size is the evidence
    shrunk = [
        Add(T0 + 2, 5, S, 99, 6, SUB_IOC),
        Change(T0 + 2, 5, S, 100, 1, SUB_IOC),
        Delete(T0 + 2, 1, B, 100, 0),
        Delete(T0 + 2, 5, S, 99, 1),
    ]
    assert l3_fill(shrunk) == 1


def test_immediate_or_cancel_probe_inside_the_spread_fills_only_with_order_information() -> None:
    """An immediate-or-cancel sell at our bid finds no real bid and is gone in the same
    microsecond. It would have traded with us. A level feed never shows it."""
    ag, off, qo, po = with_variants()
    everyone = [*ag.values(), off, qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((99, 5, 1), asks=((102, 5, 900),)),
            Add(T0 + 2, 5, S, 100, 6, SUB_IOC),
            Delete(T0 + 2, 5, S, 100, 6),
            Add(T0 + 3, 6, B, 98, 1),
        ],
        everyone,
    )
    got = fills(ag)
    assert got["l3"] == 6
    assert all(got[m] == 0 for m in L2_MODELS), got
    assert filled(qo) == 0 and filled(off) == 0 and filled(po) == 0


def test_fill_or_kill_order_fills_us_only_through_its_prints() -> None:
    ag, _, qo, po = with_variants()
    everyone = [*ag.values(), qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)  # better than the real best bid 99
    killed = [Add(T0 + 2, 5, S, 99, 60, SUB_FOK), Delete(T0 + 2, 5, S, 99, 60)]
    run([book((99, 5, 1), asks=((102, 5, 900),)), *killed, Add(T0 + 3, 6, B, 98, 1)], everyone)
    assert all(filled(a) == 0 for a in everyone)

    ag, _, qo, po = with_variants()
    everyone = [*ag.values(), qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    done = [
        sell_print(T0 + 2, 99, 5, passive=1, aggr=5),
        Add(T0 + 2, 5, S, 99, 5, SUB_FOK),
        Delete(T0 + 2, 1, B, 99, 0),
        Delete(T0 + 2, 5, S, 99, 0),
    ]
    run([book((99, 5, 1), asks=((102, 5, 900),)), *done, Add(T0 + 3, 6, B, 98, 1)], everyone)
    got = fills(ag)
    assert got["touch"] == 10 and all(got[m] == 5 for m in MODELS if m != "touch"), got
    assert filled(qo) == 5 and filled(po) == 5


def test_feed_gap_withdraws_every_paper_order() -> None:
    """After a gap the queue position is unknown: the order must not survive the resync."""

    def go(gap: bool) -> tuple[Agent, PairEngine]:
        a = hold_agent("l3")
        place(a, B, 100, 10, active_ts=T0 + 1)
        snap = book((100, 5, 1), (99, 5, 2))
        events: list[Event] = [snap, Add(T0 + 2, 3, B, 98, 1)]
        if gap:
            events += [Gap(T0 + 3, "test"), Snapshot(T0 + 4, snap.bids, snap.asks)]
        events += [sell_print(T0 + 5, 99, 4, passive=2), Add(T0 + 6, 4, B, 97, 1)]
        return a, run(events, [a])

    a, eng = go(gap=False)
    assert filled(a) == 4 and eng.stats["gaps"] == 0  # the print trades through our bid
    a, eng = go(gap=True)
    assert filled(a) == 0 and eng.stats["gaps"] == 1
    assert a.orders == [] and a.live == {B: None, S: None}


# ---- orders re-priced (never seen live: 0 in 244,010 creates; the rules are pinned anyway) ----
def test_order_repriced_inside_its_own_timestamp_is_one_crossing() -> None:
    """A 6-lot sell arrives at our bid and is re-priced, in the same microsecond, to another
    price that still reaches us, then rests. It is one 6-lot order: nobody fills more than 6."""
    ag, off, qo, po = with_variants()
    everyone = [*ag.values(), off, qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((97, 5, 1), asks=((102, 5, 900),)),
            Add(T0 + 2, 5, S, 100, 6),
            Change(T0 + 2, 5, S, 99, 6),
            Add(T0 + 3, 6, B, 96, 1),
        ],
        everyone,
    )
    got = fills(ag)
    assert got["l3"] == 6 and filled(qo) == 6, (got, filled(qo))
    assert got["touch"] == 10 and all(got[m] == 6 for m in L2_MODELS if m != "touch"), got
    assert filled(po) == 0


def test_order_repriced_away_inside_its_own_timestamp_fills_nobody_without_order_information() -> None:
    """The same sell, re-priced to above our bid before its microsecond ends: a level feed
    never shows it at our price."""
    ag, _, qo, po = with_variants()
    blind = [*(ag[m] for m in L2_MODELS), qo, po]
    for a in blind:
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((97, 5, 1), asks=((102, 5, 900),)),
            Add(T0 + 2, 5, S, 100, 6),
            Change(T0 + 2, 5, S, 101, 6),
            Add(T0 + 3, 6, B, 96, 1),
        ],
        blind,
    )
    assert [filled(a) for a in blind] == [0] * len(blind)


def test_resting_order_repriced_into_our_quote_is_an_incoming_order() -> None:
    """A sell that has rested at 105 is moved down to our bid. A plain limit order takes our
    quote; a maker-or-cancel one cannot (the type travels on the change message), though an
    agent without order information sees it rest at our price and counts a fill."""
    for sub, want_l3 in ((0, 6), (SUB_MOC, 0)):
        ag, off, qo, po = with_variants()
        everyone = [*ag.values(), off, qo, po]
        for a in everyone:
            place(a, B, 100, 10, active_ts=T0 + 1)
        run(
            [
                book((97, 5, 1), asks=((102, 5, 900), (105, 6, 5))),
                Add(T0 + 2, 7, B, 96, 1),
                Change(T0 + 5, 5, S, 100, 6, sub),
                Add(T0 + 6, 8, B, 95, 1),
            ],
            everyone,
        )
        got = fills(ag)
        assert got["l3"] == want_l3, (sub, got)
        assert ag["l3"].stats["crossings_refused"] == (1 if sub == SUB_MOC else 0)
        assert filled(qo) == 6 and all(got[m] == 6 for m in L2_MODELS if m != "touch"), (sub, got)
        assert filled(off) == 0 and filled(po) == 0


def test_two_crossing_orders_in_one_timestamp_both_count_without_order_information() -> None:
    """Two sells, 6 and 3 lots, come to rest at our 10-lot bid in the same microsecond. A level
    feed shows 9 lots resting across our quote: both orders count, each once."""
    ag, off, qo, po = with_variants()
    everyone = [*ag.values(), off, qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    run(
        [
            book((97, 5, 1), asks=((102, 5, 900),)),
            Add(T0 + 2, 5, S, 100, 6),
            Add(T0 + 2, 6, S, 100, 3),
            Add(T0 + 3, 7, B, 96, 1),
        ],
        everyone,
    )
    got = fills(ag)
    assert filled(qo) == 9 and all(got[m] == 9 for m in L2_MODELS if m != "touch"), (got, filled(qo))
    assert got["touch"] == 10 and got["l3"] == 9
    assert filled(off) == 0 and filled(po) == 0


# ---- market orders ---------------------------------------------------------------------------
HUGE = 99_999_999_900  # the venue's price on a market buy: 999999999.00
SUB_MARKET = 1


def market_buy(ts: int, order: str) -> list[Event]:
    """A market buy by value, as the venue sends it (seen live 2026-12-24): created with size
    0 at a price above every ask, a report per execution (the execution price and what is
    left), deleted with its average price and a rounding remainder, all in one timestamp.
    It takes 2 from order 900 at 101 and 1 from order 901 at 102."""
    orders: list[Event] = [
        Add(ts, 7, B, HUGE, 0, SUB_MARKET),
        Change(ts, 7, B, 101, 2, SUB_MARKET),
        Delete(ts, 900, S, 101, 0),
        Change(ts, 7, B, 102, 1, SUB_MARKET),
        Change(ts, 901, S, 102, 4),
        Delete(ts, 7, B, 101, 1, False),
    ]
    prints: list[Event] = [Trade(ts, ts, 101, 2, B, 7, 900), Trade(ts, ts + 1, 102, 1, B, 7, 901)]
    later: list[Event] = [Add(ts + 1, 8, B, 98, 1)]
    return {
        "orders_first": [*orders, *prints, *later],
        "prints_first": [*prints, *orders, *later],
        "prints_late": [*orders, *later, *prints],
    }[order]


def test_market_buy_fills_us_through_its_prints_in_any_message_order() -> None:
    # Our ask of 10 at 101 is behind order 900 (2). The buyer takes 900, then would take us
    # at 101 before paying 102: the 1 it bought at 102 is ours. The rounding remainder is not.
    for order in ("orders_first", "prints_first", "prints_late"):
        ag, _, qo, po = with_variants()
        everyone = [*ag.values(), qo, po]
        for a in everyone:
            place(a, S, 101, 10, active_ts=T0 + 1)
        start = book((99, 5, 1), asks=((101, 2, 900), (102, 5, 901)))
        eng = run([start, *market_buy(T0 + 2, order)], everyone)
        got = fills(ag)
        assert got["l3"] == 1 and got["touch"] == 10 and filled(qo) == 1, (order, got)
        if order != "prints_late":  # see the next test
            assert got["l2_back"] == 1 and got["l2_prop"] == 1 and filled(po) == 1, (order, got)
        # the market order never rests, and its own lines are not anomalies
        assert (eng.book.best_bid(), eng.book.level_qty(B, 99)) == (99, 5), order
        assert (eng.book.best_ask(), eng.book.level_qty(S, 102)) == (102, 4), order
        assert 7 not in eng.book.orders and not eng.book.aggressors
        assert not eng.book.anomalies, (order, dict(eng.book.anomalies))


def test_level_models_need_exchange_time_order_and_the_reorder_buffer_gives_it() -> None:
    """Prints that arrive after order messages with a later exchange timestamp (a quarter of
    real prints): a level model has already seen the level shrink, so it reads the print as
    new volume at our price and counts the execution twice. With ids the print is matched to
    the order it hit. The session's reorder buffer puts the print back in its place."""
    start = book((99, 5, 1), asks=((101, 2, 900), (102, 5, 901)))
    got = {}
    for hold_us in (0, 500_000):
        ag = all_agents()
        for a in ag.values():
            place(a, S, 101, 10, active_ts=T0 + 1)
        ro = Reorder(hold_us)
        events: list[Event] = [start]
        arrival = 1_000_000
        for e in market_buy(T0 + 2, "prints_late"):
            arrival += 10_000  # 10 ms apart
            assert not isinstance(e, (Snapshot, Gap))
            ro.push(e, arrival)
            events += [x for x, _ in ro.release(arrival)]
        events += [x for x, _ in ro.release(None)]
        run(events, list(ag.values()))
        got[hold_us] = fills(ag)
        assert ro.stats["late"] == (2 if hold_us == 0 else 0)
    assert got[0]["l3"] == 1 and got[500_000]["l3"] == 1
    assert (got[0]["l2_back"], got[0]["l2_prop"]) == (3, 3)  # 2 at our price counted again
    assert (got[500_000]["l2_back"], got[500_000]["l2_prop"]) == (1, 1)


def test_market_sell_takes_a_better_paper_bid_first() -> None:
    # A market sell is created with its size at price 0. Our bid at 100 is better than the
    # real best bid 99, so its 3 lots would have traded with us; its prints add nothing.
    ag, _, qo, po = with_variants()
    everyone = [*ag.values(), qo, po]
    for a in everyone:
        place(a, B, 100, 10, active_ts=T0 + 1)
    sell: list[Event] = [
        Add(T0 + 2, 7, S, 0, 3, SUB_MARKET),
        Change(T0 + 2, 1, B, 99, 2),
        Delete(T0 + 2, 7, S, 99, 0),
        sell_print(T0 + 2, 99, 3, passive=1, aggr=7),
        Add(T0 + 3, 8, B, 98, 1),
    ]
    eng = run([book((99, 5, 1), asks=((102, 5, 900),)), *sell], everyone)
    got = fills(ag)
    assert got["l3"] == 3 and got["touch"] == 10, got
    assert filled(qo) == 3  # no order information: the print at 99 is through our bid
    assert filled(po) == 3  # sees the sell arrive; its print is then capped by its size
    assert (eng.book.best_bid(), eng.book.level_qty(B, 99)) == (99, 2) and not eng.book.anomalies
