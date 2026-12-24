"""The L3 fill model against ground truth from a real price-time matching engine.

Each case runs one seeded exogenous order flow twice in the synthetic exchange: once as is
(its Bitstamp-format feed is what the models read) and once with a hidden ghost order resting
in the book (its true fills). The flow has the venue's order types: maker-or-cancel orders
that are refused when they would trade, immediate-or-cancel orders that find nothing, and
fill-or-kill orders.

What is compared is the fill sequence: the size filled at every exchange timestamp, not only
the total. The L3 model must reproduce it exactly on every case where the ghost changes no
accept-or-refuse decision of the venue. Where it does change one (the ghost would have turned
a maker-or-cancel order away, or completed a fill-or-kill order), no feed recorded without
the ghost can be exact; those cases are counted and L3 must still beat every approximation.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

import pytest

from market_maker.events import Side
from market_maker.queue import MODELS
from tests.helpers import fill_log, filled, hold_agent, place, run_records
from tests.synth import Flow, make_flow, run_flow, to_records

SNAP_AFTER = 30
QUEUE_ONLY = "l3:queue-only"  # exact queue position, an L2 feed's view of incoming orders
N_CASES = 200


@dataclass(frozen=True)
class Case:
    truth: int  # the ghost's true filled size
    qty: int  # the ghost's size
    got: dict[str, int]  # model -> filled size
    seq_ok: dict[str, bool]  # model -> same size filled at every exchange timestamp as truth
    changed: bool  # the ghost changed which orders the venue accepted

    def right(self, m: str) -> bool:
        return self.seq_ok[m]


def make_case(seed: int, large: bool = False) -> Case | None:
    rng = random.Random(1000 + seed)
    flow = make_flow(seed)
    k = rng.randint(SNAP_AFTER + 5, len(flow.cmds) - 50)
    probe = run_flow(flow, snap_after=SNAP_AFTER)
    # where the book stands right after command k (run the prefix)
    pre = run_flow(Flow(flow.cmds[: k + 1], flow.start_ts), snap_after=SNAP_AFTER)
    side = rng.randint(0, 1)
    best_same, best_other = pre.best(side), pre.best(1 - side)
    if best_same is None or best_other is None:
        return None
    choice = rng.choice(("join", "behind", "behind2", "inside"))
    sgn = 1 if side == 0 else -1
    px = {
        "join": best_same,
        "behind": best_same - sgn,
        "behind2": best_same - 2 * sgn,
        "inside": best_same + sgn,
    }[choice]
    if (side == 0 and px >= best_other) or (side == 1 and px <= best_other):
        px = best_same  # keep it post-only
    qty = (rng.randint(50, 400) if large else rng.randint(1, 30)) * 100_000
    world = run_flow(flow, ghost=(k, side, px, qty), snap_after=SNAP_AFTER)
    # Did the ghost change which orders the venue accepted (a maker-or-cancel order turned
    # away, a fill-or-kill order completed)? No feed without the ghost can show that.
    changed = world.refused != probe.refused

    agents = {m: hold_agent(m) for m in MODELS}
    agents[QUEUE_ONLY] = hold_agent("l3", order_info=False)
    ts_k = flow.cmds[k][0]
    for a in agents.values():
        place(a, Side(side), px, qty, active_ts=ts_k + 1)
    run_records(to_records(probe), list(agents.values()))
    return Case(
        world.ghost_fills,
        qty,
        {m: filled(a) for m, a in agents.items()},
        {m: fill_log(a) == world.ghost_log for m, a in agents.items()},
        changed,
    )


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    """Ghost about the size of one resting order (1-30 lots vs 1-60 in the flow)."""
    return [c for c in (make_case(s) for s in range(N_CASES)) if c is not None]


@pytest.fixture(scope="module")
def large_cases() -> list[Case]:
    """Ghost of 50-400 lots: big enough to change other orders' fills (no-impact breaks)."""
    return [c for c in (make_case(s, large=True) for s in range(N_CASES)) if c is not None]


def wrong(cs: list[Case], m: str) -> int:
    return sum(not c.seq_ok[m] for c in cs)


def test_l3_fill_sequence_equals_truth_when_the_ghost_changes_no_venue_decision(
    cases: list[Case], large_cases: list[Case]
) -> None:
    for cs in (cases, large_cases):
        same = [c for c in cs if not c.changed]
        bad = [(i, c.truth, c.got["l3"]) for i, c in enumerate(same) if not c.seq_ok["l3"]]
        assert not bad, f"L3 fills differ from matching-engine truth: {bad[:10]}"
        assert all(c.got["l3"] == c.truth for c in same)


def test_cases_are_not_vacuous(cases: list[Case], large_cases: list[Case]) -> None:
    assert len(cases) >= 150 and len(large_cases) >= 150
    same = [c for c in cases if not c.changed]
    assert len(same) >= 150 and sum(c.truth > 0 for c in same) >= 60
    assert sum(c.truth == c.qty for c in cases) >= 30
    assert sum(0 < c.truth < c.qty for c in large_cases) >= 10
    assert sum(c.changed for c in cases) >= 10  # the hard class exists and is reported
    # the flow really has every kind of order and both outcomes of each
    kinds: Counter[tuple[int, str]] = Counter()
    for seed in range(5):
        ex = run_flow(make_flow(seed), snap_after=SNAP_AFTER)
        created: dict[int, tuple[int, str, str]] = {}
        for m in ex.msgs:
            d = m["data"]
            if m["event"] == "order_created":
                created[d["id"]] = (d["order_subtype"], d["microtimestamp"], d["amount_str"])
                if d["id"] in ex.orders:
                    kinds[(d["order_subtype"], "rests")] += 1
            elif m["event"] == "order_deleted" and d["id"] in created:
                sub, ts, amount = created[d["id"]]
                if d["microtimestamp"] == ts and d["amount_str"] == amount:
                    kinds[(sub, "gone untraded")] += 1
    assert kinds[(5, "gone untraded")] >= 5 and kinds[(5, "rests")] >= 5, kinds  # maker-or-cancel
    assert kinds[(4, "gone untraded")] >= 5, kinds  # immediate-or-cancel that found nothing
    assert kinds[(6, "gone untraded")] >= 1, kinds  # fill-or-kill, killed
    assert kinds[(0, "rests")] >= 5, kinds


def test_l3_beats_every_approximation(cases: list[Case], large_cases: list[Case]) -> None:
    """Where the ghost changes a venue decision, or is large enough to change other orders'
    fills, L3 (a no-impact model) can miss. It must still be wrong less often and by less
    than every L2 approximation, and than exact queue position without order information."""
    others = [m for m in (*MODELS, QUEUE_ONLY) if m != "l3"]
    for cs in (cases, large_cases, [c for c in cases if c.changed], [c for c in large_cases if c.changed]):
        for m in others:
            assert wrong(cs, "l3") < wrong(cs, m), (m, wrong(cs, "l3"), wrong(cs, m))
    err = {m: sum(abs(c.got[m] - c.truth) for c in large_cases) for m in (*MODELS, QUEUE_ONLY)}
    for m in others:
        assert err["l3"] < err[m], err


def test_l2_approximations_miss(cases: list[Case]) -> None:
    misses = {
        m: sum(c.got[m] != c.truth for c in cases)
        for m in ("l2_back", "l2_prop", "touch", "pro_rata", "through")
    }
    # the test must be able to tell models apart
    assert sum(v > 0 for v in misses.values()) >= 4, misses
    assert misses["touch"] > 0 and misses["through"] > 0 and misses["l2_back"] > 0, misses
    # touch over-fills somewhere
    assert any(c.got["touch"] > c.truth for c in cases)
    # exact queue position is not enough: without order types and remainders the fills
    # come at the wrong time
    assert wrong(cases, QUEUE_ONLY) > 10


# Pinned so the README's numbers cannot drift from the code (README "What is verified so far").
README_SMALL = {"cases": 200, "unchanged": 177, "l3_wrong_unchanged": 0, "l3_wrong_changed": 6}
README_LARGE = {"cases": 200, "unchanged": 94, "l3_wrong_unchanged": 0, "l3_wrong_changed": 48}
README_SMALL_WRONG_SEQUENCE = {
    "l3": 6,
    "l2_back": 46,
    "l2_prop": 52,
    "touch": 113,
    "pro_rata": 126,
    "through": 95,
    QUEUE_ONLY: 32,
}
README_SMALL_WRONG_TOTAL = {
    "l3": 0,
    "l2_back": 2,
    "l2_prop": 2,
    "touch": 10,
    "pro_rata": 20,
    "through": 15,
    QUEUE_ONLY: 1,
}
README_LARGE_WRONG_TOTAL_L3 = 10
README_LARGE_ERR_LOTS = {
    "l3": 332,
    "l2_back": 718,
    "l2_prop": 708,
    "touch": 5927,
    "pro_rata": 1693,
    "through": 4207,
    QUEUE_ONLY: 672,
}


def summary(cs: list[Case]) -> dict[str, int]:
    same = [c for c in cs if not c.changed]
    return {
        "cases": len(cs),
        "unchanged": len(same),
        "l3_wrong_unchanged": wrong(same, "l3"),
        "l3_wrong_changed": wrong([c for c in cs if c.changed], "l3"),
    }


def test_truth_counts_match_readme(cases: list[Case], large_cases: list[Case]) -> None:
    names = (*MODELS, QUEUE_ONLY)
    assert summary(cases) == README_SMALL
    assert summary(large_cases) == README_LARGE
    assert {m: wrong(cases, m) for m in names} == README_SMALL_WRONG_SEQUENCE
    assert {m: sum(c.got[m] != c.truth for c in cases) for m in names} == README_SMALL_WRONG_TOTAL
    assert sum(c.got["l3"] != c.truth for c in large_cases) == README_LARGE_WRONG_TOTAL_L3
    err = {m: sum(abs(c.got[m] - c.truth) for c in large_cases) // 100_000 for m in names}
    assert err == README_LARGE_ERR_LOTS
