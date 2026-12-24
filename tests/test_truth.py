"""The L3 fill model against ground truth from a real price-time matching engine.

Each case runs one seeded exogenous order flow twice in the synthetic exchange: once as is
(its Bitstamp-format feed is what the models read) and once with a hidden ghost order resting
in the book (its true fills). The L3 model must reproduce the ghost's fills exactly on every
case; the L2 approximations are expected to miss on some.
"""

from __future__ import annotations

import random

import pytest

from market_maker.events import Side
from market_maker.queue import MODELS
from tests.helpers import filled, hold_agent, place, run_records
from tests.synth import make_flow, run_flow, to_records

SNAP_AFTER = 30
N_CASES = 200


def make_case(seed: int, large: bool = False) -> tuple[int, int, dict[str, int]]:
    rng = random.Random(1000 + seed)
    flow = make_flow(seed)
    k = rng.randint(SNAP_AFTER + 5, len(flow.cmds) - 50)
    probe = run_flow(flow, snap_after=SNAP_AFTER)
    # where the book stands right after command k (run the prefix)
    from tests.synth import Flow

    pre = run_flow(Flow(flow.cmds[: k + 1], flow.start_ts), snap_after=SNAP_AFTER)
    side = rng.randint(0, 1)
    best_same, best_other = pre.best(side), pre.best(1 - side)
    if best_same is None or best_other is None:
        return -1, 0, {}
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
    truth = run_flow(flow, ghost=(k, side, px, qty), snap_after=SNAP_AFTER).ghost_fills

    agents = {m: hold_agent(m) for m in MODELS}
    ts_k = flow.cmds[k][0]
    for a in agents.values():
        place(a, Side(side), px, qty, active_ts=ts_k + 1)
    run_records(to_records(probe), list(agents.values()))
    return truth, qty, {m: filled(a) for m, a in agents.items()}


@pytest.fixture(scope="module")
def cases() -> list[tuple[int, int, dict[str, int]]]:
    """Ghost about the size of one resting order (1-30 lots vs 1-60 in the flow)."""
    return [c for c in (make_case(s) for s in range(N_CASES)) if c[0] >= 0]


@pytest.fixture(scope="module")
def large_cases() -> list[tuple[int, int, dict[str, int]]]:
    """Ghost of 50-400 lots: big enough to change other orders' fills (no-impact breaks)."""
    return [c for c in (make_case(s, large=True) for s in range(N_CASES)) if c[0] >= 0]


def test_l3_equals_truth_on_every_case(cases: list[tuple[int, int, dict[str, int]]]) -> None:
    bad = [(i, t, got["l3"]) for i, (t, _, got) in enumerate(cases) if got["l3"] != t]
    assert not bad, f"L3 fills differ from matching-engine truth: {bad[:10]}"


def test_cases_are_not_vacuous(
    cases: list[tuple[int, int, dict[str, int]]], large_cases: list[tuple[int, int, dict[str, int]]]
) -> None:
    assert len(cases) >= 150 and len(large_cases) >= 150
    assert sum(t > 0 for t, _, _ in cases) >= 60
    assert sum(t == q for t, q, _ in cases) >= 30
    assert sum(0 < t < q for t, q, _ in large_cases) >= 10


def test_l3_beats_every_l2_model_when_no_impact_breaks(
    large_cases: list[tuple[int, int, dict[str, int]]],
) -> None:
    """With a large ghost the worlds diverge, so L3 (a no-impact model) can miss. It must
    still miss rarely and by less than every L2 approximation."""
    err = {m: sum(abs(got[m] - t) for t, _, got in large_cases) for m in MODELS}
    misses = sum(got["l3"] != t for t, _, got in large_cases)
    assert misses <= len(large_cases) // 20, misses
    for m in MODELS:
        if m != "l3":
            assert err["l3"] < err[m], err


def test_l2_approximations_miss(cases: list[tuple[int, int, dict[str, int]]]) -> None:
    misses = {
        m: sum(got[m] != t for t, _, got in cases)
        for m in ("l2_back", "l2_prop", "touch", "pro_rata", "through")
    }
    # the test must be able to tell models apart
    assert sum(v > 0 for v in misses.values()) >= 4, misses
    assert misses["touch"] > 0 and misses["through"] > 0 and misses["l2_back"] > 0, misses
    # trade-through is pessimistic on every case
    assert all(got["through"] <= t for t, _, got in cases)
    # touch over-fills somewhere
    assert any(got["touch"] > t for t, _, got in cases)


# Pinned so the README's numbers cannot drift from the code (README "What is verified so far").
README_SMALL_MISSES = {"l3": 0, "l2_back": 3, "l2_prop": 3, "touch": 14, "pro_rata": 27, "through": 17}
README_LARGE_MISSES_L3 = 3
README_LARGE_ERR_LOTS = {
    "l3": 35,
    "l2_back": 430,
    "l2_prop": 399,
    "touch": 6665,
    "pro_rata": 1350,
    "through": 3132,
}


def test_truth_counts_match_readme(
    cases: list[tuple[int, int, dict[str, int]]], large_cases: list[tuple[int, int, dict[str, int]]]
) -> None:
    assert len(cases) == 200 and len(large_cases) == 200
    assert {m: sum(got[m] != t for t, _, got in cases) for m in MODELS} == README_SMALL_MISSES
    assert sum(got["l3"] != t for t, _, got in large_cases) == README_LARGE_MISSES_L3
    err = {m: sum(abs(got[m] - t) for t, _, got in large_cases) // 100_000 for m in MODELS}
    assert err == README_LARGE_ERR_LOTS
