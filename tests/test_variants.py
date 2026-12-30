"""Phase 2 variants: the one-change agents, the replay window and the scorer (``variants.py``)."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from market_maker import main, variants
from market_maker.config import VARIANTS, Config, make_agents, make_fair, make_strategy, variants_config
from market_maker.engine import Agent, PairEngine
from market_maker.events import QTY_SCALE, Add, Change, Side, Snapshot
from market_maker.ledger import Ledger
from market_maker.offline import check_offline_bands, grade_offline
from market_maker.queue import MODELS
from market_maker.recorder import RecordWriter
from market_maker.score import _delta_stats
from market_maker.strategy import AvellanedaStoikov, NaiveTouch
from market_maker.variants import (
    BAND_KEYS,
    FAMILY,
    HELD_OUT,
    PAIRS,
    PER_HOUR,
    PRIMARY,
    SEED,
    SENSITIVITY_BLOCKS,
    TAG,
    VOID_MIN_HOURS,
    Block,
    band,
    bands_from_parts,
    base_of,
    block_autocorr,
    family_stats,
    holm,
    load_blocks,
    p_two_sided,
    part,
    protocol_bands,
    score_variants,
    sensitivity,
    session_blocks,
    void_bands,
)
from tests.synth import make_flow, run_flow, to_records
from tests.test_ledger_strategy_session import touch_book

ROOT = Path(__file__).resolve().parents[1]
LINEAR = {p: str(ROOT / f"models/phase2/linear-10s-{p}.json") for p in ("btcusd", "ethusd")}
H = 3_600_000_000  # one hour in microseconds


# ---- the agents ---------------------------------------------------------------------------------
def test_skew_scales_the_inventory_offset_and_leaves_the_spread() -> None:
    base = AvellanedaStoikov(lot=10, max_lots=5, tick=1, gamma=0.1, k=1.0, tau_s=60)
    skew = AvellanedaStoikov(lot=10, max_lots=5, tick=1, gamma=0.1, k=1.0, tau_s=60, skew_mult=3.0)
    for s in (base, skew):
        s.vol.var, s.vol.n = 0.5, 1000
    (r0, h0), (r3, h3) = base.offsets_bps(2), skew.offsets_bps(2)
    assert r0 == pytest.approx(-2 * 0.1 * 0.5 * 60) and r3 == pytest.approx(3 * r0)
    assert h3 == h0
    assert skew.offsets_bps(0)[0] == 0


def sides(s: AvellanedaStoikov, inv: int) -> tuple[bool, bool]:
    q = s.quotes(0, touch_book(1_000_000, 1_000_002), inv)
    return q.bid is not None, q.ask is not None


def test_calm_quotes_only_the_reducing_side_above_its_threshold() -> None:
    s = AvellanedaStoikov(lot=10, max_lots=5, tick=1, max_sigma_bps=1.0)
    s.vol.n = 1000
    s.vol.var = 1.0  # sigma equal to the threshold: not above it
    assert sides(s, 0) == (True, True) and sides(s, 20) == (True, True)
    s.vol.var = 1.0201  # sigma 1.01
    assert sides(s, 0) == (False, False)
    assert sides(s, 20) == (False, True)  # long: only the ask
    assert sides(s, -20) == (True, False)  # short: only the bid
    plain = AvellanedaStoikov(lot=10, max_lots=5, tick=1)
    plain.vol.n, plain.vol.var = 1000, 100.0
    assert sides(plain, 0) == (True, True)  # no threshold, no filter


def test_variant_agents_are_one_change_from_their_base() -> None:
    cfg = variants_config(("btcusd",), 600, LINEAR)
    agents = {a.name: a for a in make_agents(cfg, "btcusd", make_fair(cfg, "btcusd"))}
    assert list(agents) == [
        "naive/l3",
        "as/l3",
        "as:linear/l3",
        "as:wide/l3",
        "as:skew/l3",
        "as:inv2/l3",
        "as:calm/l3",
        "naive:front/l3",
    ]
    assert set(FAMILY.values()) == set(agents) - {"naive/l3", "as/l3"}
    assert {base_of(v) for v in FAMILY} == {"naive/l3", "as/l3"} and base_of("front") == "naive/l3"

    def params(name: str) -> tuple[Any, ...]:
        s = agents[name].strategy
        assert isinstance(s, AvellanedaStoikov)
        return (s.k, s.skew_mult, s.max_lots, s.max_sigma_bps, s.fair is None, agents[name].max_ahead)

    base = (1.5, 1.0, 5, None, True, None)
    assert params("as/l3") == base
    assert params("as:wide/l3") == (0.75, *base[1:])
    assert params("as:skew/l3") == (1.5, 3.0, *base[2:])
    assert params("as:inv2/l3") == (1.5, 1.0, 2, *base[3:])
    assert params("as:calm/l3") == (1.5, 1.0, 5, 0.7, True, None)
    assert params("as:linear/l3") == (1.5, 1.0, 5, None, False, None)
    front, naive = agents["naive:front/l3"], agents["naive/l3"]
    assert isinstance(front.strategy, NaiveTouch) and front.strategy.max_lots == naive.strategy.max_lots == 5
    assert front.max_ahead == round(150 * 0.001 * QTY_SCALE) and naive.max_ahead is None
    assert all(a.model.name == "l3" and a.latency_us == 100_000 for a in agents.values())
    # a session at the defaults runs none of them
    assert not [a.name for a in make_agents(Config(), "btcusd") if a.name in FAMILY.values()]


def test_variant_config_refusals() -> None:
    with pytest.raises(ValueError, match="no linear model"):
        variants_config(("btcusd", "ethusd"), 600, {"btcusd": LINEAR["btcusd"]})
    with pytest.raises(ValueError, match="unknown variant"):
        make_strategy(Config(), "as", "btcusd", variant="front")  # front is the naive strategy's
    with pytest.raises(ValueError, match="unknown variant"):
        make_strategy(Config(), "naive", "btcusd", variant="wide")
    with pytest.raises(ValueError, match="unknown variant"):
        make_agents(Config(variants=("nope",)), "btcusd")
    assert set(VARIANTS) | {"linear"} == set(FAMILY)


def naive_agent(max_ahead: int | None) -> Agent:
    return Agent("naive:front/l3", NaiveTouch(10, 5, 1), MODELS["l3"](), Ledger(2), max_ahead=max_ahead)


def book_engine(agent: Agent, bid_qty: int, ask_qty: int) -> PairEngine:
    eng = PairEngine("btcusd", 2, [agent])
    eng.on_event(Snapshot(1_000_000, ((10000, bid_qty, 1),), ((10010, ask_qty, 2),)))
    return eng


def test_queue_filter_joins_only_a_short_queue_and_keeps_its_place() -> None:
    a = naive_agent(max_ahead=100)
    eng = book_engine(a, bid_qty=100, ask_qty=101)
    eng.on_event(Add(2_000_000, 3, Side.BID, 9000, 5))  # any event: the agent's timer is due
    bid = a.live[Side.BID]
    assert bid is not None and bid.px == 10000  # 100 resting: at most 100, joined
    assert a.live[Side.ASK] is None and a.stats["queue_too_long"] == 1  # 101 resting: not joined
    # more size joins the bid behind the agent: its order stays
    eng.on_event(Add(3_000_000, 4, Side.BID, 10000, 500))
    assert a.live[Side.BID] is bid and a.stats["cancels"] == 0
    # a better bid with a long queue: the strategy moves, the old order goes, nothing joins
    eng.on_event(Add(4_000_000, 5, Side.BID, 10005, 500))
    assert a.live[Side.BID] is None and a.stats["cancels"] == 1 and a.stats["submitted"] == 1
    # without the filter both sides are quoted
    plain = naive_agent(max_ahead=None)
    eng = book_engine(plain, bid_qty=100, ask_qty=101)
    eng.on_event(Add(2_000_000, 3, Side.BID, 9000, 5))
    assert plain.live[Side.BID] is not None and plain.live[Side.ASK] is not None
    assert plain.stats["queue_too_long"] == 0


def test_requote_clock_runs_from_a_placement_and_from_a_blocked_join() -> None:
    # (added after the tag phase2-variants-1; it pins what the tagged engine does)
    a = naive_agent(max_ahead=100)
    eng = book_engine(a, bid_qty=100, ask_qty=101)
    t = 2_000_000
    eng.on_event(Add(t, 3, Side.BID, 9000, 5))  # the timer: the bid joins, the ask queue is too long
    bid = a.live[Side.BID]
    assert bid is not None and a.live[Side.ASK] is None and a.stats["queue_too_long"] == 1
    eng.on_event(Change(t + 40_000, 2, Side.ASK, 10010, 50))  # the ask queue shortens to 50
    assert a.live[Side.ASK] is None  # no requote without a new touch, a fill or the timer
    # 50 ms after: a better bid moves the touch, so the agent looks again. Both sides are still
    # inside the 100 ms since their last action: the bid stays, and the blocked join counts as one
    eng.on_event(Add(t + 50_000, 4, Side.BID, 10001, 5))
    assert a.live[Side.BID] is bid and bid.px == 10000 and a.stats["cancels"] == 0
    assert a.live[Side.ASK] is None and a.stats["submitted"] == 1 and a.stats["queue_too_long"] == 1
    # 150 ms after: past the 100 ms on both sides
    eng.on_event(Add(t + 150_000, 5, Side.BID, 10002, 5))
    moved, ask = a.live[Side.BID], a.live[Side.ASK]
    assert moved is not None and moved.px == 10002 and a.stats["cancels"] == 1
    assert ask is not None and ask.px == 10010 and a.stats["submitted"] == 3


def test_no_order_before_quote_from() -> None:
    def submitted(first_event_ts: int) -> int:
        a = naive_agent(max_ahead=None)
        eng = book_engine(a, 100, 100)
        eng.quote_from = 5_000_000
        eng.on_event(Add(first_event_ts, 3, Side.BID, 9000, 5))
        return a.stats["submitted"]

    assert submitted(4_999_999) == 0
    assert submitted(5_000_000) == 2  # from that time on
    # the gate opens at the agent's next requote (here its one-second timer)
    a = naive_agent(max_ahead=None)
    eng = book_engine(a, 100, 100)
    eng.quote_from = 5_000_000
    eng.on_event(Add(4_999_999, 3, Side.BID, 9000, 5))
    eng.on_event(Add(6_000_000, 4, Side.BID, 9001, 5))
    assert a.stats["submitted"] == 2


# ---- the replay window --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fixture_recording(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[dict[str, Any]]]:
    tmp = tmp_path_factory.mktemp("variants")
    recs = to_records(run_flow(make_flow(11, n=3000), snap_after=30, check_after=(500, 1500, 2500)))
    raw = tmp / "fixture.jsonl.zst"
    w = RecordWriter(raw)
    for r in recs:
        w.write(r)
    w.close()
    return raw, recs


def replay(raw: Path, out: Path, *extra: str) -> list[dict[str, Any]]:
    args = ["replay", str(raw), "--out", str(out), "--pairs", "btcusd", "--round-s", "5", "--variants"]
    assert main([*args, "--linear-model", f"btcusd={LINEAR['btcusd']}", *extra]) == 0
    return [json.loads(x) for x in out.read_text().splitlines()]


def test_replay_variants_runs_the_family_and_nothing_else(
    fixture_recording: tuple[Path, list[dict[str, Any]]], tmp_path: Path
) -> None:
    raw, _ = fixture_recording
    lines = replay(raw, tmp_path / "a.jsonl")
    agents = lines[-2]["pairs"]["btcusd"]["agents"]
    assert set(agents) == {"naive/l3", "as/l3", *FAMILY.values()}
    assert all(a["identity_ok"] for a in agents.values()) and agents["naive/l3"]["fills"] > 0
    head = lines[0]
    assert head["mode"] == "replay" and "from_us" not in head and "until_us" not in head
    assert (
        set(head["linear_models_sha256"]) == {"btcusd"} and len(head["linear_models_sha256"]["btcusd"]) == 64
    )
    assert head["config"]["variants"] == list(VARIANTS)


def test_replay_variants_needs_a_model_for_every_pair(
    fixture_recording: tuple[Path, list[dict[str, Any]]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _ = fixture_recording
    assert (
        main(["replay", str(raw), "--out", str(tmp_path / "x.jsonl"), "--pairs", "btcusd", "--variants"]) == 2
    )
    assert "no linear model" in capsys.readouterr().err and not (tmp_path / "x.jsonl").exists()
    # a model file without --variants would be ignored without a word: refused instead
    args = ["replay", str(raw), "--out", str(tmp_path / "y.jsonl"), "--pairs", "btcusd"]
    assert main([*args, "--linear-model", f"btcusd={LINEAR['btcusd']}"]) == 2
    assert "only with --variants" in capsys.readouterr().err and not (tmp_path / "y.jsonl").exists()


def test_replay_window_gates_orders_and_stops_reading(
    fixture_recording: tuple[Path, list[dict[str, Any]]], tmp_path: Path
) -> None:
    raw, recs = fixture_recording
    rs = [int(r["r"]) for r in recs]
    from_us, until_us = rs[len(rs) // 3], rs[2 * len(rs) // 3]
    whole = replay(raw, tmp_path / "whole.jsonl")
    cut = replay(raw, tmp_path / "cut.jsonl", "--from-us", str(from_us), "--until-us", str(until_us))
    assert cut[0]["from_us"] == from_us and cut[0]["until_us"] == until_us
    final = cut[-2]
    assert final["feed"]["records"] == sum(r < until_us for r in rs) < whole[-2]["feed"]["records"]
    assert final["r"] < until_us
    naive = final["pairs"]["btcusd"]["agents"]["naive/l3"]
    assert 0 < naive["fills"] < whole[-2]["pairs"]["btcusd"]["agents"]["naive/l3"]["fills"]
    early = [x for x in cut if x["kind"] == "round" and x["pairs"]["btcusd"]["ts"] < from_us]
    assert early
    for x in early:
        for a in x["pairs"]["btcusd"]["agents"].values():
            assert a.get("fills", 0) == 0 and a["orders"].get("submitted", 0) == 0


# ---- the scorer: blocks -------------------------------------------------------------------------
def snap(
    notional: float = 0.0, fills: int = 0, pnl: float = 0.0, spread: float = 0.0, a60: float = 0.0
) -> dict[str, Any]:
    return {
        "notional_usd": notional,
        "fills": fills,
        "spread_usd": spread,
        "adverse_usd": {"1": 0.25 * a60, "10": 0.5 * a60, "60": a60},
        "inventory_usd": pnl - spread - a60,
        "pnl_prefee_usd": pnl,
    }


def write_session(
    path: Path,
    start_us: int,
    lines: list[tuple[int, dict[str, dict[str, Any]]]],
    end: str | None = "end",
    final: bool = True,
    commit: str = "c1",
    config: dict[str, Any] | None = None,
    **meta: Any,
) -> Path:
    """``lines``: (arrival time, agent -> cumulative snapshot) per round; the last one is the
    final line. Both pairs get the same agents."""
    out = [
        {"kind": "header", "commit": commit, "mode": "replay", "config": config or {"round_s": 600}, **meta}
    ]
    for i, (r, agents) in enumerate(lines):
        last = final and i == len(lines) - 1
        out.append(
            {
                "kind": "final" if last else "round",
                "round": i + 1,
                "r": r,
                "feed": {"wall_s": (r - start_us) / 1e6, "records": 1000 * (i + 1)},
                "pairs": {p: {"agents": agents} for p in ("btcusd", "ethusd")},
            }
        )
    if end is not None:
        out.append({"kind": "end", "reason": end})
    path.write_text("".join(json.dumps(x) + "\n" for x in out))
    return path


T0 = 1_798_000_000_000_000


def cum(i: int) -> dict[str, dict[str, Any]]:
    """Cumulative snapshots after i rounds: the base trades 100 USD a round, the variant 50."""
    return {
        "as/l3": snap(100.0 * i, 2 * i, pnl=-0.01 * i * i, spread=0.02 * i, a60=-0.05 * i),
        "as:wide/l3": snap(50.0 * i, i, pnl=0.02 * i, spread=0.03 * i, a60=-0.01 * i),
    }


def test_blocks_are_differences_of_round_lines(tmp_path: Path) -> None:
    # five round lines and the final line a round later; blocks of two rounds
    f = write_session(tmp_path / "s.jsonl", T0, [(T0 + i * H // 6, cum(i)) for i in range(1, 7)])
    info, blocks = session_blocks(f, block_rounds=2)
    assert [b.end_us - T0 for b in blocks] == [2 * H // 6, 4 * H // 6, H]
    assert [b.hours for b in blocks] == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    base = [b.sums["btcusd"]["as/l3"] for b in blocks]
    # (notional, fills, spread, adverse 1 s, 10 s, 60 s, inventory, pre-fee P&L)
    assert base[0] == pytest.approx((200.0, 4, 0.04, -0.025, -0.05, -0.1, -0.04 + 0.06, -0.04))
    assert base[1][0] == pytest.approx(200.0) and base[1][7] == pytest.approx(-0.16 + 0.04)
    assert base[2][0] == pytest.approx(200.0) and base[2][7] == pytest.approx(-0.36 + 0.16)
    assert blocks[1].sums["btcusd"]["as:wide/l3"] == pytest.approx(
        (100.0, 2, 0.06, -0.005, -0.01, -0.02, 0.0, 0.04)
    )
    # the blocks add up to the final line
    tot = [sum(b[j] for b in base) for j in range(8)]
    assert tot[0] == pytest.approx(600.0) and tot[1] == 12 and tot[7] == pytest.approx(-0.36)
    assert blocks[0].sums["ethusd"] == blocks[0].sums["btcusd"]
    assert info["blocks"] == 3 and info["hours"] == pytest.approx(1.0) and info["commit"] == "c1"
    assert info["start_us"] == T0 and info["end_us"] == T0 + H and len(info["sha256"]) == 64
    assert info["mode"] == "replay" and info["from_us"] is None and info["until_us"] is None


def test_the_final_line_closes_the_last_block(tmp_path: Path) -> None:
    # four rounds, then a final line a little later: with blocks of two rounds the tail joins
    # the second block instead of making a block of its own
    lines = [(T0 + i * H // 6, cum(i)) for i in range(1, 5)] + [(T0 + 4 * H // 6 + 1000, cum(5))]
    _, blocks = session_blocks(write_session(tmp_path / "s.jsonl", T0, lines), block_rounds=2)
    assert len(blocks) == 2 and blocks[1].end_us == T0 + 4 * H // 6 + 1000
    assert blocks[1].sums["btcusd"]["as/l3"][0] == pytest.approx(300.0)
    # a session shorter than one block is one block
    _, one = session_blocks(write_session(tmp_path / "t.jsonl", T0, [(T0 + H // 6, cum(1))]), block_rounds=6)
    assert len(one) == 1 and one[0].hours == pytest.approx(1 / 6)
    assert one[0].sums["btcusd"]["as:wide/l3"][0] == 50.0
    with pytest.raises(ValueError, match="block_rounds"):
        session_blocks(tmp_path / "t.jsonl", block_rounds=0)


def test_an_agent_with_no_numbers_on_a_line_keeps_what_it_had(tmp_path: Path) -> None:
    quiet = {"as/l3": {"strategy": "as"}, "as:wide/l3": {"strategy": "as"}}
    at = [T0 + i * H // 6 for i in range(1, 6)]
    lines = [(at[0], quiet), (at[1], cum(2)), (at[2], quiet), (at[3], cum(4)), (at[3] + 9, cum(5))]
    _, blocks = session_blocks(write_session(tmp_path / "s.jsonl", T0, lines), block_rounds=1)
    assert [b.sums["btcusd"]["as/l3"][0] for b in blocks] == [0.0, 200.0, 0.0, 300.0]


def test_blocks_start_at_from_us(tmp_path: Path) -> None:
    zero = {"as/l3": snap(), "as:wide/l3": snap()}
    start = T0 + H // 6 + 5  # trading starts just after the first round line
    at = [T0 + i * H // 6 for i in range(1, 5)]
    lines = [(at[0], zero), (at[1], cum(1)), (at[2], cum(2)), (at[2] + 9, cum(3))]
    f = write_session(tmp_path / "s.jsonl", T0, lines, from_us=start, until_us=T0 + H)
    info, blocks = session_blocks(f, block_rounds=1)
    assert len(blocks) == 2 and blocks[0].hours == pytest.approx((H // 6 - 5) / H)
    assert blocks[0].sums["btcusd"]["as/l3"][0] == 100.0 and blocks[1].sums["btcusd"]["as/l3"][0] == 200.0
    assert info["start_us"] == start and info["from_us"] == start and info["until_us"] == T0 + H
    assert info["hours"] == pytest.approx((2 * H // 6 + 9 - 5) / H)
    # a from_us before the recording changes nothing
    g = write_session(tmp_path / "g.jsonl", T0, lines, from_us=T0 - 1)
    assert session_blocks(g, 1)[0]["start_us"] == T0 and len(session_blocks(g, 1)[1]) == 3
    assert session_blocks(g, 1)[1][0].hours == pytest.approx(1 / 6)
    # an agent that traded before from_us: the file is not what its header says. Every line is
    # looked at, also one that is not the end of a block
    bad = [(at[0], cum(1)), (at[1], cum(2)), (at[2], cum(3))]
    for rounds in (1, 2, 6):
        with pytest.raises(ValueError, match="before from_us"):
            session_blocks(write_session(tmp_path / "b.jsonl", T0, bad, from_us=start), rounds)
    assert len(session_blocks(write_session(tmp_path / "b.jsonl", T0, bad, from_us=at[0] - 1), 1)[1]) == 2
    # a round line stamped exactly at from_us is not inside the window: trades on it are refused
    with pytest.raises(ValueError, match="before from_us"):
        session_blocks(write_session(tmp_path / "e.jsonl", T0, bad, from_us=at[0]), 1)
    # and with no trades on it, it ends no block (a block of zero hours would change every draw)
    quiet = [(at[0], zero), (at[1], cum(1)), (at[2], cum(2)), (at[3], cum(3))]
    info, blocks = session_blocks(write_session(tmp_path / "q.jsonl", T0, quiet, from_us=at[0]), 1)
    assert len(blocks) == 2 and info["blocks"] == 2 and info["start_us"] == at[0]
    assert [b.hours for b in blocks] == pytest.approx([1 / 6, 2 / 6])  # the last takes the final line


def test_only_a_whole_session_is_scored(tmp_path: Path) -> None:
    lines = [(T0 + i * H // 6, cum(i)) for i in range(1, 4)]
    ok = write_session(tmp_path / "ok.jsonl", T0, lines)
    assert session_blocks(ok, 6)[0]["blocks"] == 1
    for name, kw in (("killed", {"end": None}), ("error", {"end": "error"}), ("nofinal", {"final": False})):
        with pytest.raises(ValueError, match="not a whole session"):
            session_blocks(write_session(tmp_path / f"{name}.jsonl", T0, lines, **kw), 6)  # type: ignore[arg-type]
    two = tmp_path / "two.jsonl"
    two.write_text(ok.read_text() + ok.read_text())
    with pytest.raises(ValueError, match="two sessions"):
        session_blocks(two, 6)
    torn = tmp_path / "torn.jsonl"
    torn.write_text(ok.read_text()[:-40])
    with pytest.raises(ValueError):
        session_blocks(torn, 6)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="not a whole session"):
        session_blocks(empty, 6)


def span(tmp_path: Path, name: str, start: int, n: int = 3, **kw: Any) -> Path:
    return write_session(
        tmp_path / name, start, [(start + i * H // 6, cum(i)) for i in range(1, n + 1)], **kw
    )


def test_files_are_put_in_time_order_and_must_agree(tmp_path: Path) -> None:
    a, b = span(tmp_path, "a.jsonl", T0), span(tmp_path, "b.jsonl", T0 + 10 * H)
    infos, blocks = load_blocks([b, a], block_rounds=1)
    assert [i["file"] for i in infos] == ["a.jsonl", "b.jsonl"]
    assert [bl.file for bl in blocks] == ["a.jsonl"] * 2 + ["b.jsonl"] * 2
    assert [bl.end_us for bl in blocks] == sorted(bl.end_us for bl in blocks)
    with pytest.raises(ValueError, match="no session file"):
        load_blocks([], 1)
    with pytest.raises(ValueError, match="overlap"):
        load_blocks([a, a], 1)
    with pytest.raises(ValueError, match="overlap"):
        load_blocks([a, span(tmp_path, "late.jsonl", T0 + 3 * H // 6 - 1)], 1)
    touching = span(tmp_path, "touch.jsonl", T0 + 3 * H // 6)  # starts where a ends: no overlap
    assert len(load_blocks([touching, a], 1)[1]) == 4
    late = T0 + 20 * H
    for name, kw, field in (
        ("c.jsonl", {"commit": "c2"}, "commit"),
        ("d.jsonl", {"config": {"round_s": 5}}, "config"),
        ("e.jsonl", {"linear_models_sha256": {"btcusd": "x"}}, "linear_models_sha256"),
        ("f.jsonl", {"from_us": T0}, "from_us"),
        ("g.jsonl", {"until_us": late + H}, "until_us"),
    ):
        with pytest.raises(ValueError, match=rf"differ in \['{field}'\]"):
            load_blocks([a, span(tmp_path, name, late, **kw)], 1)
    # a named commit: every file must have been run at exactly it
    assert len(load_blocks([a, b], 1, commit="c1")[1]) == 4
    with pytest.raises(ValueError, match="was run at commit c1, not c2"):
        load_blocks([a, b], 1, commit="c2")
    # a named window: every header must carry exactly it
    w = (T0 - 5, T0 + 50 * H)
    wa = span(tmp_path, "wa.jsonl", T0, from_us=w[0], until_us=w[1])
    wb = span(tmp_path, "wb.jsonl", late, from_us=w[0], until_us=w[1])
    assert len(load_blocks([wa, wb], 1, window=w)[1]) == 4
    for bad in ((w[0] + 1, w[1]), (w[0], w[1] - 1)):
        with pytest.raises(ValueError, match="not replayed with the window"):
            load_blocks([wa, wb], 1, window=bad)
    with pytest.raises(ValueError, match="not replayed with the window"):
        load_blocks([a, b], 1, window=w)  # no window in the headers
    # a named block length: the rounds must make it
    assert len(load_blocks([a, b], 6, block_s=3600)[1]) == 2
    with pytest.raises(ValueError, match="are not 3600 s"):
        load_blocks([a, b], 5, block_s=3600)
    with pytest.raises(ValueError, match="are not 3600 s"):
        load_blocks([span(tmp_path, "r.jsonl", T0, config={"round_s": 60})], 6, block_s=3600)
    assert load_blocks([a], 6)[0][0]["round_s"] == 600


def test_part_cuts_consecutive_blocks() -> None:
    blocks = [Block("f", i, 1.0, {}) for i in range(10)]
    got = [[b.end_us for b in part(blocks, k, 3)] for k in range(3)]
    assert got == [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]
    for k, n in ((3, 3), (-1, 3)):
        with pytest.raises(ValueError, match="part"):
            part(blocks, k, n)


# ---- the scorer: statistics ---------------------------------------------------------------------
def test_p_two_sided_by_hand() -> None:
    assert p_two_sided([1.0] * 99 + [-1.0], 100) == pytest.approx(2 * 2 / 101)
    assert p_two_sided([-1.0] * 99 + [1.0], 100) == pytest.approx(2 * 2 / 101)
    assert p_two_sided([1.0] * 100, 100) == pytest.approx(2 / 101)  # never zero
    assert p_two_sided([1.0] * 50 + [-1.0] * 50, 100) == 1.0  # capped
    assert p_two_sided([0.0] * 10 + [1.0] * 90, 100) == pytest.approx(2 * 11 / 101)  # a tie is on both sides
    assert p_two_sided([1.0] * 49, 100) is None  # under half the replicates
    assert p_two_sided([1.0] * 50, 100) == pytest.approx(2 / 51)
    assert p_two_sided([], 0) is None


def test_holm_by_hand() -> None:
    h = holm({"a": 0.001, "b": 0.02, "c": 0.04, "d": None}, alpha=0.05)
    assert h["a"] == {"p_holm": pytest.approx(0.004), "reject": True}  # 4 x 0.001
    assert h["b"] == {"p_holm": pytest.approx(0.06), "reject": False}  # 3 x 0.02
    assert h["c"] == {"p_holm": pytest.approx(0.08), "reject": False}  # 2 x 0.04
    assert h["d"] == {"p_holm": None, "reject": False}
    # the adjusted values never go down, and are capped at 1
    h = holm({"a": 0.01, "b": 0.011, "c": 0.9})
    assert h["a"]["p_holm"] == pytest.approx(0.03) and h["b"]["p_holm"] == pytest.approx(0.03)  # not 0.022
    assert (
        h["c"]["p_holm"] == pytest.approx(0.9)
        and h["a"]["reject"]
        and h["b"]["reject"]
        and not h["c"]["reject"]
    )
    assert holm({"a": 0.6, "b": 0.7}) == {
        "a": {"p_holm": 1.0, "reject": False},
        "b": {"p_holm": 1.0, "reject": False},
    }
    # a hypothesis without a p-value still counts in the family
    assert not holm({"a": 0.02, "b": None, "c": None})["a"]["reject"]
    assert holm({"a": 0.02})["a"] == {"p_holm": pytest.approx(0.02), "reject": True}
    assert holm({"a": 0.05})["a"]["reject"] and not holm({"a": 0.0501})["a"]["reject"]  # at alpha: rejected


def pair_block(
    i: int, wide: tuple[float, ...] | None, base: tuple[float, ...] | None, hours: float = 1.0
) -> Block:
    sums = {}
    if wide is not None:
        sums["as:wide/l3"] = wide
    if base is not None:
        sums["as/l3"] = base
    return Block("f", i, hours, {"btcusd": sums})


def sums(notional: float, fills: float, pnl: float) -> tuple[float, ...]:
    return (notional, fills, 0.5 * pnl, 0.0, 0.0, 0.25 * pnl, 0.25 * pnl, pnl)


def test_family_stats_by_hand() -> None:
    blocks = [
        pair_block(1, sums(100.0, 2, 0.01), sums(200.0, 5, -0.04)),
        pair_block(2, sums(300.0, 6, 0.06), sums(200.0, 3, -0.02), hours=0.5),
        pair_block(3, None, sums(1000.0, 9, -1.0)),  # the variant did not run: not in the comparison
        pair_block(4, sums(50.0, 1, 0.5), None),
    ]
    out = family_stats(blocks, reps=200, seed=1)
    m = out["variants"]["wide"]["btcusd"]
    assert (m["agent"], m["base"], m["blocks"], m["hours"], m["fills"], m["base_fills"]) == (
        "as:wide/l3",
        "as/l3",
        2,
        1.5,
        8.0,
        8.0,
    )
    assert m[PRIMARY] == pytest.approx(1e4 * (0.07 / 400 - (-0.06) / 400))
    assert m["fill_ratio"] == pytest.approx(1.0) and m["pnl_gap_bps"] == pytest.approx(1e4 * 0.13 / 400)
    assert m[PER_HOUR] == pytest.approx(0.13 / 1.5)
    want = _delta_stats(
        [400.0, 8, 0.035, 0, 0, 0.0175, 0.0175, 0.07, 400.0, 8, -0.03, 0, 0, -0.015, -0.015, -0.06]
    )
    assert {k: m[k] for k in want} == pytest.approx(want)
    base = out["bases"]["as"]["btcusd"]
    assert (base["agent"], base["blocks"], base["hours"], base["fills"]) == ("as/l3", 3, 2.5, 17.0)
    assert base["pnl_prefee_bps"] == pytest.approx(1e4 * -1.06 / 1400)
    assert base["pnl_usd_per_hour"] == pytest.approx(-1.06 / 2.5) and base["fills_per_hour"] == pytest.approx(
        6.8
    )
    # nothing ran on the other pair, or for the other variants: no value, never a pass
    eth = out["variants"]["wide"]["ethusd"]
    assert eth["blocks"] == 0 and eth[PRIMARY] is None and eth["p"] is None and eth["reject"] is False
    assert (
        out["bases"]["naive"]["ethusd"]["blocks"] == 0
        and out["bases"]["naive"]["ethusd"]["pnl_prefee_bps"] is None
    )
    assert set(out["variants"]) == set(FAMILY) and all(
        set(v) == {"btcusd", "ethusd"} for v in out["variants"].values()
    )
    assert family_stats(blocks, reps=200, seed=1) == out  # fixed seed
    assert family_stats(blocks, reps=200, seed=2)["variants"]["wide"]["btcusd"]["ci95"] != m["ci95"]


def test_p_values_and_holm_over_the_whole_family() -> None:
    # the variant beats its base in every block, so every replicate is on one side of zero
    blocks = [pair_block(i, sums(100.0, 2, 0.01 * (1 + i % 3)), sums(100.0, 2, -0.01)) for i in range(30)]
    m = family_stats(blocks, reps=1000)["variants"]["wide"]["btcusd"]
    assert m["p"] == pytest.approx(2 / 1001)
    # twelve hypotheses (six variants on two pairs), although only this one has data
    assert m["p_holm"] == pytest.approx(12 * 2 / 1001) and m["reject"] is True
    lo, hi = m["ci95"][PRIMARY]
    assert 0 < lo <= m[PRIMARY] <= hi
    few = family_stats(blocks, reps=200)["variants"]["wide"]["btcusd"]
    assert few["p_holm"] == pytest.approx(12 * 2 / 201) and few["reject"] is False
    # no difference on average: not rejected
    flat = [pair_block(i, sums(100.0, 2, 0.01 if i % 2 else -0.01), sums(100.0, 2, 0.0)) for i in range(30)]
    m = family_stats(flat, reps=1000)["variants"]["wide"]["btcusd"]
    assert m["p"] > 0.5 and m["reject"] is False
    # one block: no bootstrap, no p-value
    one = family_stats(blocks[:1], reps=1000)["variants"]["wide"]["btcusd"]
    assert one["p"] is None and one["ci95"][PRIMARY] == (None, None) and one[PRIMARY] is not None


# ---- the scorer: output and CLI -----------------------------------------------------------------
def test_score_variants_output_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a, b = span(tmp_path, "a.jsonl", T0, n=12), span(tmp_path, "b.jsonl", T0 + 10 * H, n=9)
    out = score_variants([b, a], reps=100)
    assert (out["version"], out["sessions"], out["blocks"], out["hypotheses"]) == (
        "phase2-variants-1",
        2,
        4,
        12,
    )
    assert out["hours"] == pytest.approx(3.5) and out["block_rounds"] == 6 and out["alpha"] == 0.05
    assert [i["file"] for i in out["inputs"]] == ["a.jsonl", "b.jsonl"] and "config" not in out["inputs"][0]
    assert out["family"] == list(FAMILY) and out["part"] is None and out["primary"] == PRIMARY
    w = out["variants"]["wide"]["ethusd"]
    assert w["blocks"] == 4 and w["fill_ratio"] == pytest.approx(0.5)
    assert score_variants([a, b], reps=100, part_of=(1, 2))["blocks"] == 2
    dest = tmp_path / "out.json"
    assert main(["score-variants", str(a), str(b), "--reps", "100", "--out", str(dest)]) == 0
    assert json.loads(dest.read_text()) == json.loads(json.dumps(out))
    assert main(["score-variants", str(a), str(b), "--reps", "100", "--part", "1", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["part"] == [1, 2]
    assert main(["score-variants", str(a), str(a)]) == 2
    assert "overlap" in capsys.readouterr().err
    assert main(["score-variants", str(a), str(b), "--reps", "100", "--commit", "c1"]) == 0
    assert json.loads(capsys.readouterr().out)["commit"] == "c1" and out["commit"] is None
    assert main(["score-variants", str(a), str(b), "--commit", "c2"]) == 2
    assert "not c2" in capsys.readouterr().err
    assert (out["block_s"], out["window"], out["inputs"][0]["round_s"]) == (3600, None, 600)
    assert main(["score-variants", str(a), str(b), "--window", str(T0), str(T0 + 50 * H)]) == 2
    assert "window" in capsys.readouterr().err
    assert main(["score-variants", str(a), str(b), "--block-s", "600"]) == 2
    assert "are not 600 s" in capsys.readouterr().err
    short = span(tmp_path, "short.jsonl", T0 + 30 * H, n=9, config={"round_s": 60})
    assert main(["score-variants", str(short), "--reps", "100"]) == 2  # the default block is an hour
    assert "are not 3600 s" in capsys.readouterr().err
    w = (T0 - 1, T0 + 50 * H)
    wa = span(tmp_path, "wa.jsonl", T0, n=9, from_us=w[0], until_us=w[1])
    assert main(["score-variants", str(wa), "--reps", "100", "--window", str(w[0]), str(w[1])]) == 0
    assert json.loads(capsys.readouterr().out)["window"] == list(w)
    # the records each replay read, from its final line: to match against the coverage log
    assert [i["records"] for i in out["inputs"]] == [12000, 9000]


def test_block_autocorrelation_by_hand() -> None:
    def blocks(diffs: list[float | None], file: str = "f") -> list[Block]:
        # the base makes 0 bps on 100 USD, the variant d bps on 50 USD; None: the variant is absent
        out = []
        for i, d in enumerate(diffs):
            ag = {"as/l3": sums(100.0, 2, 0.0)}
            if d is not None:
                ag["as:wide/l3"] = sums(50.0, 1, 50.0 * d / 1e4)
            out.append(Block(file, i, 1.0, {"btcusd": ag}))
        return out

    def ac(bs: list[Block]) -> float | None:
        return block_autocorr(bs, "btcusd", "as:wide/l3", "as/l3")

    # neighbours (1,2) (2,3) (3,5) (5,4): by hand, the correlation of [1,2,3,5] with [2,3,5,4]
    x, y = [1.0, 2.0, 3.0, 5.0], [2.0, 3.0, 5.0, 4.0]
    mx, my = sum(x) / 4, sum(y) / 4
    want = (
        sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    )
    assert want == pytest.approx(0.6803, abs=1e-4)
    assert ac(blocks([1, 2, 3, 5, 4])) == pytest.approx(want)
    assert ac(blocks([1, 2, 1, 2, 1, 2])) == pytest.approx(-1.0)  # alternating
    assert ac(blocks([1, 2, 3, 4])) == pytest.approx(1.0)  # three neighbours are enough
    assert ac(blocks([1, 2, 3])) is None  # two are not
    assert ac(blocks([2, 2, 2, 2, 2])) is None  # no variation
    # a block without the variant breaks the chain: (1,2) (3,5) (5,4) are the neighbours left
    gap = ac(blocks([1, 2, None, 3, 5, 4]))
    x, y = [1.0, 3.0, 5.0], [2.0, 5.0, 4.0]
    mx, my = sum(x) / 3, sum(y) / 3
    want = (
        sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    )
    assert gap == pytest.approx(want) and gap != pytest.approx(ac(blocks([1, 2, 3, 5, 4])))
    # ... and so does the end of a file: the last block of one span is not the next one's neighbour
    two = [*blocks([1, 2, 3], "f"), *blocks([5, 4, 6], "g")]
    assert ac(two) == pytest.approx(0.7483, abs=1e-4)  # neighbours (1,2) (2,3) (5,4) (4,6)
    assert ac(blocks([1, 2, 3, 5, 4, 6])) == pytest.approx(0.7, abs=1e-4)  # one file: (3,5) counts too
    # a block in which one of the two did not trade has no difference in bps
    idle = blocks([1, 2, 3, 5, 4])
    idle[2] = Block("f", 2, 1.0, {"btcusd": {"as/l3": sums(100.0, 2, 0.0), "as:wide/l3": sums(0.0, 0, 0.0)}})
    assert ac(idle) is None  # neighbours left: (1,2) (5,4)


def test_the_longer_block_sensitivity_and_the_held_out_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import market_maker

    t, e = HELD_OUT
    assert (t, e, TAG, SENSITIVITY_BLOCKS) == (1798675200000000, 1801180800000000, "phase2-variants-1", 4)
    kw = {"from_us": t, "until_us": e}
    a = span(tmp_path, "a.jsonl", t + H, n=60, **kw)  # 10 hours
    b = span(tmp_path, "b.jsonl", t + 20 * H, n=30, **kw)  # 5 hours
    out = score_variants([a, b], reps=100, window=(t, e))
    # the same test on blocks four times as long: 24 rounds; 10 h -> 3 blocks, 5 h -> 2
    sens = out["sensitivity"]
    assert (out["blocks"], sens["blocks"], sens["block_rounds"], out["held_out"]) == (15, 5, 24, 0)
    w, sw = out["variants"]["wide"]["btcusd"], sens["variants"]["wide"]["btcusd"]
    assert set(sw) == {"blocks", "hours", PRIMARY, "p", "p_holm", "reject", "ci95"}
    assert sw["blocks"] == 5 and sw["hours"] == pytest.approx(w["hours"]) == pytest.approx(15.0)
    assert sw[PRIMARY] == pytest.approx(w[PRIMARY])  # the pooled value does not depend on the blocks
    assert sw["ci95"] != w["ci95"][PRIMARY] and len(sw["ci95"]) == 2
    assert set(sens["variants"]) == set(FAMILY) and set(sens["variants"]["front"]) == set(PAIRS)
    assert score_variants([a, b], reps=100, part_of=(0, 3))["sensitivity"] is None
    # the sensitivity honours the same refusals: four hours of rounds must be four hours
    with pytest.raises(ValueError, match="are not 14400 s"):
        sensitivity([a, b], 100, SEED, 5, None, None, 3600)

    # the held-out run: everything as frozen, or refused
    ok = score_variants([a, b], window=(t, e), commit="c1", held_out=True)
    assert (ok["held_out"], ok["reps"], ok["seed"], ok["block_s"], ok["window"]) == (
        1,
        10_000,
        SEED,
        3600,
        [t, e],
    )
    for bad in (
        {"part_of": (0, 3)},
        {"reps": 9_999},
        {"seed": SEED + 1},
        {"block_rounds": 3, "block_s": 1800},
        {"block_s": None},
        {"window": (t, e - 1)},
        {"window": None},
        {"commit": None},
    ):
        with pytest.raises(ValueError, match="the held-out run takes"):
            score_variants([a, b], **{"window": (t, e), "commit": "c1", **bad}, held_out=True)  # type: ignore[arg-type]

    # the command takes the commit from the tag and the window from the code
    monkeypatch.setattr(market_maker, "tag_commit", lambda tag: {"phase2-variants-1": "c1"}[tag])
    dest = tmp_path / "v.json"
    assert main(["score-variants", str(a), str(b), "--held-out", "--out", str(dest)]) == 0
    got = json.loads(dest.read_text())
    assert (got["held_out"], got["commit"], got["window"], got["part"]) == (1, "c1", [t, e], None)
    assert got == json.loads(json.dumps(ok))
    for extra in (["--part", "0", "3"], ["--commit", "c1"], ["--window", str(t), str(e)]):
        assert main(["score-variants", str(a), str(b), "--held-out", *extra]) == 2
        assert "--held-out takes no" in capsys.readouterr().err
    for extra in (["--reps", "100"], ["--block-s", "600"]):
        assert main(["score-variants", str(a), str(b), "--held-out", *extra]) == 2
        assert "the held-out run takes" in capsys.readouterr().err
    # a replay run at another commit than the tag's, or without the window, is refused
    monkeypatch.setattr(market_maker, "tag_commit", lambda tag: "c2")
    assert main(["score-variants", str(a), str(b), "--held-out"]) == 2
    assert "not c2" in capsys.readouterr().err
    monkeypatch.setattr(market_maker, "tag_commit", lambda tag: "c1")
    plain = span(tmp_path, "plain.jsonl", t + 40 * H, n=12)
    assert main(["score-variants", str(plain), "--held-out"]) == 2
    assert "not replayed with the window" in capsys.readouterr().err

    # the protocol claims: graded like the void rule
    proto = protocol_bands()
    check_offline_bands(proto)
    assert proto["version"] == "phase2-variants-1-protocol"
    assert [c["id"] for c in proto["claims"]] == ["H-held-out", "H-reps", "H-seed", "H-block", "H-family"]

    def results(doc: dict[str, Any]) -> dict[str, str]:
        return {c["id"]: c["result"] for c in grade_offline({"variants": doc}, proto)["claims"]}

    assert set(results(ok).values()) == {"pass"}
    loose = score_variants([a, b], reps=100, window=(t, e), commit="c1")
    assert results(loose) == {
        "H-held-out": "fail",
        "H-reps": "fail",
        "H-seed": "pass",
        "H-block": "pass",
        "H-family": "pass",
    }
    assert results({**ok, "seed": SEED + 1, "block_s": 7200, "hypotheses": 11}) == {
        "H-held-out": "pass",
        "H-reps": "pass",
        "H-seed": "fail",
        "H-block": "fail",
        "H-family": "fail",
    }
    assert results({**ok, "reps": 10_001})["H-reps"] == "fail"


def test_tag_commit_reads_the_tag_or_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from market_maker import tag_commit

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "f").write_text("1")
    git("add", "f")
    git("commit", "-q", "-m", "one")
    first = git("rev-parse", "HEAD")
    git("tag", "-a", "pin", "-m", "pin")  # an annotated tag: its own object, not the commit
    (tmp_path / "f").write_text("2")
    git("commit", "-q", "-am", "two")
    git("branch", "other-name")
    monkeypatch.chdir(tmp_path)
    assert tag_commit("pin") == first != git("rev-parse", "HEAD") and first != git("rev-parse", "pin")
    for missing in ("nope", "other-name"):  # a branch of that name is not a tag
        with pytest.raises(ValueError, match=f"no tag {missing}"):
            tag_commit(missing)


def test_replay_score_grade_end_to_end(
    fixture_recording: tuple[Path, list[dict[str, Any]]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, _ = fixture_recording
    replay(raw, tmp_path / "r.jsonl")
    scored = tmp_path / "v.json"
    args = ["score-variants", str(tmp_path / "r.jsonl"), "--reps", "100", "--out", str(scored)]
    assert main(args) == 2 and not scored.exists()  # rounds of 5 s do not make a one-hour block
    assert main([*args, "--block-s", "30"]) == 0
    out = json.loads(scored.read_text())
    front = out["variants"]["front"]["btcusd"]
    assert front["blocks"] == out["blocks"] >= 1 and front["base"] == "naive/l3" and front["base_fills"] > 0
    assert out["inputs"][0]["mode"] == "replay" and out["variants"]["wide"]["ethusd"]["blocks"] == 0
    bands = tmp_path / "bands.json"
    claims = [
        {"id": "hours", "source": "variants", "path": "variants/front/btcusd/hours", "lo": 1e-9},
        {"id": "void", "source": "variants", "path": "variants/front/btcusd/hours", "lo": 24.0},
        {"id": "none", "source": "variants", "path": "variants/wide/ethusd/pnl_prefee_bps_delta", "lo": -1.0},
    ]
    bands.write_text(json.dumps({"version": "t", "claims": claims}))
    capsys.readouterr()
    assert main(["grade-offline", f"variants={scored}", "--bands", str(bands), "--draft-bands"]) == 0
    got = {c["id"]: c["result"] for c in json.loads(capsys.readouterr().out)["grade"]["claims"]}
    assert got == {"hours": "pass", "void": "fail", "none": "no_data"}


# ---- how the bands are set ----------------------------------------------------------------------
def test_band_rules_by_hand() -> None:
    assert band([0.5, 0.8, 1.0]) == (0.25, 2.0, "A")  # half the smallest to twice the largest
    # a bound that is a whole number of steps stays where it is, whatever the division's float error
    assert 0.29 / 0.01 < 29 and 0.07 / 0.01 > 7 and 0.28 / 0.01 > 28
    assert variants._outward(0.29, 0.5, 0.01) == (0.29, 0.5)
    assert variants._outward(0.01, 0.07, 0.01) == (0.01, 0.07)
    assert variants._outward(0.1, 0.28, 0.01) == (0.1, 0.28)
    assert variants._outward(0.291, 0.279, 0.01) == (0.29, 0.28)  # and still outward off the grid
    assert band([-0.5, -0.8, -1.0]) == (-2.0, -0.25, "A")
    assert band([1.0, 0.25, 0.8]) == (0.12, 2.0, "A")  # exactly a quarter of the largest: still A
    assert band([0.24, 0.8, 1.0]) == (-0.52, 1.76, "B")  # under a quarter: the range (0.76) either side
    assert band([-0.1, 0.3, 0.2]) == (-0.5, 0.7, "B")  # mixed signs
    assert band([0.0, 0.3, 0.2]) == (-0.3, 0.6, "B")  # zero has no sign
    assert band([0.0, -0.3, -0.2]) == (-0.6, 0.3, "B")
    # rounded outward, on both sides of zero
    assert band([0.301, 0.4, 0.502]) == (0.15, 1.01, "A")
    assert band([-0.301, -0.4, -0.502]) == (-1.01, -0.15, "A")
    assert band([0.105, 0.3, 0.502]) == (-0.3, 0.9, "B")  # -0.292 down, 0.899 up
    assert band([1.5, 1.5, 1.5]) == (0.75, 3.0, "A")
    # never narrower than the statistic's interval on all the development data
    wide = ", widened to the development interval"
    assert band([0.5, 0.8, 1.0], within=(0.25, 2.0)) == (0.25, 2.0, "A")  # the same band: not widened
    assert band([0.5, 0.8, 1.0], within=(0.3, 1.9)) == (0.25, 2.0, "A")
    assert band([0.5, 0.8, 1.0], within=(0.251, 1.999)) == (0.25, 2.0, "A")  # inside after rounding
    assert band([0.5, 0.8, 1.0], within=(-0.104, 1.2)) == (-0.11, 2.0, "A" + wide)
    assert band([0.5, 0.8, 1.0], within=(0.4, 2.304)) == (0.25, 2.31, "A" + wide)
    assert band([0.07, -0.01, 0.0], within=(-0.281, 0.42)) == (-0.29, 0.42, "B" + wide)
    assert band([0.07, -0.01, 0.0]) == (-0.09, 0.15, "B")
    # a ratio: the rules run on the logarithms, so "one sign" is one side of 1
    assert band([0.5, 0.5, 0.25], log=True) == (0.06, 0.71, "A")  # 1/16 to 1/sqrt(2)
    assert band([2, 4, 2], log=True) == (1.41, 16.0, "A")  # sqrt(2) to 4 squared
    assert band([1.0, 2.0, 0.5], log=True) == (0.12, 8.0, "B")  # a factor of 4 either side
    assert band([0.8, 0.9, 1.25], log=True) == (0.51, 1.96, "B")  # both sides of 1
    assert band([0.8, 0.9, 1.25]) == (0.4, 2.5, "A")  # what the plain rule would have said
    assert band([0.5, 0.5, 0.25], within=(0.05, 0.6), log=True) == (0.05, 0.71, "A" + wide)
    with pytest.raises(ValueError):
        band([0.5, 0.0, 0.25], log=True)


def fake_part(vals: dict[str, float | None]) -> dict[str, Any]:
    return {"variants": {v: {p: dict(vals) for p in PAIRS} for v in FAMILY}}


def fake_whole(ci: dict[str, list[float] | None]) -> dict[str, Any]:
    return {"variants": {v: {p: {"ci95": dict(ci)} for p in PAIRS} for v in FAMILY}}


def test_bands_file_from_parts_and_void_file() -> None:
    parts = [fake_part({PRIMARY: x, "fill_ratio": r}) for x, r in ((0.5, 0.8), (0.8, 0.9), (1.0, 1.25))]
    whole = fake_whole({PRIMARY: [0.6, 0.9], "fill_ratio": [0.7, 1.3]})
    whole["variants"]["skew"]["ethusd"]["ci95"] = {PRIMARY: [-0.2, 0.9], "fill_ratio": [0.7, 2.6]}
    bands = bands_from_parts(parts, whole)
    check_offline_bands(bands)
    assert bands["version"] == "phase2-variants-1" and len(bands["claims"]) == 2 * len(FAMILY) * len(PAIRS)
    first, second = bands["claims"][:2]
    assert first == {
        "id": "P-wide-btcusd",
        "note": "primary, rule A",
        "source": "variants",
        "path": "variants/wide/btcusd/pnl_prefee_bps_delta",
        "lo": 0.25,
        "hi": 2.0,
    }
    assert (second["id"], second["note"], second["path"]) == (
        "F-wide-btcusd",
        "secondary, rule B (on the logarithm)",
        "variants/wide/btcusd/fill_ratio",
    )
    assert (second["lo"], second["hi"]) == (0.51, 1.96)
    assert {c["id"].split("-")[0] for c in bands["claims"]} == set(BAND_KEYS)
    parts[1]["variants"]["calm"]["ethusd"][PRIMARY] = None
    # a band the interval on all the development data does not fit in is widened, and says so
    by_id = {c["id"]: c for c in bands["claims"]}
    assert (by_id["P-skew-ethusd"]["lo"], by_id["P-skew-ethusd"]["hi"]) == (-0.2, 2.0)
    assert by_id["P-skew-ethusd"]["note"] == "primary, rule A, widened to the development interval"
    assert (by_id["F-skew-ethusd"]["lo"], by_id["F-skew-ethusd"]["hi"]) == (0.51, 2.6)
    assert by_id["F-skew-ethusd"]["note"] == (
        "secondary, rule B, widened to the development interval (on the logarithm)"
    )
    assert by_id["P-skew-btcusd"]["note"] == "primary, rule A"
    # a statistic with no value in one part, or no interval on the whole, gets no band
    parts[1]["variants"]["calm"]["ethusd"][PRIMARY] = None
    whole["variants"]["inv2"]["btcusd"]["ci95"]["fill_ratio"] = [None, None]  # as the scorer writes it
    whole["variants"]["inv2"]["ethusd"]["ci95"]["fill_ratio"] = None
    ids = {c["id"] for c in bands_from_parts(parts, whole)["claims"]}
    assert "P-calm-ethusd" not in ids and "F-calm-ethusd" in ids
    assert "F-inv2-btcusd" not in ids and "P-inv2-btcusd" in ids and len(ids) == 21
    assert "F-inv2-ethusd" not in ids and "P-inv2-ethusd" in ids
    # ... and so does a fill ratio that is zero in a part (the variant did not trade in it)
    parts[2]["variants"]["front"]["ethusd"]["fill_ratio"] = 0.0
    ids = {c["id"] for c in bands_from_parts(parts, whole)["claims"]}
    assert "F-front-ethusd" not in ids and "P-front-ethusd" in ids and len(ids) == 20
    void = void_bands()
    check_offline_bands(void)
    assert VOID_MIN_HOURS == 24.0 and void["version"] == "phase2-variants-1-void"
    ids = [c["id"] for c in void["claims"]]
    assert ids[:2] == ["V-wide-btcusd", "V-wide-ethusd"] and ids[12:14] == ["D-wide-btcusd", "D-wide-ethusd"]
    assert len(ids) == 24 and len(set(ids)) == 24
    hours, data = void["claims"][:12], void["claims"][12:]
    assert all(c["lo"] == 24.0 and "hi" not in c and c["path"].endswith("/hours") for c in hours)
    assert all(c["lo"] == 0.0 and "hi" not in c and c["path"].endswith("/p") for c in data)
    # the void file grades a scorer output: 24 hours pass, just under fail, nothing is no_data;
    # a comparison with no p-value (an agent that never traded) is no_data whatever its hours
    out = fake_part({"hours": 24.0, "p": 0.0})
    out["variants"]["skew"]["ethusd"]["hours"] = 23.999
    out["variants"]["calm"]["btcusd"]["p"] = None
    out["variants"]["inv2"]["btcusd"]["p"] = 1.0
    del out["variants"]["front"]
    got = {c["id"]: c["result"] for c in grade_offline({"variants": out}, void)["claims"]}
    assert (
        got["V-wide-btcusd"] == "pass"
        and got["V-skew-ethusd"] == "fail"
        and got["V-front-btcusd"] == "no_data"
    )
    assert (got["D-wide-btcusd"], got["D-inv2-btcusd"], got["V-calm-btcusd"]) == ("pass", "pass", "pass")
    assert (got["D-calm-btcusd"], got["D-front-ethusd"]) == ("no_data", "no_data")
    # three equal values would make a band of no width: refused when the bands are written
    flat = [fake_part({PRIMARY: 0.0, "fill_ratio": 1.0}) for _ in range(3)]
    with pytest.raises(ValueError, match="in every part, no band can be set"):
        bands_from_parts(flat, fake_whole({PRIMARY: [0.0, 0.0], "fill_ratio": [1.0, 1.0]}))


# ---- the frozen files and the committed development replays -------------------------------------
PILOT = ROOT / "results/phase2-variants-pilot"
RESAMPLED = {"p", "p_holm", "reject", "ci95", "reps"}


def close(a: Any, b: Any, skip: frozenset[str] = frozenset()) -> bool:
    """Equal, floats to 1e-9 relative (sums may differ in the last bit between machines)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], skip) for k in a if k not in skip)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, skip) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and a == pytest.approx(b, rel=1e-9, abs=1e-12)
    return bool(a == b)


def test_the_frozen_bands_follow_from_the_committed_development_replays(tmp_path: Path) -> None:
    packed = sorted((PILOT / "replay").glob("*.jsonl.gz"))
    assert len(packed) == 12
    replays = []
    for f in packed:  # the session files as the replays wrote them, gzipped to stay small in git
        replays.append(tmp_path / f.name[: -len(".gz")])
        replays[-1].write_bytes(gzip.decompress(f.read_bytes()))
    whole = json.loads((PILOT / "all.json").read_text())
    assert close(json.loads(json.dumps(score_variants(replays))), whole)
    assert whole["part"] is None and whole["reps"] == 10_000 and whole["sessions"] == 12
    assert {i["mode"] for i in whole["inputs"]} == {"replay"} and len(
        {i["commit"] for i in whole["inputs"]}
    ) == 1
    assert all(i["from_us"] is None and i["until_us"] is None for i in whole["inputs"])
    parts = []
    for k in range(3):
        committed = json.loads((PILOT / f"part-{k}.json").read_text())
        got = json.loads(json.dumps(score_variants(replays, reps=100, part_of=(k, 3))))
        assert committed["part"] == [k, 3] and close(got, committed, frozenset(RESAMPLED))
        parts.append(committed)
    assert sum(p["blocks"] for p in parts) == whole["blocks"]
    assert sum(p["hours"] for p in parts) == pytest.approx(whole["hours"])

    def dump(obj: object) -> str:
        return json.dumps(obj, indent=1) + "\n"

    assert (ROOT / "prereg/phase2-variants-bands.json").read_text() == dump(bands_from_parts(parts, whole))
    assert (ROOT / "prereg/phase2-variants-void.json").read_text() == dump(void_bands())
    assert (ROOT / "prereg/phase2-variants-protocol.json").read_text() == dump(protocol_bands())
    # the development outputs are not the scored run, and the protocol claims say so
    proto = {c["id"]: c["result"] for c in grade_offline({"variants": whole}, protocol_bands())["claims"]}
    assert proto["H-held-out"] == "fail" and set(proto.values()) == {"pass", "fail"}
    assert whole["sensitivity"]["block_rounds"] == 24 and sum(i["records"] for i in whole["inputs"]) > 0
    # every band holds the three values it was made from
    claims = bands_from_parts(parts, whole)["claims"]
    assert len(claims) == 24
    for c in claims:
        _, v, pair, key = c["path"].split("/")
        assert all(c["lo"] <= p["variants"][v][pair][key] <= c["hi"] for p in parts), c["id"]
        # ... and the interval and the value on all the development data
        m = whole["variants"][v][pair]
        assert c["lo"] <= m["ci95"][key][0] <= m[key] <= m["ci95"][key][1] <= c["hi"], c["id"]


def test_the_prediction_text_is_written_from_the_development_outputs() -> None:
    spec = importlib.util.spec_from_file_location("variant_prereg", ROOT / "scripts/variant_prereg.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pushed = (ROOT / "prereg/phase2-variants.md").read_text()
    frozen = mod.text() + mod.addendum_1() + mod.addendum_2() + mod.addendum_3()
    assert pushed.startswith(frozen)  # later addenda may follow these bytes
    assert mod.addendum_2().startswith("\n## Addendum 2 (30 December 2026, ")
    assert mod.addendum_3().startswith("\n## Addendum 3 (30 December 2026, ")
    assert mod.addendum_1().startswith("\n## Addendum 1 (30 December 2026, ")
