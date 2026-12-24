"""Scorer: pooled ratios of sums, gaps against L3, session selection, killed sessions,
bootstrap intervals. Values are worked by hand in the comments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from market_maker import main
from market_maker.score import base_agent, bootstrap_agent, grade, load_session, resamples, score, select


def agent(
    notional: float, pnl: float, fills: int = 10, spread: float = 0.0, adv60: float = 0.0
) -> dict[str, Any]:
    return {
        "fills": fills,
        "notional_usd": notional,
        "pnl_prefee_usd": pnl,
        "spread_usd": spread,
        "adverse_usd": {"1": 0.0, "10": 0.0, "60": adv60},
        "inventory_usd": pnl - spread - adv60,
        "fees_usd": {"base": notional * 0.003, "top": 0.0},
        "identity_ok": True,
    }


def write_session(
    path: Path,
    agents: dict[str, dict[str, Any]],
    commit: str = "c1",
    started: float = 1000.0,
    wall_s: float = 3600.0,
    final: bool = True,
    torn: bool = False,
    checks: int = 4,
    match: float = 1.0,
    jaccard: float = 0.99,
    reorder: tuple[int, int, int] | None = (1000, 40, 0),
    refused: int = 0,
    off_grid: int = 0,
) -> Path:
    feed = {
        "wall_s": wall_s,
        "pairs": {
            "btcusd": {
                "sequencer": {"events": 1000, "ts_backwards": 5},
                "chain": {"checked": 500_000, "breaks": 1},
                "gaps": {"reconnect": 2},
                "book_checks": {"n": checks, "all_levels_qty_match": match, "min_order_id_jaccard": jaccard},
                "parse_errors": refused,
                "off_grid_delete_prices": off_grid,
            }
        },
    }
    if reorder is not None:
        feed["pairs"]["btcusd"]["reorder"] = dict(zip(("events", "moved", "late"), reorder, strict=True))  # type: ignore[index]
    lines = [
        {"kind": "header", "commit": commit, "started_unix": started},
        {
            "kind": "round",
            "round": 1,
            "feed": {**feed, "wall_s": wall_s / 2},
            "pairs": {"btcusd": {"agents": {}}},
        },
        {
            "kind": "final" if final else "round",
            "round": 2,
            "feed": feed,
            "pairs": {"btcusd": {"agents": agents}},
        },
    ]
    if final:
        lines.append({"kind": "end", "reason": "end"})
    text = "".join(json.dumps(x) + "\n" for x in lines)
    if torn:
        text += '{"kind": "round", "round": 3, "pai'
    path.write_text(text)
    return path


def test_pooled_metrics_and_gaps_are_ratios_of_sums(tmp_path: Path) -> None:
    s1 = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1), "naive/touch": agent(200, 2)})
    s2 = write_session(
        tmp_path / "b.jsonl", {"naive/l3": agent(300, -3), "naive/touch": agent(600, 0)}, started=2000
    )
    sessions = [load_session(s1), load_session(s2)]
    out = score([s for s in sessions if s is not None], reps=200)
    l3 = out["pairs"]["btcusd"]["naive/l3"]
    # (1 - 3) / (100 + 300) = -2/400 -> -50 bps; not the mean of per-session bps (+100, -100)
    assert l3["pnl_prefee_bps"] == -50.0
    assert l3["fills_per_hour"] == 10.0  # 20 fills over 2 hours
    assert abs(l3["fees_base_bps"] - 30.0) < 1e-9
    assert abs(l3["pnl_net_base_bps"] - (-80.0)) < 1e-9
    gap = out["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    assert gap["fill_ratio"] == 2.0  # 800 / 400
    assert gap["pnl_gap_bps"] == 100.0  # (2 - (-2)) / 400
    assert "vs_l3" not in l3
    assert out["sessions"] == 2 and out["hours"] == 2.0
    assert out["feed"]["btcusd"]["book_checks"] == 8 and out["feed"]["btcusd"]["ts_backwards_frac"] == 0.005
    fh = out["feed"]["btcusd"]
    assert (fh["chain_checked"], fh["chain_breaks"], fh["chain_breaks_per_million"]) == (1_000_000, 2, 2.0)
    assert fh["gaps"] == {"reconnect": 4}


def test_killed_session_uses_its_last_round_and_skips_a_torn_line(tmp_path: Path) -> None:
    p = write_session(tmp_path / "k.jsonl", {"naive/l3": agent(100, 1)}, final=False, torn=True)
    s = load_session(p)
    assert s is not None and not s.complete and s.end_reason is None
    assert s.agents["btcusd"]["naive/l3"]["notional_usd"] == 100
    empty = tmp_path / "e.jsonl"
    empty.write_text(json.dumps({"kind": "header"}) + "\n")
    assert load_session(empty) is None


def test_select_by_commit_window_and_length(tmp_path: Path) -> None:
    mk = lambda n, **kw: load_session(write_session(tmp_path / n, {"naive/l3": agent(1, 0)}, **kw))  # noqa: E731
    ss = [
        s
        for s in (
            mk("1", commit="a", started=10),
            mk("2", commit="b", started=20),
            mk("3", commit="a", started=30, wall_s=600),
            mk("4", commit="a", started=40),
        )
        if s
    ]
    assert [s.started_unix for s in select(ss, commit="a")] == [10, 30, 40]
    assert [s.started_unix for s in select(ss, commit="a", since_unix=20, until_unix=40)] == [30]
    assert [s.started_unix for s in select(ss, commit="a", min_hours=0.5)] == [10, 40]


def test_bootstrap_interval_contains_the_point_and_collapses_for_identical_sessions(tmp_path: Path) -> None:
    same = [load_session(write_session(tmp_path / f"s{i}", {"naive/l3": agent(100, 1)})) for i in range(5)]
    ss = [s for s in same if s]
    ci = bootstrap_agent(ss, "btcusd", "naive/l3", resamples(len(ss), 300))
    assert ci["pnl_prefee_bps"] == (100.0, 100.0)
    mixed = [
        load_session(write_session(tmp_path / f"m{i}", {"naive/l3": agent(100, i - 2)})) for i in range(5)
    ]
    mm = [s for s in mixed if s]
    lo, hi = bootstrap_agent(mm, "btcusd", "naive/l3", resamples(len(mm), 500))["pnl_prefee_bps"]
    assert lo is not None and hi is not None and lo < 0.0 < hi  # point estimate is 0 bps
    assert bootstrap_agent(mm[:1], "btcusd", "naive/l3", [])["pnl_prefee_bps"] == (None, None)
    assert resamples(5, 10) == resamples(5, 10)  # fixed seed


def test_score_cli(tmp_path: Path) -> None:
    a = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1)}, commit="x")
    b = write_session(tmp_path / "b.jsonl", {"naive/l3": agent(100, 1)}, commit="y")
    out = tmp_path / "score.json"
    assert main(["score", str(a), str(b), "--commit", "x", "--reps", "50", "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["sessions"] == 1 and got["commits"] == ["x"]


def test_grade_bands_pass_fail_and_no_data(tmp_path: Path) -> None:
    s1 = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1), "naive/touch": agent(200, 2)})
    s2 = write_session(tmp_path / "b.jsonl", {"naive/l3": agent(300, -3), "naive/touch": agent(600, 0)})
    out = score([s for s in (load_session(s1), load_session(s2)) if s], reps=50)
    bands = {
        "claims": [
            {
                "id": "c1",
                "pair": "btcusd",
                "agent": "naive/l3",
                "metric": "pnl_prefee_bps",
                "lo": -60,
                "hi": -40,
            },
            {"id": "c2", "pair": "btcusd", "agent": "naive/l3", "metric": "pnl_prefee_bps", "hi": -51},
            {
                "id": "c3",
                "pair": "btcusd",
                "agent": "naive/touch",
                "vs_l3": True,
                "metric": "fill_ratio",
                "lo": 2,
            },
            {"id": "c4", "pair": "btcusd", "agent": "as/l3", "metric": "pnl_prefee_bps", "lo": 0},
            {"id": "c5", "kind": "identity"},
            {"id": "c6", "kind": "feed", "pair": "btcusd", "metric": "all_levels_match_mean", "lo": 0.99},
        ]
    }
    g = grade(out, bands)
    got = {r["id"]: r["result"] for r in g["claims"]}
    assert got == {"c1": "pass", "c2": "fail", "c3": "pass", "c4": "no_data", "c5": "pass", "c6": "pass"}
    assert (g["passed"], g["failed"], g["no_data"], g["total"]) == (4, 1, 1, 6)


def test_fair_value_agent_is_compared_with_its_plain_mid_twin(tmp_path: Path) -> None:
    assert base_agent("as:micro/l3") == "as/l3" and base_agent("as:linear/l2_back") == "as/l2_back"
    assert base_agent("as/l3") is None and base_agent("naive/l3:queue-only") is None
    # session 1: twin 10 fills, -5 USD adverse on 1000; micro 8 fills, -2 USD on 800
    # session 2: twin 30 fills, -15 USD on 3000; micro 12 fills, -4 USD on 1200
    # session 3 ran the twin only (before the fair value existed): not part of the comparison
    files = [
        write_session(
            tmp_path / "a.jsonl",
            {"as/l3": agent(1000, 1, 10, adv60=-5), "as:micro/l3": agent(800, 2, 8, adv60=-2)},
        ),
        write_session(
            tmp_path / "b.jsonl",
            {"as/l3": agent(3000, -3, 30, adv60=-15), "as:micro/l3": agent(1200, 2, 12, adv60=-4)},
            started=2000,
        ),
        write_session(tmp_path / "c.jsonl", {"as/l3": agent(9000, 900, 90, adv60=-900)}, started=3000),
    ]
    sessions = [s for s in map(load_session, files) if s is not None]
    out = score(sessions, reps=400)
    po = out["pairs"]["btcusd"]
    assert "vs_base" not in po["as/l3"]
    vb = po["as:micro/l3"]["vs_base"]
    assert vb["base"] == "as/l3" and vb["sessions"] == 2
    # per fill: micro -6/20 = -0.30, twin -20/40 = -0.50 -> +0.20 USD per fill less lost
    assert abs(vb["adverse_60s_usd_per_fill_delta"] - 0.20) < 1e-12
    # bps: micro -6/2000 = -30 bps, twin -20/4000 = -50 bps -> +20
    assert abs(vb["adverse_60s_bps_delta"] - 20.0) < 1e-9
    # pnl: micro 4/2000 = 20 bps, twin -2/4000 = -5 bps -> +25
    assert abs(vb["pnl_prefee_bps_delta"] - 25.0) < 1e-9
    assert abs(vb["fill_ratio"] - 0.5) < 1e-12
    lo, hi = vb["ci95"]["adverse_60s_usd_per_fill_delta"]
    assert lo is not None and hi is not None and lo <= 0.20 <= hi
    bands = {
        "version": 1,
        "claims": [
            {
                "id": "f1",
                "pair": "btcusd",
                "agent": "as:micro/l3",
                "vs_base": True,
                "metric": "adverse_60s_usd_per_fill_delta",
                "lo": 0.1,
                "hi": 0.3,
            },
            {
                "id": "f2",
                "pair": "btcusd",
                "agent": "as:micro/l3",
                "vs_base": True,
                "metric": "adverse_60s_usd_per_fill_delta",
                "hi": 0.0,
            },
            {
                "id": "f3",
                "pair": "btcusd",
                "agent": "as:linear/l3",
                "vs_base": True,
                "metric": "adverse_60s_usd_per_fill_delta",
                "lo": 0.0,
            },
        ],
    }
    got = {r["id"]: r["result"] for r in grade(out, bands)["claims"]}
    assert got == {"f1": "pass", "f2": "fail", "f3": "no_data"}


def test_gap_uses_only_the_sessions_that_ran_both_agents(tmp_path: Path) -> None:
    # session 2 has no touch agent: its 300 of L3 notional is not part of the comparison
    s1 = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1), "naive/touch": agent(200, 2)})
    s2 = write_session(tmp_path / "b.jsonl", {"naive/l3": agent(300, -3)}, started=2000)
    out = score([s for s in (load_session(s1), load_session(s2)) if s], reps=50)
    gap = out["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    assert gap["fill_ratio"] == 2.0  # 200 / 100, not 200 / 400
    assert abs(gap["pnl_gap_bps"] - 100.0) < 1e-9  # (2 - 1) / 100
    assert out["pairs"]["btcusd"]["naive/touch"]["sessions"] == 1
    assert out["pairs"]["btcusd"]["naive/l3"]["sessions"] == 2


def test_each_markout_horizon_reads_its_own_sum(tmp_path: Path) -> None:
    a = agent(1000, 0)
    a["adverse_usd"] = {"1": -1.0, "10": -2.0, "60": -3.0}
    out = score(
        [s for s in [load_session(write_session(tmp_path / "a.jsonl", {"naive/l3": a}))] if s], reps=10
    )
    m = out["pairs"]["btcusd"]["naive/l3"]
    got = (m["adverse_1s_bps"], m["adverse_10s_bps"], m["adverse_60s_bps"])
    assert all(abs(g - w) < 1e-9 for g, w in zip(got, (-10.0, -20.0, -30.0), strict=True)), got


def test_interval_is_the_central_95_percent() -> None:
    import random

    from market_maker.score import _interval

    vals = [float(i) for i in range(1001)]
    random.Random(1).shuffle(vals)
    assert _interval(vals, 1001) == (25.0, 975.0)
    assert _interval([1.0] * 400, 1001) == (None, None)  # under half the replicates gave a value


def test_feed_health_pools_book_checks_and_keeps_the_worst_id_overlap(tmp_path: Path) -> None:
    files = [
        write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1)}, checks=4, match=1.0, jaccard=0.99),
        write_session(
            tmp_path / "b.jsonl",
            {"naive/l3": agent(100, 1)},
            started=2000,
            checks=12,
            match=0.5,
            jaccard=0.95,
        ),
        write_session(tmp_path / "c.jsonl", {"naive/l3": agent(100, 1)}, started=3000, jaccard=0.97),
    ]
    feed = score([s for s in map(load_session, files) if s], reps=10)["feed"]["btcusd"]
    assert feed["book_checks"] == 20 and feed["min_order_id_jaccard"] == 0.95
    assert abs(feed["all_levels_match_mean"] - (4 * 1.0 + 12 * 0.5 + 4 * 1.0) / 20) < 1e-12
    assert feed["chain_checked"] == 1_500_000 and feed["chain_breaks"] == 3
    assert abs(feed["chain_breaks_per_million"] - 2.0) < 1e-9


def test_feed_health_pools_event_order_and_refused_messages(tmp_path: Path) -> None:
    ag = {"naive/l3": agent(100, 1)}
    files = [
        write_session(tmp_path / "a.jsonl", ag, reorder=(1_000_000, 8_000, 2), refused=1, off_grid=1),
        write_session(
            tmp_path / "b.jsonl", ag, started=2000, reorder=(3_000_000, 12_000, 6), refused=2, off_grid=4
        ),
    ]
    out = score([s for s in map(load_session, files) if s], reps=10)
    feed = out["feed"]["btcusd"]
    assert abs(feed["reordered_frac"] - 20_000 / 4_000_000) < 1e-15
    assert feed["out_of_order"] == 8 and abs(feed["out_of_order_per_million"] - 2.0) < 1e-12
    assert (feed["parse_errors"], feed["off_grid_delete_prices"]) == (3, 5)
    g = grade(
        out,
        {
            "claims": [
                {
                    "id": "order",
                    "kind": "feed",
                    "pair": "btcusd",
                    "metric": "out_of_order_per_million",
                    "hi": 2.0,
                },
                {"id": "refused", "kind": "feed", "pair": "btcusd", "metric": "parse_errors", "hi": 2},
            ]
        },
    )
    assert [c["result"] for c in g["claims"]] == ["pass", "fail"]
    # a session written before the reorder buffer existed has no such record: no value, not 0
    old = write_session(tmp_path / "old.jsonl", ag, reorder=None)
    feed = score([s for s in [load_session(old)] if s], reps=10)["feed"]["btcusd"]
    assert feed["reordered_frac"] is None and feed["out_of_order_per_million"] is None
    assert feed["out_of_order"] == 0


def test_grade_bounds_are_inclusive_and_identity_reads_every_agent(tmp_path: Path) -> None:
    s1 = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1), "naive/touch": agent(200, 2)})
    out = score([s for s in [load_session(s1)] if s], reps=10)
    v = out["pairs"]["btcusd"]["naive/l3"]["pnl_prefee_bps"]
    assert abs(v - 100.0) < 1e-9
    claim = {"pair": "btcusd", "agent": "naive/l3", "metric": "pnl_prefee_bps"}
    bands = {
        "claims": [
            {"id": "at_hi", **claim, "hi": v},
            {"id": "at_lo", **claim, "lo": v},
            {"id": "above_hi", **claim, "hi": v - 1e-6},
            {"id": "below_lo", **claim, "lo": v + 1e-6},
            {"id": "identity", "kind": "identity"},
        ]
    }
    got = {r["id"]: r["result"] for r in grade(out, bands)["claims"]}
    assert got == {
        "at_hi": "pass",
        "at_lo": "pass",
        "above_hi": "fail",
        "below_lo": "fail",
        "identity": "pass",
    }
    # one agent whose attribution did not add up: the identity claim fails
    bad = agent(200, 2)
    bad["identity_ok"] = False
    s2 = write_session(tmp_path / "b.jsonl", {"naive/l3": agent(100, 1), "naive/touch": bad})
    out2 = score([s for s in [load_session(s2)] if s], reps=10)
    assert grade(out2, {"claims": [{"id": "identity", "kind": "identity"}]})["claims"][0]["result"] == "fail"
    assert out2["pairs"]["btcusd"]["naive/touch"]["identity_ok"] is False
    # no session at all: nothing was checked, so it is not a pass
    assert (
        grade(score([], reps=10), {"claims": [{"id": "identity", "kind": "identity"}]})["claims"][0]["result"]
        == "fail"
    )
