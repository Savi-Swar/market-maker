"""Scorer: pooled ratios of sums, gaps against L3, session selection, killed sessions,
bootstrap intervals. Values are worked by hand in the comments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from market_maker import main
from market_maker.score import (
    DELTA_KEYS,
    _interval,
    base_agent,
    bootstrap_agent,
    check_bands,
    grade,
    load_report,
    load_session,
    resamples,
    score,
    select,
)


def agent(
    notional: float, pnl: float, fills: int = 10, spread: float = 0.0, adv60: float = 0.0
) -> dict[str, Any]:
    return {
        "fills": fills,
        "notional_usd": notional,
        "pnl_prefee_usd": pnl,
        "spread_usd": spread,
        "adverse_usd": {"1": 0.5 * adv60, "10": 0.8 * adv60, "60": adv60},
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
    end: str = "end",
    mode: str | None = "live",
) -> Path:
    feed = {
        "wall_s": wall_s,
        "pairs": {
            "btcusd": {
                "sequencer": {"events": 1000, "ts_backwards": 5},
                "chain": {"checked": 500_000, "breaks": 1, "unchecked": 3},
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
        {"kind": "header", "commit": commit, "started_unix": started, **({"mode": mode} if mode else {})},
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
        lines.append({"kind": "end", "reason": end})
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


def test_each_component_is_compared_with_l3_in_bps_of_each_agents_own_notional(tmp_path: Path) -> None:
    """vs_l3 deltas by hand. touch: notional 1000, spread 4, adverse 1/10/60 s -2/-3/-5,
    inventory -1 (pnl -2), 20 fills; L3: notional 200, spread 2, adverse -1/-1.6/-2 (agent()
    makes 1 s and 10 s half and 0.8 of the 60 s markout), inventory 1 (pnl 1), 4 fills."""
    touch = agent(1000, -2, 20, 4.0, -5.0)
    touch["adverse_usd"] = {"1": -2.0, "10": -3.0, "60": -5.0}
    f = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(200, 1, 4, 2.0, -2.0), "naive/touch": touch})
    s = load_session(f)
    assert s is not None
    g = score([s], reps=10)["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    want = {
        "spread_bps_delta": 40.0 - 100.0,  # 4/1000 against 2/200
        "adverse_1s_bps_delta": -20.0 - (-50.0),  # -2/1000 against -1/200
        "adverse_10s_bps_delta": -30.0 - (-80.0),  # -3/1000 against -1.6/200
        "adverse_60s_bps_delta": -50.0 - (-100.0),
        "inventory_bps_delta": -10.0 - 50.0,  # -1/1000 against 1/200
        "pnl_prefee_bps_delta": -20.0 - 50.0,
        "adverse_60s_usd_per_fill_delta": -5.0 / 20 - (-2.0 / 4),
        "fill_ratio": 5.0,
        "pnl_gap_bps": 1e4 * (-2 - 1) / 200,
    }
    for k, v in want.items():
        assert g[k] == pytest.approx(v, rel=1e-12, abs=1e-12), k
    assert (g["ref"], g["sessions"]) == ("naive/l3", 1)
    # one session: no interval
    assert all(v == (None, None) for v in g["ci95"].values())
    # a model that never traded has no bps deltas (nothing to divide by) and a fill ratio of 0
    quiet = write_session(tmp_path / "b.jsonl", {"naive/l3": agent(200, 1), "naive/touch": agent(0, 0, 0)})
    q = load_session(quiet)
    assert q is not None
    gq = score([q], reps=10)["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    assert gq["adverse_60s_bps_delta"] is None and gq["adverse_60s_usd_per_fill_delta"] is None
    assert gq["fill_ratio"] == 0.0


def test_a_reference_that_ran_but_never_traded_gives_no_gap(tmp_path: Path) -> None:
    """L3 ran (so the session is paired) but filled nothing, while touch traded: there is no
    L3 notional to divide by, so the ratio, the gap and every delta are missing, not 0."""
    f = write_session(
        tmp_path / "a.jsonl", {"naive/l3": agent(0, 0, 0), "naive/touch": agent(500, 2, 5, 1.0, -1.0)}
    )
    s = load_session(f)
    assert s is not None
    g = score([s], reps=10)["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    assert g["sessions"] == 1
    for k in DELTA_KEYS:
        assert g[k] is None, k


def test_intervals_drop_replicates_with_no_paired_session(tmp_path: Path) -> None:
    """Two of five sessions ran both agents, so about 8% of replicates hold neither of them.
    Such a replicate has no ratio and no delta; it is left out of the interval, not counted
    as 0. Checked against a recomputation from the shared resamples."""
    spec = [
        {"naive/l3": agent(100, 1, 10, 0.5, -0.2), "naive/touch": agent(150, 2, 12, 1.5, -0.4)},
        {"naive/l3": agent(200, 1, 10, 0.5, -0.2), "naive/touch": agent(500, -3, 30, 6.0, -5.0)},
        {"naive/l3": agent(300, 0.5, 12, 0.7, -0.1)},
        {"naive/touch": agent(900, 4, 70, 3.0, -4.0)},
        {"naive/l3": agent(50, 0.1, 3, 0.1, -0.1)},
    ]
    files = [write_session(tmp_path / f"s{i}.jsonl", ag, started=100.0 + i) for i, ag in enumerate(spec)]
    ss = [x for x in map(load_session, files) if x]
    reps = 400
    idx = resamples(len(ss), reps)
    paired = [i for i in range(len(ss)) if {"naive/l3", "naive/touch"} <= set(ss[i].agents["btcusd"])]
    assert paired == [0, 1]
    empty = sum(1 for sample in idx if not set(sample) & set(paired))
    assert empty > 0.025 * reps  # enough that counting them as 0 would move the lower end
    g = score(ss, reps=reps)["pairs"]["btcusd"]["naive/touch"]["vs_l3"]

    def sums(sample: list[int], name: str, field: str) -> float:
        return sum(float(ss[i].agents["btcusd"][name][field]) for i in sample if i in paired)

    def fill_ratio(sample: list[int]) -> float | None:
        rn = sums(sample, "naive/l3", "notional_usd")
        return sums(sample, "naive/touch", "notional_usd") / rn if rn > 0 else None

    def spread_delta(sample: list[int]) -> float | None:
        n, rn = sums(sample, "naive/touch", "notional_usd"), sums(sample, "naive/l3", "notional_usd")
        if n <= 0 or rn <= 0:
            return None
        return 1e4 * (
            sums(sample, "naive/touch", "spread_usd") / n - sums(sample, "naive/l3", "spread_usd") / rn
        )

    for key, fn in (("fill_ratio", fill_ratio), ("spread_bps_delta", spread_delta)):
        vals = sorted(v for v in (fn(sample) for sample in idx) if v is not None)
        assert len(vals) == reps - empty, key
        want = (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])
        assert tuple(g["ci95"][key]) == pytest.approx(want, rel=1e-12), key
        assert want[0] > 0, key  # every paired replicate is positive here; a 0 would show


def test_killed_session_uses_its_last_round_and_skips_a_torn_line(tmp_path: Path) -> None:
    p = write_session(tmp_path / "k.jsonl", {"naive/l3": agent(100, 1)}, final=False, torn=True)
    s = load_session(p)
    assert s is not None and not s.complete and s.end_reason is None
    assert s.agents["btcusd"]["naive/l3"]["notional_usd"] == 100
    empty = tmp_path / "e.jsonl"
    empty.write_text(json.dumps({"kind": "header"}) + "\n")
    assert load_session(empty) is None


def test_nothing_after_a_bad_line_is_read(tmp_path: Path) -> None:
    """A torn line in the middle means the file was not written in one piece: what follows
    it, a final line included, does not make the session complete."""
    whole = write_session(tmp_path / "w.jsonl", {"naive/l3": agent(100, 1)}, wall_s=3600)
    lines = whole.read_text().splitlines()
    assert [json.loads(x)["kind"] for x in lines] == ["header", "round", "final", "end"]
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join([lines[0], lines[1], '{"kind": "round", "rou', *lines[2:]]) + "\n")
    s = load_session(p)
    assert s is not None and not s.complete and s.end_reason is None
    assert s.hours == 0.5  # the round before the bad line, not the final line after it
    ok = load_session(whole)
    assert ok is not None and ok.complete and ok.hours == 1.0


def test_a_line_ends_at_a_newline_only(tmp_path: Path) -> None:
    """JSON may carry U+2028 inside a string. Python's ``splitlines`` would cut the line
    there and the file would read as torn at its header."""
    p = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1)})
    text = p.read_text()
    assert text.count('{"kind": "header", ') == 1
    p.write_text(text.replace('{"kind": "header", ', '{"kind": "header", "host": "a\u2028b", '))
    assert "\u2028" in p.read_text()
    s = load_session(p)
    assert s is not None and s.complete and s.header["host"] == "a\u2028b"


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
        # session 4 ran both and neither traded: it is a session of the comparison and adds nothing
        write_session(
            tmp_path / "d.jsonl",
            {"as/l3": agent(0, 0, 0, adv60=0), "as:micro/l3": agent(0, 0, 0, adv60=0)},
            started=4000,
        ),
    ]
    sessions = [s for s in map(load_session, files) if s is not None]
    out = score(sessions, reps=400)
    po = out["pairs"]["btcusd"]
    assert "vs_base" not in po["as/l3"]
    vb = po["as:micro/l3"]["vs_base"]
    assert vb["base"] == "as/l3" and vb["sessions"] == 3  # the sessions that ran both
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
    assert feed["chain_unchecked"] == 9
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
    ident = {"claims": [{"id": "identity", "kind": "identity"}]}
    # no session at all, or sessions with no agent: nothing was checked, so it is not a pass
    assert grade(score([], reps=10), ident)["claims"][0]["result"] == "no_data"
    s3 = write_session(tmp_path / "c.jsonl", {})
    out3 = score([s for s in [load_session(s3)] if s], reps=10)
    assert out3["sessions"] == 1 and grade(out3, ident)["claims"][0]["result"] == "no_data"
    # an agent block that does not say its identity held counts as one that did not
    silent = {"sessions": 1, "pairs": {"btcusd": {"naive/l3": {"identity_ok": True}, "naive/touch": {}}}}
    assert grade(silent, ident)["claims"][0]["result"] == "fail"
    # two sessions, the identity broken in one: the pooled flag is false
    s4 = write_session(
        tmp_path / "d.jsonl", {"naive/l3": agent(100, 1), "naive/touch": agent(200, 2)}, started=5
    )
    out4 = score([s for s in (load_session(s4), load_session(s2)) if s], reps=10)
    assert out4["pairs"]["btcusd"]["naive/touch"]["identity_ok"] is False
    assert out4["pairs"]["btcusd"]["naive/l3"]["identity_ok"] is True


CLAIM = {"pair": "btcusd", "agent": "naive/l3", "metric": "pnl_prefee_bps"}


@pytest.mark.parametrize(
    ("claims", "why"),
    [
        (None, "no claims"),
        ([], "no claims"),
        ([{**CLAIM, "hi": 1}], "without an id"),
        ([{"id": "", **CLAIM, "hi": 1}], "without an id"),
        ([{"id": "a", **CLAIM, "pair": "", "hi": 1}], "missing"),
        ([{"id": "a", **CLAIM, "agent": "", "hi": 1}], "missing"),
        ([{"id": "a", **CLAIM, "metric": "", "hi": 1}], "missing"),
        ([{"id": "a", **CLAIM, "hi": 1}, {"id": "a", **CLAIM, "lo": 0}], "used twice"),
        ([{"id": "a", **CLAIM}], "no bound"),
        ([{"id": "a", **CLAIM, "lo": None, "hi": None}], "no bound"),
        ([{"id": "a", **CLAIM, "low": 0, "high": 1}], "unknown keys"),
        ([{"id": "a", **CLAIM, "hi": 1, "low": 0}], "unknown keys"),
        ([{"id": "a", "kind": "feeds", "pair": "btcusd", "metric": "chain_breaks", "hi": 1}], "unknown kind"),
        (
            [{"id": "a", "kind": "feed", "pair": "btcusd", "agent": "naive/l3", "metric": "x", "hi": 1}],
            "unknown keys",
        ),
        ([{"id": "a", "kind": "identity", "hi": 1}], "unknown keys"),
        ([{"id": "a", "pair": "btcusd", "metric": "pnl_prefee_bps", "hi": 1}], "missing"),
        ([{"id": "a", "kind": "feed", "pair": "btcusd", "hi": 1}], "missing"),
        ([{"id": "a", **CLAIM, "hi": "1"}], "not a number"),
        ([{"id": "a", **CLAIM, "lo": True}], "not a number"),
        ([{"id": "a", **CLAIM, "lo": 2, "hi": 1}], "lo is above hi"),
        ([{"id": "a", **CLAIM, "vs_l3": "yes", "hi": 1}], "vs_l3"),
        ([{"id": "a", **CLAIM, "vs_base": 1, "hi": 1}], "vs_base"),
        ([{"id": "a", **CLAIM, "vs_base": True, "vs_l3": True, "hi": 1}], "two different comparisons"),
    ],
)
def test_grader_refuses_a_bands_file_it_would_not_read_as_written(claims: Any, why: str) -> None:
    bands = {"version": 1} if claims is None else {"version": 1, "claims": claims}
    with pytest.raises(ValueError, match=why):
        check_bands(bands)
    with pytest.raises(ValueError, match=why):  # and the grader checks before it grades
        grade({"sessions": 1, "pairs": {"btcusd": {"naive/l3": {"pnl_prefee_bps": 0.5}}}}, bands)


def test_a_well_formed_bands_file_is_accepted() -> None:
    check_bands(
        {
            "version": 3,
            "claims": [
                {"id": "a", **CLAIM, "lo": 1, "hi": 1, "note": "equal bounds are a point claim"},
                {"id": "b", **CLAIM, "vs_l3": False, "hi": 0.5},
                {"id": "e", **CLAIM, "vs_base": True, "vs_l3": False, "lo": 0},
                {"id": "c", "kind": "feed", "pair": "btcusd", "metric": "chain_breaks", "hi": 0},
                {"id": "d", "kind": "identity", "note": "x"},
            ],
        }
    )


def _five(tmp_path: Path) -> list[Any]:
    """Five sessions with different numbers; touch did not run in the third, and the fourth
    ran touch without its L3 reference (with a notional far above the others)."""
    spec = [
        ({"naive/l3": agent(100, 1, 10, 0.5, -0.2), "naive/touch": agent(250, 3, 30, 1.5, -0.7)}, 3600),
        ({"naive/l3": agent(300, -2, 25, 1.0, -1.5), "naive/touch": agent(500, -5, 60, 2.0, -3.0)}, 7200),
        ({"naive/l3": agent(150, 0.5, 12, 0.7, -0.1)}, 1800),
        ({"naive/touch": agent(9000, 40, 700, 30.0, -4.0)}, 5400),
        ({"naive/l3": agent(220, 2.5, 21, 1.1, -0.4), "naive/touch": agent(330, 1, 44, 2.5, -2.0)}, 9000),
    ]
    files = [
        write_session(tmp_path / f"s{i}.jsonl", ag, started=100.0 + i, wall_s=w)
        for i, (ag, w) in enumerate(spec)
    ]
    return [s for s in map(load_session, files) if s]


def test_gap_interval_is_the_interval_of_the_gap(tmp_path: Path) -> None:
    out = score(_five(tmp_path), reps=400)
    gap = out["pairs"]["btcusd"]["naive/touch"]["vs_l3"]
    # sessions with both: 250/100, 500/300, 330/220 -> 1080 / 620
    assert abs(gap["fill_ratio"] - 1080 / 620) < 1e-12
    lo, hi = gap["ci95"]["fill_ratio"]
    # any resample of those sessions gives a ratio between 1.5 (330/220) and 2.5 (250/100); the
    # session without the reference (notional 9000) must not enter the interval either
    assert 1.5 <= lo <= gap["fill_ratio"] <= hi <= 2.5


def test_bootstrap_intervals_match_an_independent_recomputation(tmp_path: Path) -> None:
    ss = _five(tmp_path)
    reps = 300
    idx = resamples(len(ss), reps)
    assert len(idx) == reps and all(len(sample) == len(ss) for sample in idx)
    assert {i for sample in idx for i in sample} == set(range(len(ss)))
    out = score(ss, reps=reps)["pairs"]["btcusd"]["naive/touch"]

    def tot(sample: list[int], name: str, field: str, need_ref: bool = False) -> float:
        t = 0.0
        for i in sample:
            ag = ss[i].agents["btcusd"]
            if "naive/touch" not in ag or (need_ref and "naive/l3" not in ag) or name not in ag:
                continue
            t += ss[i].hours if field == "hours" else float(ag[name][field])
        return t

    def adv(sample: list[int]) -> float:
        return sum(
            float(ss[i].agents["btcusd"]["naive/touch"]["adverse_usd"]["60"])
            for i in sample
            if "naive/touch" in ss[i].agents["btcusd"]
        )

    def ratio(num: float, den: float, scale: float = 1.0) -> float | None:
        return scale * num / den if den > 0 else None

    T = "naive/touch"
    stats = {
        "pnl_prefee_bps": lambda s: ratio(tot(s, T, "pnl_prefee_usd"), tot(s, T, "notional_usd"), 1e4),
        "spread_bps": lambda s: ratio(tot(s, T, "spread_usd"), tot(s, T, "notional_usd"), 1e4),
        "adverse_60s_bps": lambda s: ratio(adv(s), tot(s, T, "notional_usd"), 1e4),
        "inventory_bps": lambda s: ratio(tot(s, T, "inventory_usd"), tot(s, T, "notional_usd"), 1e4),
        "fills_per_hour": lambda s: ratio(tot(s, T, "fills"), tot(s, T, "hours")),
        "fill_ratio": lambda s: ratio(
            tot(s, T, "notional_usd", True), tot(s, "naive/l3", "notional_usd", True)
        ),
        "pnl_gap_bps": lambda s: ratio(
            tot(s, T, "pnl_prefee_usd", True) - tot(s, "naive/l3", "pnl_prefee_usd", True),
            tot(s, "naive/l3", "notional_usd", True),
            1e4,
        ),
    }
    R = "naive/l3"

    def adv_h(sample: list[int], name: str, h: str) -> float:
        return sum(
            float(ss[i].agents["btcusd"][name]["adverse_usd"][h])
            for i in sample
            if T in ss[i].agents["btcusd"] and R in ss[i].agents["btcusd"]
        )

    def delta(field: str | None, h: str | None = None) -> Any:
        """Model minus L3, each in bps of its own notional, over sessions that ran both."""

        def fn(s: list[int]) -> float | None:
            n, rn = tot(s, T, "notional_usd", True), tot(s, R, "notional_usd", True)
            if n <= 0 or rn <= 0:
                return None
            if field is None:
                assert h is not None
                return 1e4 * (adv_h(s, T, h) / n - adv_h(s, R, h) / rn)
            return 1e4 * (tot(s, T, field, True) / n - tot(s, R, field, True) / rn)

        return fn

    def per_fill(s: list[int]) -> float | None:
        f, rf = tot(s, T, "fills", True), tot(s, R, "fills", True)
        if f <= 0 or rf <= 0:
            return None
        return adv_h(s, T, "60") / f - adv_h(s, R, "60") / rf

    gap_stats = {
        "fill_ratio": stats.pop("fill_ratio"),
        "pnl_gap_bps": stats.pop("pnl_gap_bps"),
        "spread_bps_delta": delta("spread_usd"),
        "adverse_1s_bps_delta": delta(None, "1"),
        "adverse_10s_bps_delta": delta(None, "10"),
        "adverse_60s_bps_delta": delta(None, "60"),
        "inventory_bps_delta": delta("inventory_usd"),
        "pnl_prefee_bps_delta": delta("pnl_prefee_usd"),
        "adverse_60s_usd_per_fill_delta": per_fill,
    }
    assert sorted(out["vs_l3"]["ci95"]) == sorted(gap_stats)
    for key, fn in gap_stats.items():
        assert out["vs_l3"][key] == pytest.approx(fn(list(range(len(ss)))), rel=1e-12), key
    assert out["vs_l3"]["sessions"] == 3 and out["vs_l3"]["ref"] == R
    seen = 0
    for key, fn in [*stats.items(), *gap_stats.items()]:
        vals = sorted(v for v in (fn(sample) for sample in idx) if v is not None)
        assert reps // 2 <= len(vals)  # some resamples have no touch session at all, most do
        want = (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])
        got = out["vs_l3"]["ci95"][key] if key in gap_stats else out["ci95"][key]
        assert got[0] == pytest.approx(want[0], rel=1e-12, abs=1e-12), key
        assert got[1] == pytest.approx(want[1], rel=1e-12, abs=1e-12), key
        assert want[0] < want[1], key  # the sessions differ, so every interval has width
        seen += 1
    assert seen == 14
    # every statistic is its own: no two intervals coincide
    all_ci = [tuple(out["ci95"][k]) for k in out["ci95"]] + [
        tuple(out["vs_l3"]["ci95"][k]) for k in out["vs_l3"]["ci95"]
    ]
    assert len(set(all_ci)) == 14


def test_interval_needs_half_the_replicates_not_all() -> None:
    assert _interval([1.0] * 499, 1001) == (None, None)
    assert _interval([1.0] * 500, 1001) == (1.0, 1.0)
    assert _interval([float(i) for i in range(600)], 1001) == (14.0, 584.0)


def test_select_bounds_and_order(tmp_path: Path) -> None:
    mk = lambda n, **kw: load_session(write_session(tmp_path / n, {"naive/l3": agent(1, 0)}, **kw))  # noqa: E731
    ss = [
        s
        for s in (
            mk("4", started=40),
            mk("2", started=20),
            mk("3", started=30, wall_s=600),
            mk("1", started=10),
        )
        if s
    ]
    assert [s.started_unix for s in select(ss)] == [10, 20, 30, 40]  # by start time, whatever the input order
    assert [s.started_unix for s in select(ss, since_unix=30)] == [30, 40]  # since is inclusive
    assert [s.started_unix for s in select(ss, until_unix=30)] == [10, 20]  # until is exclusive
    assert [s.started_unix for s in select(ss, min_hours=600 / 3600)] == [
        10,
        20,
        30,
        40,
    ]  # a session of exactly the minimum counts
    assert [s.started_unix for s in select(ss, min_hours=600 / 3600 + 1e-9)] == [10, 20, 40]


def test_agent_hours_and_complete_count(tmp_path: Path) -> None:
    files = [
        write_session(
            tmp_path / "a.jsonl",
            {"naive/l3": agent(100, 1, 10), "naive/touch": agent(100, 1, 30)},
            started=1,
            wall_s=3600,
        ),
        write_session(tmp_path / "b.jsonl", {"naive/l3": agent(100, 1, 10)}, started=2, wall_s=7200),
        write_session(
            tmp_path / "c.jsonl", {"naive/l3": agent(100, 1, 10)}, started=3, wall_s=1800, final=False
        ),
        write_session(
            tmp_path / "d.jsonl", {"naive/l3": agent(100, 1, 10)}, started=4, wall_s=1800, end="error"
        ),
        write_session(
            tmp_path / "e.jsonl", {"naive/l3": agent(100, 1, 10)}, started=5, wall_s=1800, end="interrupted"
        ),
    ]
    ss = [s for s in map(load_session, files) if s]
    assert [s.complete for s in ss] == [True, True, False, False, False]
    assert [s.end_reason for s in ss] == ["end", "end", None, "error", "interrupted"]
    out = score(ss, reps=10)
    assert (out["sessions"], out["complete_sessions"]) == (5, 2)
    touch, l3 = out["pairs"]["btcusd"]["naive/touch"], out["pairs"]["btcusd"]["naive/l3"]
    # touch ran in the first session only: its hours are that session's, not all 4.5
    assert (touch["sessions"], touch["hours"], touch["fills_per_hour"]) == (1, 1.0, 30.0)
    assert (l3["sessions"], l3["hours"]) == (5, 4.5) and abs(l3["fills_per_hour"] - 50 / 4.5) < 1e-12
    assert [(i["file"], i["complete"], i["end_reason"]) for i in out["inputs"]][2:4] == [
        ("c.jsonl", False, None),
        ("d.jsonl", False, "error"),
    ]
    assert out["inputs"][0]["sha256"] == hashlib.sha256(files[0].read_bytes()).hexdigest()
    assert out["inputs"][0]["started_unix"] == 1 and out["inputs"][1]["hours"] == 2.0
    # an end line with no final line before it (the last round is all that was written): not complete
    cut = tmp_path / "f.jsonl"
    cut.write_text(files[2].read_text() + json.dumps({"kind": "end", "reason": "end"}) + "\n")
    f = load_session(cut)
    assert f is not None and f.end_reason == "end" and not f.complete


def test_the_same_session_is_counted_once_and_a_second_file_for_it_is_refused(tmp_path: Path) -> None:
    ag = {"naive/l3": agent(100, 1)}
    a = write_session(tmp_path / "a.jsonl", ag, started=1)
    b = write_session(tmp_path / "b.jsonl", ag, started=2)
    copy = tmp_path / "copy-of-a.jsonl"
    copy.write_bytes(a.read_bytes())
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    ss, counts = load_report([a, b, a, copy, empty])
    assert [Path(s.path).name for s in ss] == ["a.jsonl", "b.jsonl"]
    assert counts == {"files": 5, "unscorable": 1, "duplicates": 2}
    # the same session (commit and start) in a file with other contents: which one is it?
    other = write_session(tmp_path / "a2.jsonl", {"naive/l3": agent(999, 9)}, started=1)
    with pytest.raises(ValueError, match="two files for the session"):
        load_report([a, other])
    # same start under another commit is another session
    c = write_session(tmp_path / "c.jsonl", ag, started=1, commit="c2")
    assert len(load_report([a, c])[0]) == 2
    # two sessions in one file: refused, the first would be lost
    two = tmp_path / "two.jsonl"
    two.write_bytes(a.read_bytes() + b.read_bytes())
    with pytest.raises(ValueError, match="two sessions in one file"):
        load_session(two)


def test_score_cli_uses_every_argument_and_says_what_it_scored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ag = lambda pnl: {"naive/l3": agent(100, pnl)}  # noqa: E731
    files = [
        write_session(tmp_path / "s1.jsonl", ag(1), started=100, wall_s=3600),
        write_session(tmp_path / "s2.jsonl", ag(2), started=200, wall_s=3600),
        write_session(tmp_path / "s3.jsonl", ag(4), started=300, wall_s=600),
        write_session(tmp_path / "s4.jsonl", ag(8), started=400, wall_s=3600),
    ]
    paths = [str(f) for f in files]
    out = tmp_path / "score.json"

    def run(*args: str) -> dict[str, Any]:
        assert main(["score", *paths, "--out", str(out), *args]) == 0
        return dict(json.loads(out.read_text()))

    starts = lambda o: [i["started_unix"] for i in o["inputs"]]  # noqa: E731
    assert starts(run()) == [100, 200, 300, 400]
    assert starts(run("--since-unix", "200")) == [200, 300, 400]
    assert starts(run("--until-unix", "300")) == [100, 200]
    assert starts(run("--min-hours", "0.5")) == [100, 200, 400]
    got = run("--since-unix", "100", "--until-unix", "7300", "--min-hours", "0.5", "--reps", "7")
    assert got["selection"] == {
        "commit": None,
        "since_unix": 100.0,
        "until_unix": 7300.0,
        "min_hours": 0.5,
        "mode": "live",
        "reps": 7,
        "files": 4,
        "unscorable": 0,
        "duplicates": 0,
        "not_selected": 1,
        "coverage_frac": 3.0 / 2.0,  # three one-hour sessions in a two-hour window
    }
    assert run()["selection"]["coverage_frac"] is None  # no window given, no coverage
    # --reps reaches the bootstrap
    ss = [s for s in map(load_session, files) if s]
    ci7 = score(ss, reps=7)["pairs"]["btcusd"]["naive/l3"]["ci95"]["pnl_prefee_bps"]
    ci900 = score(ss, reps=900)["pairs"]["btcusd"]["naive/l3"]["ci95"]["pnl_prefee_bps"]
    assert ci7 != ci900
    assert run("--reps", "7")["pairs"]["btcusd"]["naive/l3"]["ci95"]["pnl_prefee_bps"] == list(ci7)
    assert run("--reps", "900")["pairs"]["btcusd"]["naive/l3"]["ci95"]["pnl_prefee_bps"] == list(ci900)
    # --bands: graded, and the output names the bands file it used and its pin
    (tmp_path / "prereg").mkdir()
    bands = tmp_path / "prereg" / "bands.json"
    bands.write_text(
        json.dumps(
            {"version": "v7", "claims": [{"id": "c", **CLAIM, "hi": 0}, {"id": "i", "kind": "identity"}]}
        )
    )
    pin(bands)
    assert "grade" not in run()
    capsys.readouterr()
    g = run("--bands", str(bands))["grade"]
    assert (g["passed"], g["failed"], g["no_data"], g["total"]) == (1, 1, 0, 2)  # a failed band is rc 0
    assert g["bands"] == {
        "file": "bands.json",
        "bytes": len(bands.read_bytes()),
        "sha256": hashlib.sha256(bands.read_bytes()).hexdigest(),
        "version": "v7",
        "pinned": "prereg/bands.json",
    }
    assert "graded: 1 pass, 1 fail, 0 no data" in capsys.readouterr().err
    # nothing selected is an error, and no output file is written
    out.unlink()
    assert main(["score", *paths, "--out", str(out), "--commit", "nope"]) == 2
    assert not out.exists() and "no session selected" in capsys.readouterr().err


def pin(path: Path, manifest: Path | None = None) -> None:
    """Add a manifest line (path, bytes, sha256) for the file as it is now."""
    raw = path.read_bytes()
    m = manifest or path.parent / "frozen-manifest.tsv"
    line = f"{path.parent.name}/{path.name}\t{len(raw)}\t{hashlib.sha256(raw).hexdigest()}\n"
    m.write_text((m.read_text() if m.exists() else "# path\tbytes\tsha256\n") + line)


def test_the_grader_refuses_a_bands_file_that_is_not_its_pinned_version(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sess = str(write_session(tmp_path / "s.jsonl", {"naive/l3": agent(100, 1)}, started=100))
    out = tmp_path / "score.json"
    d = tmp_path / "prereg"
    d.mkdir()
    bands = d / "b.json"
    text = json.dumps({"version": "v1", "claims": [{"id": "c", **CLAIM, "lo": -100, "hi": 100}]}, indent=1)
    bands.write_text(text)

    def run(*args: str) -> int:
        if out.exists():
            out.unlink()
        rc = main(["score", sess, "--out", str(out), "--bands", str(bands), "--reps", "5", *args])
        assert (rc == 0) == out.exists()  # a refusal writes no output
        return rc

    def refused(why: str) -> None:
        capsys.readouterr()
        assert run() == 2
        err = capsys.readouterr().err
        assert "refused to grade" in err and why in err, err

    refused("no frozen-manifest.tsv beside it")
    (d / "frozen-manifest.tsv").write_text("# nothing pinned\nprereg/other.json\t3\tabc\n")
    refused("prereg/b.json: not in frozen-manifest.tsv")
    pin(bands)
    assert run() == 0  # the pinned file grades
    g = json.loads(out.read_text())["grade"]
    assert g["passed"] == 1 and g["bands"]["pinned"] == "prereg/b.json"
    # a widened band, same length: refused on the hash
    widened = text.replace('"hi": 100', '"hi": 900')
    assert widened != text and len(widened) == len(text)
    bands.write_text(widened)
    refused("sha256 differs from its pinned version")
    # a truncated file and a longer one: refused on the length
    bands.write_text(text[:-1])
    refused(f"{len(text) - 1} bytes, but its longest pinned version is {len(text)}")
    bands.write_text(text + " ")
    refused(f"{len(text) + 1} bytes, but its longest pinned version is {len(text)}")
    # a second pushed version (an addendum) is graded only as the longest pin; the first is refused
    bands.write_text(text)
    longer = text + "\n"
    bands.write_text(longer)
    pin(bands)
    assert run() == 0
    bands.write_text(text)
    refused(f"{len(text)} bytes, but its longest pinned version is {len(longer)}")
    # a rewrite with its own new manifest line: the earlier pin no longer holds, refused
    rewritten = longer.replace('"hi": 100', '"hi": 900') + "\n"
    bands.write_text(rewritten)
    pin(bands)
    refused(f"its first {len(text)} bytes are not its pinned version")
    bands.write_text(longer)
    refused(f"{len(longer)} bytes, but its longest pinned version is {len(rewritten)}")
    # the manifest beside the file is the one read: a pin in another directory does not count
    other = tmp_path / "elsewhere"
    other.mkdir()
    loose = other / "b.json"
    loose.write_text(text)
    pin(bands, manifest=other / "frozen-manifest.tsv")  # a line for prereg/b.json, not elsewhere/b.json
    bands = loose
    refused("elsewhere/b.json: not in frozen-manifest.tsv")
    # a malformed manifest line is an error, not a skip
    (other / "frozen-manifest.tsv").write_text("elsewhere/b.json 12 abc\n")
    refused("malformed line")
    # --draft-bands grades an unpinned file and says it was not pinned
    capsys.readouterr()
    assert run("--draft-bands") == 0
    assert json.loads(out.read_text())["grade"]["bands"]["pinned"] is None


def test_a_claim_on_something_that_is_not_a_number_names_the_claim(tmp_path: Path) -> None:
    ss = [load_session(write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1)}))]
    out = score([s for s in ss if s], reps=10)
    assert isinstance(out["pairs"]["btcusd"]["naive/l3"]["ci95"], dict)
    assert isinstance(out["feed"]["btcusd"]["gaps"], dict)
    for claim, what in (
        ({"id": "block", "pair": "btcusd", "agent": "naive/l3", "metric": "ci95", "hi": 1}, "block: ci95"),
        (
            {"id": "flag", "pair": "btcusd", "agent": "naive/l3", "metric": "identity_ok", "hi": 1},
            "flag: identity_ok",
        ),
        ({"id": "feedblock", "kind": "feed", "pair": "btcusd", "metric": "gaps", "hi": 1}, "feedblock: gaps"),
    ):
        with pytest.raises(ValueError, match=f"claim {what} is not a number"):
            grade(out, {"claims": [claim]})


def test_only_live_sessions_are_scored_unless_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A replay of a recording has its own start time and bytes, so nothing else would keep
    it from counting as one more session of the test."""
    from market_maker import main

    ag = {"naive/l3": agent(100, 1)}
    files = [
        write_session(tmp_path / "live.jsonl", ag, started=100),
        write_session(tmp_path / "replay.jsonl", ag, started=200, mode="replay"),
        write_session(tmp_path / "old.jsonl", ag, started=300, mode=None),  # no mode in the header
    ]
    ss = [s for s in map(load_session, files) if s]
    assert [s.mode for s in ss] == ["live", "replay", None]
    assert [s.started_unix for s in select(ss)] == [100, 200, 300]
    assert [s.started_unix for s in select(ss, mode="live")] == [100]
    assert [s.started_unix for s in select(ss, mode="replay")] == [200]
    assert [i["mode"] for i in score(ss, reps=10)["inputs"]] == ["live", "replay", None]

    def run(*extra: str) -> dict[str, Any]:
        assert main(["score", *map(str, files), "--reps", "10", *extra]) == 0
        out: dict[str, Any] = json.loads(capsys.readouterr().out)
        return out

    default = run()
    assert [i["file"] for i in default["inputs"]] == ["live.jsonl"]
    assert (default["selection"]["mode"], default["selection"]["not_selected"]) == ("live", 2)
    assert [i["file"] for i in run("--mode", "replay")["inputs"]] == ["replay.jsonl"]
    assert len(run("--mode", "any")["inputs"]) == 3


def test_coverage_counts_session_time_inside_the_window_only(tmp_path: Path) -> None:
    from market_maker.score import coverage

    ag = {"naive/l3": agent(100, 1)}
    a = load_session(write_session(tmp_path / "a.jsonl", ag, started=0, wall_s=3600))
    b = load_session(write_session(tmp_path / "b.jsonl", ag, started=3600, wall_s=7200))
    assert a is not None and b is not None
    # b starts inside the window and runs an hour past its end
    assert coverage([a, b], 0, 7200) == 1.0
    assert coverage([a, b], 1800, 7200) == 1.0  # and a started half an hour before it
    assert coverage([a], 0, 7200) == 0.5
    assert coverage([a, b], 0, 14400) == 0.75
    assert coverage([a], 7200, 7200) is None


def test_a_line_that_is_not_an_object_is_refused(tmp_path: Path) -> None:
    p = write_session(tmp_path / "a.jsonl", {"naive/l3": agent(100, 1)})
    p.write_text(p.read_text() + "5\n")
    with pytest.raises(ValueError, match="not a JSON object"):
        load_session(p)
