"""Scorer: pool session aggregate files into the forward-test metrics.

Input: session JSONL files (header, rounds, final, end) as written by ``session.py``. Rounds are
cumulative, so each session contributes its ``final`` line, or its last round if the job was
killed (flagged ``complete: false``).

Metrics, per pair and agent (``strategy/model``), pooled over sessions as ratios of sums:

- ``*_bps``: P&L components in basis points of traded notional (pre-fee P&L, spread, adverse
  selection at each horizon, inventory, fees at each tier).
- ``fills_per_hour`` and ``notional_per_hour_usd``.
- gaps against L3 truth for the same strategy: ``fill_ratio`` (model notional / L3 notional) and
  ``pnl_gap_bps`` ((model pre-fee P&L - L3 pre-fee P&L) / L3 notional).

Intervals: a session bootstrap (resample whole sessions with replacement), percentile 95%,
fixed seed. Sessions are the unit because fills inside one session are not independent.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

L3 = "l3"
COMPONENTS = ("pnl_prefee_usd", "spread_usd", "inventory_usd")


@dataclass(slots=True)
class Session:
    path: str
    header: dict[str, Any]
    final: dict[str, Any]
    complete: bool
    hours: float
    end_reason: str | None
    agents: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)  # pair -> name -> snap

    @property
    def commit(self) -> str:
        return str(self.header.get("commit", ""))

    @property
    def started_unix(self) -> float:
        return float(self.header.get("started_unix", 0.0))


def load_session(path: str | Path) -> Session | None:
    """Returns None for a file with no header or no round (nothing to score)."""
    header: dict[str, Any] | None = None
    last: dict[str, Any] | None = None
    complete = False
    end_reason = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                break  # a torn last line from a killed job
            kind = obj.get("kind")
            if kind == "header":
                header = obj
            elif kind in ("round", "final"):
                last = obj
                complete = kind == "final"
            elif kind == "end":
                end_reason = obj.get("reason")
    if header is None or last is None:
        return None
    hours = float(last.get("feed", {}).get("wall_s", 0.0)) / 3600.0
    s = Session(str(path), header, last, complete, hours, end_reason)
    for pair, p in last.get("pairs", {}).items():
        s.agents[pair] = dict(p.get("agents", {}))
    return s


def select(
    sessions: Iterable[Session],
    commit: str | None = None,
    since_unix: float | None = None,
    until_unix: float | None = None,
    min_hours: float = 0.0,
) -> list[Session]:
    out = []
    for s in sessions:
        if commit is not None and s.commit != commit:
            continue
        if since_unix is not None and s.started_unix < since_unix:
            continue
        if until_unix is not None and s.started_unix >= until_unix:
            continue
        if s.hours < min_hours:
            continue
        out.append(s)
    return sorted(out, key=lambda s: s.started_unix)


# ---- pooled metrics --------------------------------------------------------------------------
def _sum(sessions: Sequence[Session], pair: str, name: str, *path: str) -> float:
    """Sum of the field at ``path`` (e.g. ``"adverse_usd", "60"``) over the sessions that ran
    ``name``."""
    tot = 0.0
    for s in sessions:
        a: Any = s.agents.get(pair, {}).get(name)
        if a is None:
            continue
        for k in path:
            a = a[k]
        tot += float(a)
    return tot


def _bps(num: float, den: float) -> float | None:
    return None if den <= 0 else 1e4 * num / den


def agent_metrics(sessions: Sequence[Session], pair: str, name: str) -> dict[str, Any]:
    notional = _sum(sessions, pair, name, "notional_usd")
    hours = sum(s.hours for s in sessions if name in s.agents.get(pair, {}))
    m: dict[str, Any] = {
        "sessions": sum(1 for s in sessions if name in s.agents.get(pair, {})),
        "hours": hours,
        "fills": _sum(sessions, pair, name, "fills"),
        "notional_usd": notional,
    }
    m["fills_per_hour"] = m["fills"] / hours if hours > 0 else None
    m["notional_per_hour_usd"] = notional / hours if hours > 0 else None
    for c in COMPONENTS:
        m[c.replace("_usd", "_bps")] = _bps(_sum(sessions, pair, name, c), notional)
    for h in ("1", "10", "60"):
        m[f"adverse_{h}s_bps"] = _bps(_sum(sessions, pair, name, "adverse_usd", h), notional)
    for tier in ("base", "top"):
        fee = _sum(sessions, pair, name, "fees_usd", tier)
        m[f"fees_{tier}_bps"] = _bps(fee, notional)
        pre = _sum(sessions, pair, name, "pnl_prefee_usd")
        m[f"pnl_net_{tier}_bps"] = _bps(pre - fee, notional)
    m["identity_ok"] = all(
        s.agents[pair][name].get("identity_ok", False) for s in sessions if name in s.agents.get(pair, {})
    )
    return m


def gap_metrics(sessions: Sequence[Session], pair: str, name: str) -> dict[str, float | None]:
    """Gap of ``strategy/model`` against ``strategy/l3`` (same strategy, same sessions)."""
    strat = name.split("/", 1)[0]
    ref = f"{strat}/{L3}"
    both = [s for s in sessions if name in s.agents.get(pair, {}) and ref in s.agents.get(pair, {})]
    n_ref = _sum(both, pair, ref, "notional_usd")
    n_m = _sum(both, pair, name, "notional_usd")
    p_ref = _sum(both, pair, ref, "pnl_prefee_usd")
    p_m = _sum(both, pair, name, "pnl_prefee_usd")
    return {
        "fill_ratio": None if n_ref <= 0 else n_m / n_ref,
        "pnl_gap_bps": _bps(p_m - p_ref, n_ref),
    }


def resamples(n: int, reps: int = 2000, seed: int = 20261224) -> list[list[int]]:
    """Session indices for each bootstrap replicate; shared by every statistic."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(reps)]


def _interval(vals: list[float], reps: int) -> tuple[float | None, float | None]:
    if len(vals) < reps // 2:
        return (None, None)
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])


_FIELDS = ("notional", "fills", "hours", "pnl", "spread", "adv60", "inv", "ref_notional", "ref_pnl")


def _rows(sessions: Sequence[Session], pair: str, name: str) -> list[tuple[float, ...]]:
    """Per-session sums for ``name`` and its L3 reference (zeros where an agent is missing)."""
    ref = f"{name.split('/', 1)[0]}/{L3}"
    rows = []
    for s in sessions:
        ag = s.agents.get(pair, {})
        a, r = ag.get(name), ag.get(ref)
        if a is None:
            rows.append((0.0,) * len(_FIELDS))
            continue
        rows.append(
            (
                float(a["notional_usd"]),
                float(a["fills"]),
                s.hours,
                float(a["pnl_prefee_usd"]),
                float(a["spread_usd"]),
                float(a["adverse_usd"]["60"]),
                float(a["inventory_usd"]),
                float(r["notional_usd"]) if r is not None else 0.0,
                float(r["pnl_prefee_usd"]) if r is not None else 0.0,
            )
        )
    return rows


def _stats(tot: Sequence[float]) -> dict[str, float | None]:
    notional, fills, hours, pnl, spread, adv60, inv, rn, rp = tot
    return {
        "pnl_prefee_bps": _bps(pnl, notional),
        "spread_bps": _bps(spread, notional),
        "adverse_60s_bps": _bps(adv60, notional),
        "inventory_bps": _bps(inv, notional),
        "fills_per_hour": fills / hours if hours > 0 else None,
        "fill_ratio": notional / rn if rn > 0 else None,
        "pnl_gap_bps": _bps(pnl - rp, rn),
    }


def bootstrap_agent(
    sessions: Sequence[Session], pair: str, name: str, idx: list[list[int]]
) -> dict[str, tuple[float | None, float | None]]:
    """Percentile 95% intervals of every statistic in ``_stats``; (None, None) if < 2 sessions."""
    keys = list(_stats((1.0,) * len(_FIELDS)))
    if len(sessions) < 2 or not idx:
        return {k: (None, None) for k in keys}
    rows = _rows(sessions, pair, name)
    vals: dict[str, list[float]] = {k: [] for k in keys}
    width = len(_FIELDS)
    for sample in idx:
        tot = [0.0] * width
        for i in sample:
            row = rows[i]
            for j in range(width):
                tot[j] += row[j]
        for k, v in _stats(tot).items():
            if v is not None:
                vals[k].append(v)
    return {k: _interval(vals[k], len(idx)) for k in keys}


CI_KEYS = ("pnl_prefee_bps", "spread_bps", "adverse_60s_bps", "inventory_bps", "fills_per_hour")
GAP_KEYS = ("fill_ratio", "pnl_gap_bps")


def base_agent(name: str) -> str | None:
    """``as:micro/l3`` -> ``as/l3``: the same strategy and fill model on the plain mid.
    None for an agent that has no fair-value variant in its strategy part."""
    strat, _, model = name.partition("/")
    return f"{strat.split(':', 1)[0]}/{model}" if ":" in strat else None


BASE_KEYS = ("adverse_60s_usd_per_fill_delta", "adverse_60s_bps_delta", "pnl_prefee_bps_delta", "fill_ratio")


def _base_stats(tot: Sequence[float]) -> dict[str, float | None]:
    n, f, adv, pnl, bn, bf, badv, bpnl = tot
    ok = n > 0 and bn > 0 and f > 0 and bf > 0
    return {
        # adverse selection is a P&L component (negative = loss), so a positive delta means
        # the fair value lost less to it than the plain mid did
        "adverse_60s_usd_per_fill_delta": adv / f - badv / bf if ok else None,
        "adverse_60s_bps_delta": 1e4 * (adv / n - badv / bn) if ok else None,
        "pnl_prefee_bps_delta": 1e4 * (pnl / n - bpnl / bn) if ok else None,
        "fill_ratio": n / bn if bn > 0 else None,
    }


def base_metrics(sessions: Sequence[Session], pair: str, name: str, idx: list[list[int]]) -> dict[str, Any]:
    """``name`` against its plain-mid twin, over the sessions that ran both, with session
    bootstrap intervals (a session without both contributes nothing to a replicate)."""
    base = base_agent(name)
    assert base is not None
    rows: list[tuple[float, ...]] = []
    for s in sessions:
        ag = s.agents.get(pair, {})
        a, b = ag.get(name), ag.get(base)
        if a is None or b is None:
            rows.append((0.0,) * 8)
            continue
        rows.append(
            tuple(
                float(v)
                for x in (a, b)
                for v in (x["notional_usd"], x["fills"], x["adverse_usd"]["60"], x["pnl_prefee_usd"])
            )
        )
    out: dict[str, Any] = {"base": base, "sessions": sum(1 for r in rows if r[0] > 0 or r[4] > 0)}
    out.update(_base_stats([sum(r[j] for r in rows) for j in range(8)]))
    vals: dict[str, list[float]] = {k: [] for k in BASE_KEYS}
    for sample in idx:
        st = _base_stats([sum(rows[i][j] for i in sample) for j in range(8)])
        for k, v in st.items():
            if v is not None:
                vals[k].append(v)
    out["ci95"] = {k: _interval(vals[k], len(idx)) if idx else (None, None) for k in BASE_KEYS}
    return out


def feed_health(sessions: Sequence[Session]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pairs = sorted({p for s in sessions for p in s.final.get("feed", {}).get("pairs", {})})
    for pair in pairs:
        checks = n_checks = 0.0
        min_j = 1.0
        events = backwards = chain_checked = chain_breaks = 0
        held = moved = late = refused = off_grid = 0
        gaps: dict[str, int] = {}
        for s in sessions:
            fp = s.final.get("feed", {}).get("pairs", {}).get(pair)
            if fp is None:
                continue
            bc = fp.get("book_checks", {})
            n = float(bc.get("n", 0))
            n_checks += n
            checks += n * float(bc.get("all_levels_qty_match", 0.0) if n else 0.0)
            if n:
                min_j = min(min_j, float(bc.get("min_order_id_jaccard", 1.0)))
            seq = fp.get("sequencer", {})
            events += int(seq.get("events", 0))
            backwards += int(seq.get("ts_backwards", 0))
            chain = fp.get("chain", {})
            chain_checked += int(chain.get("checked", 0))
            chain_breaks += int(chain.get("breaks", 0))
            ro = fp.get("reorder", {})
            held += int(ro.get("events", 0))
            moved += int(ro.get("moved", 0))
            late += int(ro.get("late", 0))
            refused += int(fp.get("parse_errors", 0))
            off_grid += int(fp.get("off_grid_delete_prices", 0))
            for reason, n in fp.get("gaps", {}).items():
                gaps[reason] = gaps.get(reason, 0) + int(n)
        out[pair] = {
            "book_checks": n_checks,
            "all_levels_match_mean": checks / n_checks if n_checks else None,
            "min_order_id_jaccard": min_j if n_checks else None,
            "events": events,
            "ts_backwards_frac": backwards / events if events else None,
            "chain_checked": chain_checked,
            "chain_breaks": chain_breaks,
            "chain_breaks_per_million": 1e6 * chain_breaks / chain_checked if chain_checked else None,
            # exchange-time ordering (DECISIONS D-14): events released after a later arrival,
            # and events that still missed their place after the hold
            "reordered_frac": moved / held if held else None,
            "out_of_order": late,
            "out_of_order_per_million": 1e6 * late / held if held else None,
            "parse_errors": refused,
            "off_grid_delete_prices": off_grid,
            "gaps": gaps,
        }
    return out


def coverage(sessions: Sequence[Session], since_unix: float, until_unix: float) -> float | None:
    span_h = (until_unix - since_unix) / 3600.0
    return None if span_h <= 0 else sum(s.hours for s in sessions) / span_h


def score(sessions: Sequence[Session], reps: int = 2000) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sessions": len(sessions),
        "complete_sessions": sum(s.complete for s in sessions),
        "hours": sum(s.hours for s in sessions),
        "commits": sorted({s.commit for s in sessions}),
        "feed": feed_health(sessions),
        "pairs": {},
    }
    idx = resamples(len(sessions), reps) if len(sessions) >= 2 else []
    pairs = sorted({p for s in sessions for p in s.agents})
    for pair in pairs:
        names = sorted({n for s in sessions for n in s.agents.get(pair, {})})
        po: dict[str, Any] = {}
        for name in names:
            m = agent_metrics(sessions, pair, name)
            ci = bootstrap_agent(sessions, pair, name, idx)
            m["ci95"] = {k: ci[k] for k in CI_KEYS}
            if not name.endswith(f"/{L3}"):
                m["vs_l3"] = {**gap_metrics(sessions, pair, name), "ci95": {k: ci[k] for k in GAP_KEYS}}
            if base_agent(name) in names:
                m["vs_base"] = base_metrics(sessions, pair, name, idx)
            po[name] = m
        out["pairs"][pair] = po
    return out


def load_all(paths: Iterable[str | Path]) -> list[Session]:
    out = []
    for p in paths:
        s = load_session(p)
        if s is not None:
            out.append(s)
    return out


# ---- grading against frozen bands ------------------------------------------------------------
def _lookup(out: dict[str, Any], claim: dict[str, Any]) -> float | None:
    """Value a claim refers to: ``pairs.<pair>.<agent>.<metric>``, ``...vs_l3.<metric>`` or
    ``...vs_base.<metric>`` (a fair-value agent against its plain-mid twin)."""
    a = out.get("pairs", {}).get(claim["pair"], {}).get(claim["agent"])
    if a is None:
        return None
    node: Any = (
        a.get("vs_l3", {}) if claim.get("vs_l3") else a.get("vs_base", {}) if claim.get("vs_base") else a
    )
    v = node.get(claim["metric"])
    return None if v is None else float(v)


def grade(out: dict[str, Any], bands: dict[str, Any]) -> dict[str, Any]:
    """Grade a ``score`` output against a bands file.

    Bands file: ``{"version": ..., "claims": [...]}``; each claim has an ``id`` and either
    ``pair``, ``agent``, ``metric`` (optionally ``vs_l3: true`` or ``vs_base: true``) with ``lo`` and/or ``hi``
    (inclusive), or ``kind: "identity"`` (every agent's identity holds), or
    ``kind: "feed"`` with ``pair``, ``metric`` and bounds on the feed-health value. A claim
    whose value is missing is graded ``no_data``, never pass.
    """
    results = []
    for c in bands["claims"]:
        kind = c.get("kind", "metric")
        val: float | bool | None
        if kind == "identity":
            val = all(a.get("identity_ok", False) for p in out.get("pairs", {}).values() for a in p.values())
            ok: bool | None = bool(val) and out.get("sessions", 0) > 0
        else:
            if kind == "feed":
                v = out.get("feed", {}).get(c["pair"], {}).get(c["metric"])
                val = None if v is None else float(v)
            else:
                val = _lookup(out, c)
            if val is None:
                ok = None
            else:
                ok = (c.get("lo") is None or val >= c["lo"]) and (c.get("hi") is None or val <= c["hi"])
        results.append(
            {
                "id": c["id"],
                "value": val,
                "lo": c.get("lo"),
                "hi": c.get("hi"),
                "result": "no_data" if ok is None else ("pass" if ok else "fail"),
            }
        )
    n = len(results)
    return {
        "claims": results,
        "passed": sum(r["result"] == "pass" for r in results),
        "failed": sum(r["result"] == "fail" for r in results),
        "no_data": sum(r["result"] == "no_data" for r in results),
        "total": n,
    }
