"""Scorer: pool session aggregate files into the forward-test metrics.

Input: session JSONL files (header, rounds, final, end) as written by ``session.py``. Rounds are
cumulative, so each session contributes its ``final`` line, or its last round if the job was
killed (flagged ``complete: false``).

Metrics, per pair and agent (``strategy/model``), pooled over sessions as ratios of sums:

- ``*_bps``: P&L components in basis points of traded notional (pre-fee P&L, spread, adverse
  selection at each horizon, inventory, fees at each tier).
- ``fills_per_hour`` and ``notional_per_hour_usd``.
- gaps against L3 truth for the same strategy (``vs_l3``): ``fill_ratio`` (model notional / L3
  notional), ``pnl_gap_bps`` ((model pre-fee P&L - L3 pre-fee P&L) / L3 notional), and each
  component's difference in bps of each agent's own notional (``*_bps_delta``: positive means
  the model shows less loss to that component than L3 truth does).

Intervals: a session bootstrap (resample whole sessions with replacement), percentile 95%,
fixed seed. Sessions are the unit because fills inside one session are not independent.

The output names what it was made from: ``inputs`` (each session file's name, sha256, commit,
start, length) and, from the CLI, ``selection`` (the arguments and what they left out) and
``grade.bands`` (the bands file's name, size, sha256 and version). A bands file that the
grader cannot read exactly as written is an error, not a pass (``check_bands``), and so is one
whose bytes are not its pinned version in the manifest beside it (``read_pinned``).
"""

from __future__ import annotations

import hashlib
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
    sha256: str = ""  # of the file's bytes

    @property
    def commit(self) -> str:
        return str(self.header.get("commit", ""))

    @property
    def started_unix(self) -> float:
        return float(self.header.get("started_unix", 0.0))

    @property
    def mode(self) -> str | None:
        """``live`` for a session on the feed, ``replay`` for one run over a recording."""
        m = self.header.get("mode")
        return m if isinstance(m, str) else None


def load_session(path: str | Path) -> Session | None:
    """Returns None for a file with no header or no round (nothing to score).

    ``complete`` means the session wrote its final line and ended on its own clock (end
    reason ``end``); a killed job, an interrupt or a client error leaves it false. A file
    that holds two sessions is refused: the first would be lost without a word.
    """
    header: dict[str, Any] | None = None
    last: dict[str, Any] | None = None
    final = False
    end_reason = None
    raw = Path(path).read_bytes()
    for line in raw.decode("utf-8", errors="replace").split("\n"):  # one JSON object per line
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            break  # a torn line (a killed job's last): nothing after it is read
        if not isinstance(obj, dict):
            raise ValueError(f"{path}: a line that is not a JSON object")
        kind = obj.get("kind")
        if kind == "header":
            if header is not None:
                raise ValueError(f"{path}: two sessions in one file")
            header = obj
        elif kind in ("round", "final"):
            last = obj
            final = kind == "final"
        elif kind == "end":
            end_reason = obj.get("reason")
    if header is None or last is None:
        return None
    hours = float(last.get("feed", {}).get("wall_s", 0.0)) / 3600.0
    complete = final and end_reason == "end"
    s = Session(str(path), header, last, complete, hours, end_reason, sha256=hashlib.sha256(raw).hexdigest())
    for pair, p in last.get("pairs", {}).items():
        s.agents[pair] = dict(p.get("agents", {}))
    return s


def select(
    sessions: Iterable[Session],
    commit: str | None = None,
    since_unix: float | None = None,
    until_unix: float | None = None,
    min_hours: float = 0.0,
    mode: str | None = None,
) -> list[Session]:
    """``mode`` keeps only sessions whose header says so: a replay of a recording made inside
    the window has its own start time and bytes, and would otherwise count as one more session."""
    out = []
    for s in sessions:
        if commit is not None and s.commit != commit:
            continue
        if mode is not None and s.mode != mode:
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


def resamples(n: int, reps: int = 2000, seed: int = 20261224) -> list[list[int]]:
    """Session indices for each bootstrap replicate; shared by every statistic."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(reps)]


def _interval(vals: list[float], reps: int) -> tuple[float | None, float | None]:
    if len(vals) < reps // 2:
        return (None, None)
    vals.sort()
    return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])


_FIELDS = (
    "notional",
    "fills",
    "hours",
    "pnl",
    "spread",
    "adv60",
    "inv",
)


def _rows(sessions: Sequence[Session], pair: str, name: str) -> list[tuple[float, ...]]:
    """Per-session sums for ``name`` (zeros where it did not run)."""
    rows = []
    for s in sessions:
        a = s.agents.get(pair, {}).get(name)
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
            )
        )
    return rows


def _stats(tot: Sequence[float]) -> dict[str, float | None]:
    notional, fills, hours, pnl, spread, adv60, inv = tot
    return {
        "pnl_prefee_bps": _bps(pnl, notional),
        "spread_bps": _bps(spread, notional),
        "adverse_60s_bps": _bps(adv60, notional),
        "inventory_bps": _bps(inv, notional),
        "fills_per_hour": fills / hours if hours > 0 else None,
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


def base_agent(name: str) -> str | None:
    """``as:micro/l3`` -> ``as/l3``: the same strategy and fill model on the plain mid.
    None for an agent that has no fair-value variant in its strategy part."""
    strat, _, model = name.partition("/")
    return f"{strat.split(':', 1)[0]}/{model}" if ":" in strat else None


# a model against another agent of the same strategy, over the sessions that ran both:
# per-component differences in bps of each one's own notional (positive = the model's
# component is higher, i.e. it lost less to it), the ratio of filled notional, and the
# P&L gap in bps of the other agent's notional
DELTA_KEYS = (
    "spread_bps_delta",
    "adverse_1s_bps_delta",
    "adverse_10s_bps_delta",
    "adverse_60s_bps_delta",
    "inventory_bps_delta",
    "pnl_prefee_bps_delta",
    "adverse_60s_usd_per_fill_delta",
    "fill_ratio",
    "pnl_gap_bps",
)
BASE_KEYS = DELTA_KEYS
_TWIN_SUMS = 8  # notional, fills, spread, adverse 1 s, 10 s, 60 s, inventory, pre-fee P&L


def _twin_sums(a: dict[str, Any]) -> tuple[float, ...]:
    adv = a["adverse_usd"]
    return (
        float(a["notional_usd"]),
        float(a["fills"]),
        float(a["spread_usd"]),
        float(adv["1"]),
        float(adv["10"]),
        float(adv["60"]),
        float(a["inventory_usd"]),
        float(a["pnl_prefee_usd"]),
    )


def _delta_stats(tot: Sequence[float]) -> dict[str, float | None]:
    n, f, sp, a1, a10, a60, inv, pnl = tot[:_TWIN_SUMS]
    bn, bf, bsp, ba1, ba10, ba60, binv, bpnl = tot[_TWIN_SUMS:]
    ok = n > 0 and bn > 0

    def d(x: float, bx: float) -> float | None:
        return 1e4 * (x / n - bx / bn) if ok else None

    return {
        "spread_bps_delta": d(sp, bsp),
        "adverse_1s_bps_delta": d(a1, ba1),
        "adverse_10s_bps_delta": d(a10, ba10),
        "adverse_60s_bps_delta": d(a60, ba60),
        "inventory_bps_delta": d(inv, binv),
        "pnl_prefee_bps_delta": d(pnl, bpnl),
        "adverse_60s_usd_per_fill_delta": a60 / f - ba60 / bf if f > 0 and bf > 0 else None,
        # as in the L3 gap, a ratio of filled notional (not of fill counts)
        "fill_ratio": n / bn if bn > 0 else None,
        "pnl_gap_bps": _bps(pnl - bpnl, bn),
    }


def twin_metrics(
    sessions: Sequence[Session], pair: str, name: str, ref: str, idx: list[list[int]]
) -> dict[str, Any]:
    """``name`` against ``ref`` over the sessions that ran both (``DELTA_KEYS``), with session
    bootstrap intervals; a session without both contributes nothing to a replicate."""
    rows: list[tuple[float, ...]] = []
    both = 0  # sessions that ran the agent and its twin, whether or not either traded
    for s in sessions:
        ag = s.agents.get(pair, {})
        a, b = ag.get(name), ag.get(ref)
        if a is None or b is None:
            rows.append((0.0,) * (2 * _TWIN_SUMS))
            continue
        both += 1
        rows.append(_twin_sums(a) + _twin_sums(b))
    width = 2 * _TWIN_SUMS
    out: dict[str, Any] = {"sessions": both}
    out.update(_delta_stats([sum(r[j] for r in rows) for j in range(width)]))
    vals: dict[str, list[float]] = {k: [] for k in DELTA_KEYS}
    for sample in idx:
        st = _delta_stats([sum(rows[i][j] for i in sample) for j in range(width)])
        for k, v in st.items():
            if v is not None:
                vals[k].append(v)
    out["ci95"] = {k: _interval(vals[k], len(idx)) if idx else (None, None) for k in DELTA_KEYS}
    return out


def base_metrics(sessions: Sequence[Session], pair: str, name: str, idx: list[list[int]]) -> dict[str, Any]:
    """``name`` against its plain-mid twin (``twin_metrics``)."""
    base = base_agent(name)
    assert base is not None
    return {"base": base, **twin_metrics(sessions, pair, name, base, idx)}


def l3_metrics(sessions: Sequence[Session], pair: str, name: str, idx: list[list[int]]) -> dict[str, Any]:
    """``name`` against L3 truth for the same strategy (``twin_metrics``): the ratio of filled
    notional, the P&L gap in bps of L3's notional, and every component's difference."""
    ref = f"{name.split('/', 1)[0]}/{L3}"
    return {"ref": ref, **twin_metrics(sessions, pair, name, ref, idx)}


def feed_health(sessions: Sequence[Session]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pairs = sorted({p for s in sessions for p in s.final.get("feed", {}).get("pairs", {})})
    for pair in pairs:
        checks = n_checks = 0.0
        min_j = 1.0
        events = backwards = chain_checked = chain_breaks = chain_unchecked = 0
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
            chain_unchecked += int(chain.get("unchecked", 0))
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
            "chain_unchecked": chain_unchecked,  # order messages the missed-message check could not read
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
    """Session time inside the window as a share of the window (reported by the CLI when
    both ends of the window are given). A session that starts inside the window and runs
    past its end counts only up to the end."""
    span_s = until_unix - since_unix
    if span_s <= 0:
        return None
    inside = 0.0
    for s in sessions:
        a, b = s.started_unix, s.started_unix + s.hours * 3600.0
        inside += max(0.0, min(b, until_unix) - max(a, since_unix))
    return inside / span_s


def score(sessions: Sequence[Session], reps: int = 2000) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sessions": len(sessions),
        "complete_sessions": sum(s.complete for s in sessions),
        "hours": sum(s.hours for s in sessions),
        "commits": sorted({s.commit for s in sessions}),
        "inputs": [
            {
                "file": Path(s.path).name,
                "sha256": s.sha256,
                "commit": s.commit,
                "mode": s.mode,
                "started_unix": s.started_unix,
                "hours": s.hours,
                "complete": s.complete,
                "end_reason": s.end_reason,
            }
            for s in sessions
        ],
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
                m["vs_l3"] = l3_metrics(sessions, pair, name, idx)
            if base_agent(name) in names:
                m["vs_base"] = base_metrics(sessions, pair, name, idx)
            po[name] = m
        out["pairs"][pair] = po
    return out


def load_report(paths: Iterable[str | Path]) -> tuple[list[Session], dict[str, int]]:
    """Sessions from files, each session once. A file with the bytes of one already read is
    dropped and counted; two different files for one session (same commit and start time) are
    refused, since nothing says which is the session."""
    out: list[Session] = []
    counts = {"files": 0, "unscorable": 0, "duplicates": 0}
    seen: set[str] = set()
    starts: dict[tuple[str, float], str] = {}
    for p in paths:
        counts["files"] += 1
        s = load_session(p)
        if s is None:
            counts["unscorable"] += 1
            continue
        if s.sha256 in seen:
            counts["duplicates"] += 1
            continue
        seen.add(s.sha256)
        key = (s.commit, s.started_unix)
        if key in starts:
            raise ValueError(f"{p} and {starts[key]} are two files for the session started at {key[1]}")
        starts[key] = s.path
        out.append(s)
    return out, counts


def load_all(paths: Iterable[str | Path]) -> list[Session]:
    return load_report(paths)[0]


def file_identity(path: str | Path) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    return {"file": Path(path).name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


MANIFEST_NAME = "frozen-manifest.tsv"


def read_pinned(path: str | Path) -> tuple[bytes, str]:
    """The bytes of a frozen file, read once, and its manifest key, only if they are the file's
    pinned version: ``frozen-manifest.tsv`` in the same directory must have lines for
    ``<directory name>/<file name>``, and the file's length and sha256 must equal the line with
    the longest pinned length (each pushed version adds a line; an earlier version, a longer
    file or any edit is refused), and every other line for it must hash the file's first
    <bytes> bytes, so a pinned file can only have grown by appending: a rewrite with a new
    manifest line for it is refused too. Raises ``ValueError`` saying which check failed."""
    p = Path(path)
    key = f"{p.parent.name}/{p.name}"
    manifest = p.parent / MANIFEST_NAME
    if not manifest.is_file():
        raise ValueError(f"{key}: no {MANIFEST_NAME} beside it, so it is not pinned")
    pins: list[tuple[int, str]] = []
    for line in manifest.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"{MANIFEST_NAME}: malformed line {line!r}")
        if parts[0] == key:
            pins.append((int(parts[1]), parts[2]))
    if not pins:
        raise ValueError(f"{key}: not in {MANIFEST_NAME}")
    length, sha = max(pins)
    raw = p.read_bytes()
    if len(raw) != length:
        raise ValueError(f"{key}: {len(raw)} bytes, but its longest pinned version is {length}")
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{key}: sha256 differs from its pinned version ({sha[:12]})")
    for n, s in pins:
        if hashlib.sha256(raw[:n]).hexdigest() != s:
            raise ValueError(f"{key}: its first {n} bytes are not its pinned version ({s[:12]})")
    return raw, key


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
    return _number(node.get(claim["metric"]), claim)


def _number(v: Any, claim: dict[str, Any]) -> float | None:
    """The output's value for a claim. A claim that names a block (``ci95``, the feed's
    ``gaps``) or a flag has no number to compare with a bound: an error of the bands file."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"bands: claim {claim['id']}: {claim['metric']} is not a number in the output")
    return float(v)


_CLAIM_KEYS = {
    "metric": {"id", "kind", "note", "pair", "agent", "metric", "vs_l3", "vs_base", "lo", "hi"},
    "feed": {"id", "kind", "note", "pair", "metric", "lo", "hi"},
    "identity": {"id", "kind", "note"},
}
_CLAIM_NEEDS = {"metric": ("pair", "agent", "metric"), "feed": ("pair", "metric"), "identity": ()}


def check_bands(bands: dict[str, Any]) -> None:
    """Refuse a bands file the grader would not read exactly as written: a claim with no id or
    a repeated id, an unknown kind, a key the grader does not know (a misspelt bound would
    otherwise be no bound), a missing field, no bound at all, a bound that is not a number,
    or ``lo`` above ``hi``."""
    claims = bands.get("claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("bands: no claims")
    ids: set[str] = set()
    for c in claims:
        cid = c.get("id") if isinstance(c, dict) else None
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"bands: a claim without an id: {c!r}")
        if cid in ids:
            raise ValueError(f"bands: claim id {cid!r} is used twice")
        ids.add(cid)
        kind = c.get("kind", "metric")
        if kind not in _CLAIM_KEYS:
            raise ValueError(f"bands: claim {cid}: unknown kind {kind!r}")
        extra = sorted(set(c) - _CLAIM_KEYS[kind])
        if extra:
            raise ValueError(f"bands: claim {cid}: unknown keys {extra}")
        missing = [k for k in _CLAIM_NEEDS[kind] if not isinstance(c.get(k), str) or not c[k]]
        if missing:
            raise ValueError(f"bands: claim {cid}: missing {missing}")
        if "vs_l3" in c and not isinstance(c["vs_l3"], bool):
            raise ValueError(f"bands: claim {cid}: vs_l3 must be true or false")
        if "vs_base" in c and not isinstance(c["vs_base"], bool):
            raise ValueError(f"bands: claim {cid}: vs_base must be true or false")
        if c.get("vs_l3") and c.get("vs_base"):
            raise ValueError(f"bands: claim {cid}: vs_l3 and vs_base are two different comparisons")
        if kind == "identity":
            continue
        bounds = [c[k] for k in ("lo", "hi") if c.get(k) is not None]
        if not bounds:
            raise ValueError(f"bands: claim {cid}: no bound (lo or hi)")
        if any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds):
            raise ValueError(f"bands: claim {cid}: a bound is not a number")
        if len(bounds) == 2 and bounds[0] > bounds[1]:
            raise ValueError(f"bands: claim {cid}: lo is above hi")


def grade(out: dict[str, Any], bands: dict[str, Any]) -> dict[str, Any]:
    """Grade a ``score`` output against a bands file.

    Bands file: ``{"version": ..., "claims": [...]}``; each claim has an ``id`` and either
    ``pair``, ``agent``, ``metric`` (optionally ``vs_l3: true`` or ``vs_base: true``) with ``lo`` and/or ``hi``
    (inclusive), or ``kind: "identity"`` (every agent's identity holds), or
    ``kind: "feed"`` with ``pair``, ``metric`` and bounds on the feed-health value. A claim
    whose value is missing is graded ``no_data``, never pass; so is the identity claim when
    the output has no agent. ``check_bands`` runs first and raises on a malformed file.
    """
    check_bands(bands)
    results = []
    for c in bands["claims"]:
        kind = c.get("kind", "metric")
        val: float | bool | None
        ok: bool | None
        if kind == "identity":
            agents = [a for p in out.get("pairs", {}).values() for a in p.values()]
            val = all(a.get("identity_ok", False) for a in agents) if agents else None
            ok = None if val is None else bool(val)
        else:
            if kind == "feed":
                val = _number(out.get("feed", {}).get(c["pair"], {}).get(c["metric"]), c)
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
