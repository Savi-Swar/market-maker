"""Phase 2 variants scorer (``prereg/phase2-variants.md``).

Input: replay session files (``market-maker replay --variants``), one per recorded span. Each
holds the base agents ``as/l3`` and ``naive/l3`` and the variants (``FAMILY``) on the same events.

Unit: a block of ``BLOCK_ROUNDS`` rounds (one hour at the 600 s round). Rounds are cumulative,
so a block's sums are the difference of two round lines; the final line closes the last block
(a tail shorter than a round after a whole block joins that block). Blocks, not sessions,
are resampled because the recorder may write one span for the whole window.

Per pair and variant, against its base over the blocks that have both: the differences of
``score.DELTA_KEYS`` (bps of each agent's own notional, ratio of filled notional) and of
pre-fee P&L per hour; a percentile 95% interval and a two-sided p-value of the pre-fee P&L
difference in bps (``PRIMARY``) from a block bootstrap with a fixed seed; and Holm's
step-down adjustment of those p-values over the whole family (every variant on every pair,
whether or not it has a p-value).

The output is aggregates only and is graded with ``grade-offline`` (claims by path).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from market_maker.score import _TWIN_SUMS, DELTA_KEYS, _bps, _delta_stats, _interval, _twin_sums, base_agent

VERSION = "phase2-variants-1"
# variant -> its agent; the base is the same strategy and fill model with nothing changed
FAMILY = {
    "wide": "as:wide/l3",
    "skew": "as:skew/l3",
    "inv2": "as:inv2/l3",
    "calm": "as:calm/l3",
    "linear": "as:linear/l3",
    "front": "naive:front/l3",
}
PAIRS = ("btcusd", "ethusd")
PRIMARY = "pnl_prefee_bps_delta"
PER_HOUR = "pnl_usd_per_hour_delta"
ALPHA = 0.05
BLOCK_ROUNDS = 6
BLOCK_S = 3600  # what a block must be in the scored run: six rounds of 600 s
SENSITIVITY_BLOCKS = 4  # the same test with blocks this many times as long: reported, not deciding
TAG = "phase2-variants-1"
HELD_OUT = (1798675200000000, 1801180800000000)  # [T, E) of prereg/phase2-1.md, in microseconds
REPS = 10_000
SEED = 20261230
_ZERO = (0.0,) * _TWIN_SUMS
_CHUNK = 250  # bootstrap replicates summed at a time


def base_of(variant: str) -> str:
    base = base_agent(FAMILY[variant])
    assert base is not None
    return base


@dataclass(slots=True)
class Block:
    file: str
    end_us: int
    hours: float
    sums: dict[str, dict[str, tuple[float, ...]]]  # pair -> agent -> the block's twin sums


def _cumulative(
    line: dict[str, Any], prev: dict[str, dict[str, tuple[float, ...]]]
) -> dict[str, dict[str, tuple[float, ...]]]:
    """Each agent's sums so far at a round line. An agent with no ledger numbers on the line
    (no mid yet) keeps what it had."""
    out: dict[str, dict[str, tuple[float, ...]]] = {}
    for pair, rep in line.get("pairs", {}).items():
        was = prev.get(pair, {})
        out[pair] = {
            name: _twin_sums(a) if "notional_usd" in a else was.get(name, _ZERO)
            for name, a in rep.get("agents", {}).items()
        }
    return out


def session_blocks(path: str | Path, block_rounds: int = BLOCK_ROUNDS) -> tuple[dict[str, Any], list[Block]]:
    """One replay file as (what it is, its blocks). Refuses a file that is not one whole
    session: no header, two headers, a torn line, no final line or an end reason other than
    ``end``. A replay can be run again; a part of one must not be scored as the whole."""
    if block_rounds < 1:
        raise ValueError("block_rounds must be at least 1")
    raw = Path(path).read_bytes()
    header: dict[str, Any] | None = None
    lines: list[dict[str, Any]] = []
    final: dict[str, Any] | None = None
    end_reason = None
    for text in raw.decode("utf-8").split("\n"):
        if not text.strip():
            continue
        obj = json.loads(text)  # a torn line raises
        kind = obj.get("kind")
        if kind == "header":
            if header is not None:
                raise ValueError(f"{path}: two sessions in one file")
            header = obj
        elif kind == "round":
            lines.append(obj)
        elif kind == "final":
            final = obj
        elif kind == "end":
            end_reason = obj.get("reason")
    if header is None or final is None or end_reason != "end":
        raise ValueError(f"{path}: not a whole session (header, final line and end reason 'end')")
    first = lines[0] if lines else final
    first_us = int(first["r"]) - round(float(first["feed"]["wall_s"]) * 1e6)
    from_us = header.get("from_us")
    start = max(first_us, int(from_us)) if from_us is not None else first_us
    # block ends: every block_rounds-th round line, then the final line
    ends = lines[block_rounds - 1 :: block_rounds]
    if ends and len(lines) % block_rounds == 0:
        ends[-1] = final
    else:
        ends.append(final)
    # before the scored window no agent may have traded: every line, not only the block ends
    for line in [*lines, final]:
        if int(line["r"]) <= start and any(
            v != _ZERO for a in _cumulative(line, {}).values() for v in a.values()
        ):
            raise ValueError(f"{path}: an agent traded before from_us")
    blocks: list[Block] = []
    prev: dict[str, dict[str, tuple[float, ...]]] = {}
    prev_us = start
    for line in ends:
        cum = _cumulative(line, prev)
        r = int(line["r"])
        if r <= start:
            continue
        sums = {
            pair: {
                name: tuple(c - p for c, p in zip(v, prev.get(pair, {}).get(name, _ZERO), strict=True))
                for name, v in agents.items()
            }
            for pair, agents in cum.items()
        }
        blocks.append(Block(Path(path).name, r, (r - prev_us) / 3.6e9, sums))
        prev, prev_us = cum, r
    info = {
        "file": Path(path).name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "commit": header.get("commit"),
        "mode": header.get("mode"),
        "source": header.get("source"),
        "linear_models_sha256": header.get("linear_models_sha256"),
        "from_us": from_us,
        "until_us": header.get("until_us"),
        "start_us": start,
        "end_us": int(final["r"]),
        "hours": sum(b.hours for b in blocks),
        "blocks": len(blocks),
        "round_s": (header.get("config") or {}).get("round_s", 0),
        "records": final["feed"].get("records"),  # to match against the store's coverage log
        "config": header.get("config"),
    }
    return info, blocks


def load_blocks(
    paths: Sequence[str | Path],
    block_rounds: int = BLOCK_ROUNDS,
    commit: str | None = None,
    window: tuple[int, int] | None = None,
    block_s: int | None = None,
) -> tuple[list[dict[str, Any]], list[Block]]:
    """Every file's blocks in time order. Refuses no file; files that differ in commit,
    configuration, linear model files or replay window; files whose times overlap (the same
    span twice); and, when the argument is given, a file not run at exactly ``commit``, a file
    whose header does not carry exactly ``window`` (``from_us``, ``until_us``), and a round
    length that does not make a block ``block_s`` seconds."""
    loaded = [session_blocks(p, block_rounds) for p in paths]
    if not loaded:
        raise ValueError("no session file")
    for info, _ in loaded:
        if commit is not None and info["commit"] != commit:
            raise ValueError(f"{info['file']} was run at commit {info['commit']}, not {commit}")
        if window is not None and (info["from_us"], info["until_us"]) != window:
            raise ValueError(f"{info['file']} was not replayed with the window {window}")
        if block_s is not None and info["round_s"] * block_rounds != block_s:
            raise ValueError(
                f"{info['file']}: {block_rounds} rounds of {info['round_s']} s are not {block_s} s"
            )
    loaded.sort(key=lambda x: (x[0]["start_us"], x[0]["file"]))
    infos = [i for i, _ in loaded]
    same = ("commit", "config", "linear_models_sha256", "from_us", "until_us")
    for a, b in itertools.pairwise(infos):
        if b["start_us"] < a["end_us"]:
            raise ValueError(f"{a['file']} and {b['file']} overlap in time")
        differ = [k for k in same if a[k] != b[k]]
        if differ:
            raise ValueError(f"{a['file']} and {b['file']} differ in {differ}")
    return infos, [b for _, bs in loaded for b in bs]


def part(blocks: Sequence[Block], k: int, n: int) -> list[Block]:
    """The k-th (from 0) of n consecutive parts of the blocks, as equal in count as they come.
    Only for setting bands on development data."""
    if not 0 <= k < n:
        raise ValueError("part: need 0 <= k < n")
    return list(blocks[k * len(blocks) // n : (k + 1) * len(blocks) // n])


def p_two_sided(vals: Sequence[float], reps: int) -> float | None:
    """Two-sided bootstrap p-value of "the statistic is zero": twice the smaller share of
    replicates on one side of zero (ties count on both sides), with one added to both counts
    so it is never zero. None if under half the replicates gave a value."""
    if len(vals) < reps // 2 or not vals:
        return None
    lo = sum(1 for v in vals if v <= 0)
    hi = sum(1 for v in vals if v >= 0)
    return min(1.0, 2 * (min(lo, hi) + 1) / (len(vals) + 1))


def holm(pvals: dict[str, float | None], alpha: float = ALPHA) -> dict[str, dict[str, Any]]:
    """Holm's step-down adjustment. The family size is the number of hypotheses given, also
    those with no p-value (they are never rejected). Adjusted p = the largest, over this and
    every smaller p, of (hypotheses not yet passed) x p, capped at 1."""
    m = len(pvals)
    out: dict[str, dict[str, Any]] = {k: {"p_holm": None, "reject": False} for k in pvals}
    order = sorted((p, k) for k, p in pvals.items() if p is not None)
    running = 0.0
    for i, (p, k) in enumerate(order):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = {"p_holm": running, "reject": running <= alpha}
    return out


def _pair_rows(
    blocks: Sequence[Block], pair: str, name: str, base: str
) -> tuple[np.ndarray, np.ndarray, int]:
    """(per-block sums of the variant then the base, hours, blocks that have both). A block
    without both contributes zeros, as a session without both does in ``score``."""
    rows = np.zeros((len(blocks), 2 * _TWIN_SUMS))
    hours = np.zeros(len(blocks))
    both = 0
    for i, b in enumerate(blocks):
        ag = b.sums.get(pair, {})
        if name in ag and base in ag:
            rows[i] = ag[name] + ag[base]
            hours[i] = b.hours
            both += 1
    return rows, hours, both


def _stats(tot: Sequence[float], hours: float) -> dict[str, float | None]:
    out = _delta_stats(tot)
    pnl, bpnl = tot[_TWIN_SUMS - 1], tot[2 * _TWIN_SUMS - 1]
    out[PER_HOUR] = (pnl - bpnl) / hours if hours > 0 else None
    return out


def base_metrics(blocks: Sequence[Block], pair: str, agent: str) -> dict[str, Any]:
    """A base agent's own numbers over the blocks that have it (context for the differences)."""
    tot = [0.0] * _TWIN_SUMS
    hours, n = 0.0, 0
    for b in blocks:
        s = b.sums.get(pair, {}).get(agent)
        if s is not None:
            tot = [x + y for x, y in zip(tot, s, strict=True)]
            hours += b.hours
            n += 1
    notional, fills, spread, _a1, _a10, a60, inv, pnl = tot
    return {
        "agent": agent,
        "blocks": n,
        "hours": hours,
        "fills": fills,
        "notional_usd": notional,
        "pnl_prefee_bps": _bps(pnl, notional),
        "spread_bps": _bps(spread, notional),
        "adverse_60s_bps": _bps(a60, notional),
        "inventory_bps": _bps(inv, notional),
        "fills_per_hour": fills / hours if hours > 0 else None,
        "pnl_usd_per_hour": pnl / hours if hours > 0 else None,
    }


def block_autocorr(blocks: Sequence[Block], pair: str, name: str, base: str) -> float | None:
    """Lag-1 autocorrelation of the per-block primary difference (the variant's pre-fee P&L in
    bps of its notional minus the base's), over consecutive blocks of the same file in which
    both traded. None with fewer than three such neighbours or no variation. Positive: the
    blocks are not independent draws and the bootstrap's p-value is too small."""
    diffs: list[tuple[str, int, float]] = []
    for i, b in enumerate(blocks):
        ag = b.sums.get(pair, {})
        if name in ag and base in ag and ag[name][0] > 0 and ag[base][0] > 0:
            d = 1e4 * (ag[name][_TWIN_SUMS - 1] / ag[name][0] - ag[base][_TWIN_SUMS - 1] / ag[base][0])
            diffs.append((b.file, i, d))
    pairs = [(x[2], y[2]) for x, y in itertools.pairwise(diffs) if x[0] == y[0] and y[1] == x[1] + 1]
    if len(pairs) < 3:
        return None
    a, b2 = np.array([q[0] for q in pairs]), np.array([q[1] for q in pairs])
    if a.std() == 0 or b2.std() == 0:
        return None
    return float(np.corrcoef(a, b2)[0, 1])


def family_stats(
    blocks: Sequence[Block], reps: int = REPS, seed: int = SEED, alpha: float = ALPHA
) -> dict[str, Any]:
    """``bases`` (by strategy name) and ``variants`` (by variant, then pair)."""
    n = len(blocks)
    keys = (*DELTA_KEYS, PER_HOUR)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n)) if n >= 2 else np.zeros((0, n), dtype=np.int64)
    bases = sorted({base_of(v) for v in FAMILY})
    out: dict[str, Any] = {
        "bases": {b.split("/")[0]: {pair: base_metrics(blocks, pair, b) for pair in PAIRS} for b in bases},
        "variants": {v: {} for v in FAMILY},
    }
    pvals: dict[str, float | None] = {}
    for pair in PAIRS:
        for v, agent in FAMILY.items():
            rows, hours, both = _pair_rows(blocks, pair, agent, base_of(v))
            tot = rows.sum(axis=0)
            m: dict[str, Any] = {
                "agent": agent,
                "base": base_of(v),
                "blocks": both,
                "hours": float(hours.sum()),
                "fills": float(tot[1]),
                "base_fills": float(tot[_TWIN_SUMS + 1]),
                **_stats([float(x) for x in tot], float(hours.sum())),
            }
            vals: dict[str, list[float]] = {k: [] for k in keys}
            for lo in range(0, len(idx), _CHUNK):
                sample = idx[lo : lo + _CHUNK]
                tots = rows[sample].sum(axis=1)
                hrs = hours[sample].sum(axis=1)
                for t, h in zip(tots, hrs, strict=True):
                    for k, x in _stats([float(c) for c in t], float(h)).items():
                        if x is not None:
                            vals[k].append(x)
            m["block_autocorr_lag1"] = block_autocorr(blocks, pair, agent, base_of(v))
            m["p"] = p_two_sided(vals[PRIMARY], reps) if len(idx) else None
            m["ci95"] = {k: _interval(vals[k], reps) if len(idx) else (None, None) for k in keys}
            pvals[f"{v}/{pair}"] = m["p"]
            out["variants"][v][pair] = m
    for key, h in holm(pvals, alpha).items():
        v, pair = key.split("/")
        out["variants"][v][pair].update(h)
    return out


def sensitivity(
    paths: Sequence[str | Path],
    reps: int,
    seed: int,
    block_rounds: int,
    commit: str | None,
    window: tuple[int, int] | None,
    block_s: int | None,
) -> dict[str, Any]:
    """The same test with blocks ``SENSITIVITY_BLOCKS`` times as long, for every comparison:
    how much the verdicts lean on one-hour blocks being independent. Reported, never deciding."""
    rounds = block_rounds * SENSITIVITY_BLOCKS
    _, blocks = load_blocks(
        paths, rounds, commit, window, block_s * SENSITIVITY_BLOCKS if block_s is not None else None
    )
    stats = family_stats(blocks, reps, seed)["variants"]
    keep = ("blocks", "hours", PRIMARY, "p", "p_holm", "reject")
    return {
        "block_rounds": rounds,
        "blocks": len(blocks),
        "variants": {
            v: {pair: {**{k: m[k] for k in keep}, "ci95": m["ci95"][PRIMARY]} for pair, m in by_pair.items()}
            for v, by_pair in stats.items()
        },
    }


def score_variants(
    paths: Sequence[str | Path],
    reps: int = REPS,
    seed: int = SEED,
    block_rounds: int = BLOCK_ROUNDS,
    part_of: tuple[int, int] | None = None,
    commit: str | None = None,
    window: tuple[int, int] | None = None,
    block_s: int | None = BLOCK_S,
    held_out: bool = False,
) -> dict[str, Any]:
    """``held_out``: the one scored run. Everything the prediction fixed must be as fixed (no
    part, the frozen replicates, seed and block, the window ``HELD_OUT``, a named commit, which
    the command line takes from the tag ``TAG``), or the call is refused; the output then
    carries ``held_out`` 1, which a frozen claim reads."""
    if held_out:
        fixed = (part_of, reps, seed, block_rounds, block_s, window)
        if fixed != (None, REPS, SEED, BLOCK_ROUNDS, BLOCK_S, HELD_OUT) or commit is None:
            raise ValueError("the held-out run takes no part, the frozen settings, the window and a commit")
    infos, blocks = load_blocks(paths, block_rounds, commit, window, block_s)
    if part_of is not None:
        blocks = part(blocks, *part_of)
    return {
        "version": VERSION,
        "held_out": 1 if held_out else 0,
        "family": list(FAMILY),
        "pairs": list(PAIRS),
        "primary": PRIMARY,
        "alpha": ALPHA,
        "hypotheses": len(FAMILY) * len(PAIRS),
        "reps": reps,
        "seed": seed,
        "block_rounds": block_rounds,
        "block_s": infos[0]["round_s"] * block_rounds,
        "part": list(part_of) if part_of is not None else None,
        "commit": commit,
        "window": list(window) if window is not None else None,
        "inputs": [{k: v for k, v in i.items() if k != "config"} for i in infos],
        "sessions": len(infos),
        "blocks": len(blocks),
        "hours": sum(b.hours for b in blocks),
        **family_stats(blocks, reps, seed),
        "sensitivity": (
            sensitivity(paths, reps, seed, block_rounds, commit, window, block_s) if part_of is None else None
        ),
    }


# ---- how the bands are set (development data only) -----------------------------------------------
BAND_KEYS = {"P": PRIMARY, "F": "fill_ratio"}  # claim prefix -> the statistic it bounds
BAND_STEP = 0.01  # bounds are rounded outward to this (bps, or a ratio)
VOID_MIN_HOURS = 24.0
WIDENED = ", widened to the development interval"
BAND_LOG = frozenset({"fill_ratio"})  # statistics whose band rules run on the logarithm


def _outward(lo: float, hi: float, step: float) -> tuple[float, float]:
    # 1e-9: a bound that is a whole number of steps but for float error stays where it is
    return (
        round(math.floor(lo / step + 1e-9) * step, 10),
        round(math.ceil(hi / step - 1e-9) * step, 10),
    )


def band(
    vals: Sequence[float],
    within: Sequence[float] | None = None,
    step: float = BAND_STEP,
    log: bool = False,
) -> tuple[float, float, str]:
    """(lo, hi, rule) from one statistic's values on the parts of the development data.

    Rule A (one sign, one size): every value has the same sign and the smallest magnitude is
    at least a quarter of the largest: from half the smallest magnitude to twice the largest,
    with that sign. Rule B (anything else): from the smallest value minus the range of the
    values to the largest plus that range. Both rounded outward to ``step``.

    ``within`` is the statistic's 95% interval on all the development data. No band is
    narrower than it: three parts that agree by chance would otherwise give a band finer than
    the data can measure. A band that had to grow says so in its rule name.

    ``log``: the rules are applied to the logarithms of the values (which must be positive) and
    the bounds taken back, for a ratio: "one sign" is then one side of 1, "half" and "twice"
    are of the distance from 1 in logarithms, and the range is a factor."""
    if log:
        vals = [math.log(v) for v in vals]
    lo, hi = min(vals), max(vals)
    mags = [abs(v) for v in vals]
    if (lo > 0 or hi < 0) and min(mags) >= 0.25 * max(mags):
        a, b = 0.5 * min(mags), 2 * max(mags)
        lo_b, hi_b, rule = (a, b, "A") if lo > 0 else (-b, -a, "A")
    else:
        lo_b, hi_b, rule = lo - (hi - lo), hi + (hi - lo), "B"
    if log:
        lo_b, hi_b = math.exp(lo_b), math.exp(hi_b)
    lo_r, hi_r = _outward(lo_b, hi_b, step)
    if within is not None:
        lo_w, hi_w = _outward(within[0], within[1], step)
        if lo_w < lo_r or hi_w > hi_r:
            return min(lo_r, lo_w), max(hi_r, hi_w), rule + WIDENED
    return lo_r, hi_r, rule


def bands_from_parts(parts: Sequence[dict[str, Any]], whole: dict[str, Any]) -> dict[str, Any]:
    """The bands file: for every variant and pair, a band on the primary statistic and one on
    the fill ratio, each from that statistic's values in the given ``score-variants`` outputs
    (the parts of the development data), and never narrower than its 95% interval in
    ``whole`` (the output for all the development data). The fill ratio's rules run on its
    logarithm. A statistic with no value in a part, or no interval on the whole, gets no band,
    and neither does a fill ratio that is zero in a part."""
    claims = []
    for v in FAMILY:
        for pair in PAIRS:
            for prefix, key in BAND_KEYS.items():
                vals = [p["variants"][v][pair][key] for p in parts]
                within = whole["variants"][v][pair]["ci95"][key]
                if any(x is None for x in vals) or within is None or None in within:
                    continue
                if key in BAND_LOG and min(vals) <= 0:
                    continue  # a part in which the variant did not trade: no ratio to take a logarithm of
                lo, hi, rule = band(vals, within, log=key in BAND_LOG)
                if lo == hi:
                    # three equal values: the variant never differed from its base, a band of
                    # no width would fail on any difference at all
                    raise ValueError(f"{v} on {pair}: {key} is {vals[0]} in every part, no band can be set")
                kind = "primary" if key == PRIMARY else "secondary"
                claims.append(
                    {
                        "id": f"{prefix}-{v}-{pair}",
                        "note": f"{kind}, rule {rule}" + (" (on the logarithm)" if key in BAND_LOG else ""),
                        "source": "variants",
                        "path": f"variants/{v}/{pair}/{key}",
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return {"version": VERSION, "claims": claims}


def void_bands() -> dict[str, Any]:
    """The void rule as a bands file: every variant on every pair needs ``VOID_MIN_HOURS`` of
    blocks that have it and its base (claims ``V-``), and a p-value, which exists only if both
    agents traded (claims ``D-``; a p-value is never below zero, so the claim asks only that
    there is one)."""
    hours = [
        {
            "id": f"V-{v}-{pair}",
            "note": f"void rule: at least {VOID_MIN_HOURS:g} h of blocks with the variant and its base",
            "source": "variants",
            "path": f"variants/{v}/{pair}/hours",
            "lo": VOID_MIN_HOURS,
        }
        for v in FAMILY
        for pair in PAIRS
    ]
    data = [
        {
            "id": f"D-{v}-{pair}",
            "note": "void rule: the comparison has a p-value (both agents traded)",
            "source": "variants",
            "path": f"variants/{v}/{pair}/p",
            "lo": 0.0,
        }
        for v in FAMILY
        for pair in PAIRS
    ]
    return {"version": f"{VERSION}-void", "claims": hours + data}


def protocol_bands() -> dict[str, Any]:
    """What the scored run must have been, as a bands file: graded like the void rule, so a run
    with other settings fails a frozen claim instead of being caught by a reader."""

    def claim(cid: str, note: str, path: str, lo: float, hi: float | None) -> dict[str, Any]:
        c: dict[str, Any] = {"id": cid, "note": note, "source": "variants", "path": path, "lo": lo}
        if hi is not None:
            c["hi"] = hi
        return c

    return {
        "version": f"{VERSION}-protocol",
        "claims": [
            claim(
                "H-held-out",
                "scored with --held-out: the tag's commit, the window [T, E), no part",
                "held_out",
                1,
                None,
            ),
            claim("H-reps", "bootstrap replicates", "reps", REPS, REPS),
            claim("H-seed", "bootstrap seed", "seed", SEED, SEED),
            claim("H-block", "seconds in a block", "block_s", BLOCK_S, BLOCK_S),
            claim("H-family", "comparisons in the Holm family", "hypotheses", 12, 12),
        ],
    }
