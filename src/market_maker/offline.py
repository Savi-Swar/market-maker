"""Grade phase 2's offline numbers (the JSON that ``eval-seq`` and ``baseline`` print) against
a frozen bands file.

Bands file: ``{"version": ..., "claims": [...]}``. Each claim has an ``id``, a ``source`` (the
name an output was given on the command line), a ``path`` into that output (keys joined by
``/``, e.g. ``horizons/10s/seq_minus_ridge_r2``), and ``lo`` and/or ``hi`` (inclusive); a
``note`` is free text. A claim whose source was not given, whose path is not in the output, or
whose value is not finite is graded ``no_data``, never pass. A path that ends on a block or a
flag instead of a number is an error of the bands file, and so is any other key.
"""

from __future__ import annotations

import math
from typing import Any

CLAIM_KEYS = {"id", "note", "source", "path", "lo", "hi"}


def check_offline_bands(bands: dict[str, Any]) -> None:
    """Refuse a bands file the grader would not read exactly as written."""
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
        extra = sorted(set(c) - CLAIM_KEYS)
        if extra:
            raise ValueError(f"bands: claim {cid}: unknown keys {extra}")
        missing = [k for k in ("source", "path") if not isinstance(c.get(k), str) or not c[k]]
        if missing:
            raise ValueError(f"bands: claim {cid}: missing {missing}")
        bounds = [c[k] for k in ("lo", "hi") if c.get(k) is not None]
        if not bounds:
            raise ValueError(f"bands: claim {cid}: no bound (lo or hi)")
        if any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds):
            raise ValueError(f"bands: claim {cid}: a bound is not a number")
        if len(bounds) == 2 and bounds[0] > bounds[1]:
            raise ValueError(f"bands: claim {cid}: lo is above hi")


def lookup(doc: Any, claim: dict[str, Any]) -> float | None:
    """The number at the claim's path, or None if the path is not there or the value is not
    finite. A path that ends on anything but a number raises."""
    v = doc
    for key in claim["path"].split("/"):
        if not isinstance(v, dict) or key not in v:
            return None
        v = v[key]
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"bands: claim {claim['id']}: {claim['path']} is not a number in {claim['source']}")
    return float(v) if math.isfinite(v) else None


def grade_offline(sources: dict[str, Any], bands: dict[str, Any]) -> dict[str, Any]:
    """Grade the named outputs against a bands file (``check_offline_bands`` runs first)."""
    check_offline_bands(bands)
    results = []
    for c in bands["claims"]:
        val = lookup(sources[c["source"]], c) if c["source"] in sources else None
        ok = (
            None
            if val is None
            else (c.get("lo") is None or val >= c["lo"]) and (c.get("hi") is None or val <= c["hi"])
        )
        results.append(
            {
                "id": c["id"],
                "source": c["source"],
                "path": c["path"],
                "value": val,
                "lo": c.get("lo"),
                "hi": c.get("hi"),
                "result": "no_data" if ok is None else ("pass" if ok else "fail"),
            }
        )
    return {
        "claims": results,
        "passed": sum(r["result"] == "pass" for r in results),
        "failed": sum(r["result"] == "fail" for r in results),
        "no_data": sum(r["result"] == "no_data" for r in results),
        "total": len(results),
    }


ROW_KEYS = ("x", "y", "ts", "seg")
META_KEYS = ("x_names", "y_names", "cfg")


def select_rows(files: list[Any], ranges: list[tuple[int, int]]) -> dict[str, Any]:
    """The rows of one or more feature files (``features`` output, in time order) whose sample
    time is in one of ``ranges`` (``[from_us, until_us)``), joined in the order given.

    This is how a frozen split keeps exactly its rows: each row keeps its features, labels and
    time; a later file's segment numbers are moved past the earlier ones', so no window can
    join two files. Files made with other features or another config, rows out of time order
    (within or across files), a missing array and an empty range are refused."""
    import numpy as np

    if not files:
        raise ValueError("select-rows: no input")
    if not ranges or any(a >= b for a, b in ranges):
        raise ValueError(f"select-rows: each range needs from < until: {ranges}")
    for i, f in enumerate(files):
        missing = [k for k in ROW_KEYS + META_KEYS if k not in f]
        if missing:
            raise ValueError(f"select-rows: input {i} has no {missing}")
        if any(not np.array_equal(f[k], files[0][k]) for k in META_KEYS):
            raise ValueError(f"select-rows: input {i} was made with other features or another config")
    parts: dict[str, list[Any]] = {k: [] for k in ROW_KEYS}
    offset = 0
    for f in files:
        ts = np.asarray(f["ts"])
        keep = np.zeros(len(ts), dtype=bool)
        for a, b in ranges:
            keep |= (ts >= a) & (ts < b)
        for k in ROW_KEYS:
            v = np.asarray(f[k])[keep]
            parts[k].append(v + offset if k == "seg" else v)
        seg = np.asarray(f["seg"])
        offset += int(seg.max()) + 1 if len(seg) else 0
    out = {k: np.concatenate(parts[k]) for k in ROW_KEYS}
    if np.any(np.diff(out["ts"]) <= 0):
        raise ValueError("select-rows: rows out of time order")
    out.update({k: files[0][k] for k in META_KEYS})
    return out
