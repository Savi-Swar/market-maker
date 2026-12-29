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
