"""Local raw-data store for phase 2: guarded recording and an honest coverage log.

Raw market data is private research data (DECISIONS D-2): it stays on this machine, outside
every git repository, and is never uploaded, committed or put in an artifact.

Recording runs only while every guard holds, checked before each span and every ``guard_s``
seconds during it:

- on AC power (``pmset``); unknown power counts as not on AC
- lid open (``ioreg``)
- free disk at or above ``min_free_bytes`` (other sessions share the disk)
- store size below ``cap_bytes`` (minus a margin for the block being written)

When a guard fails the span ends cleanly (file closed, coverage line written) and the
recorder waits, polling, until the guards hold again. A sleep (the process was frozen) is
detected by the jump in wall time and also ends the span.

Layout under the root: ``raw/YYYY/MM/DD/<utc start>.mmz`` (compact.py; one file per hour
within a span) and ``coverage.jsonl`` (one line per span and per pause). Each span starts
with a ``gap`` line, so files read in order reset the book at every span boundary. Reading the
store as a directory (``recorder.read_records``) takes only the files with a ``file`` line,
in the order written: a file that was never closed is not used.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import shutil
import subprocess
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from market_maker.compact import SUFFIX, CompactWriter

GB = 10**9
GIB = 2**30
MARGIN_BYTES = 64 * 2**20  # headroom under the cap for the block in memory

RunLive = Callable[..., Awaitable[dict[str, int]]]


def mac_power() -> str:
    """ "ac", "battery" or "unknown" (not a Mac, or pmset failed)."""
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    first = out.splitlines()[0] if out else ""
    if "'AC Power'" in first:
        return "ac"
    if "'Battery Power'" in first:
        return "battery"
    return "unknown"


def mac_lid_closed() -> bool | None:
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if '"AppleClamshellState"' in line:
            return line.strip().endswith("Yes")
    return None


def free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def now_us() -> int:
    return time.time_ns() // 1000


@dataclass(frozen=True, slots=True)
class Limits:
    cap_bytes: int = 15 * GB
    min_free_bytes: int = 20 * GIB
    allow_unknown_power: bool = False


@dataclass
class Probes:
    power: Callable[[], str] = mac_power
    lid_closed: Callable[[], bool | None] = mac_lid_closed
    free: Callable[[Path], int] = free_bytes
    clock: Callable[[], int] = now_us


def inside_git_repo(path: Path) -> Path | None:
    p = path.resolve()
    for d in (p, *p.parents):
        if (d / ".git").exists():
            return d
    return None


@dataclass
class Store:
    root: Path
    limits: Limits = field(default_factory=Limits)
    probes: Probes = field(default_factory=Probes)

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser()
        repo = inside_git_repo(self.root)
        if repo is not None:
            raise ValueError(f"{self.root} is inside the git repository {repo}: raw data stays outside git")
        (self.root / "raw").mkdir(parents=True, exist_ok=True)
        self.coverage_path = self.root / "coverage.jsonl"

    # ---- guards --------------------------------------------------------------------------
    def used_bytes(self) -> int:
        return sum(p.stat().st_size for p in (self.root / "raw").rglob("*") if p.is_file())

    def blocked(self, used: int | None = None) -> str | None:
        """The first guard that fails, or None if recording may run."""
        power = self.probes.power()
        if power == "battery":
            return "battery"
        if power != "ac" and not self.limits.allow_unknown_power:
            return "power_unknown"
        # An unknown lid state (None: a Mac with no lid, or ioreg failed) counts as open, unlike
        # unknown power: nothing is lost by it, because a sleep is caught by the wall-clock jump
        # in ``_Span.stop`` and ends the span, while recording on battery would drain the Mac.
        if self.probes.lid_closed():
            return "lid_closed"
        if self.probes.free(self.root) < self.limits.min_free_bytes:
            return "disk_floor"
        if (self.used_bytes() if used is None else used) >= self.limits.cap_bytes - MARGIN_BYTES:
            return "store_cap"
        return None

    # ---- files ---------------------------------------------------------------------------
    def new_path(self, t_us: int) -> Path:
        tm = time.gmtime(t_us / 1e6)
        d = self.root / "raw" / time.strftime("%Y/%m/%d", tm)
        d.mkdir(parents=True, exist_ok=True)
        base = time.strftime("%Y%m%dT%H%M%S", tm)
        p = d / f"{base}{SUFFIX}"
        n = 1
        while p.exists():
            p = d / f"{base}_{n}{SUFFIX}"  # "_" sorts after ".", so name order stays time order
            n += 1
        return p

    def files(self) -> list[Path]:
        return sorted((self.root / "raw").rglob(f"*{SUFFIX}"))

    def log(self, obj: dict[str, Any]) -> None:
        with open(self.coverage_path, "a") as f:
            f.write(json.dumps(obj, separators=(",", ":")) + "\n")

    def coverage_lines(self) -> Iterator[dict[str, Any]]:
        if not self.coverage_path.exists():
            return
        with open(self.coverage_path) as f:
            for line in f:
                if not line.endswith("\n"):
                    break  # a recorder is in the middle of writing this line
                if line.strip():
                    yield json.loads(line)


# ---- recording loop --------------------------------------------------------------------------
class _Span:
    """One unbroken stretch of recording: its files, counts and the reason it ended."""

    def __init__(
        self,
        store: Store,
        start: int,
        rotate_s: float,
        guard_s: float,
        should_quit: Callable[[], bool] | None,
    ) -> None:
        self.store = store
        self.start = start
        self.rotate_us = int(rotate_s * 1e6)
        self.guard_us = int(guard_s * 1e6)
        self.should_quit = should_quit
        self.base_used = store.used_bytes()
        self.files: list[str] = []
        self.closed_bytes = 0
        self.records = 0
        self.last_r = start
        self.next_rotate = start + self.rotate_us
        self.last_guard = start
        self.last_poll = start
        self.reason: str | None = None
        self.file_first = start
        self.file_records = 0
        self.writer = self._open(start)
        # written first, so a span that never ends (kill -9, power loss) is still on record
        store.log({"kind": "open", "start_us": start})
        self.on_record({"r": start, "c": "gap", "pair": None, "m": "recorder_start"})

    def _open(self, t: int) -> CompactWriter:
        path = self.store.new_path(t)
        self.files.append(str(path.relative_to(self.store.root)))
        self.file_first = t
        self.file_records = 0
        return CompactWriter(path)

    def close(self) -> None:
        """Closes the current file and puts it on record (once per file: at rotation and at the end)."""
        self.writer.close()
        self.closed_bytes += self.writer.bytes_written
        self.store.log(
            {
                "kind": "file",
                "span_start_us": self.start,
                "path": self.files[-1],
                "first_us": self.file_first,
                "last_us": self.last_r,
                "records": self.file_records,
                "bytes": self.writer.bytes_written,
            }
        )

    def on_record(self, rec: dict[str, Any]) -> None:
        r = int(rec["r"])
        if r >= self.next_rotate:
            self.close()
            self.writer = self._open(r)
            self.next_rotate = r + self.rotate_us
        self.writer.write(rec)
        self.records += 1
        self.file_records += 1
        self.last_r = r

    def stop(self) -> bool:
        """Polled by the client between messages (and at least every few seconds)."""
        if self.reason is not None:
            return True
        t = self.store.probes.clock()
        if self.should_quit is not None and self.should_quit():
            self.reason = "quit"
        elif t - self.last_poll > 120_000_000:
            self.reason = "sleep"  # the process was frozen: the Mac slept
        elif t - self.last_guard >= self.guard_us:
            self.last_guard = t
            self.reason = self.store.blocked(self.base_used + self.closed_bytes + self.writer.bytes_written)
        self.last_poll = t
        return self.reason is not None


async def record(
    store: Store,
    pairs: list[str],
    stop_at_us: int,
    run: RunLive,
    check_s: float = 900.0,
    rotate_s: float = 3600.0,
    guard_s: float = 30.0,
    pause_poll_s: float = 60.0,
    should_quit: Callable[[], bool] | None = None,
) -> dict[str, int]:
    """Record spans until ``stop_at_us`` (or ``should_quit``). Returns totals."""
    clock = store.probes.clock
    totals = {"spans": 0, "records": 0, "bytes": 0, "pauses": 0}
    paused_for: str | None = None

    def quitting() -> bool:
        return clock() >= stop_at_us or (should_quit is not None and should_quit())

    while not quitting():
        why = store.blocked()
        if why is not None:
            if why != paused_for:
                store.log({"kind": "pause", "t_us": clock(), "reason": why})
                totals["pauses"] += 1
                paused_for = why
            await asyncio.sleep(pause_poll_s)
            continue
        paused_for = None

        span = _Span(store, clock(), rotate_s, guard_s, should_quit)
        client: dict[str, int] = {}
        error: str | None = None
        try:
            client = await run(pairs, span.on_record, stop_at_us, check_s=check_s, stop=span.stop)
        except Exception as e:  # network or venue error: end the span, log it, try again
            error = f"{type(e).__name__}: {e}"[:200]
        finally:
            span.close()
        # after a sleep the clock has jumped: the span really ended at its last record
        end = max(span.last_r, span.start) if span.reason == "sleep" else clock()
        store.log(
            {
                "kind": "span",
                "start_us": span.start,
                "end_us": end,
                "reason": "error" if error else (span.reason or "end"),
                "error": error,
                "records": span.records,
                "bytes": span.closed_bytes,
                "files": span.files,
                "pairs": pairs,
                "client": client,
            }
        )
        totals["spans"] += 1
        totals["records"] += span.records
        totals["bytes"] += span.closed_bytes
        if error is not None:
            await asyncio.sleep(min(pause_poll_s, 30.0))
    return totals


# ---- coverage --------------------------------------------------------------------------------
def coverage_summary(lines: list[dict[str, Any]], min_gap_s: float = 1.0) -> dict[str, Any]:
    """Hours recorded per UTC day, the gaps between spans, and the longest unbroken span.

    A train/test split must not put a test window across a gap: pick windows inside ``spans``.
    Reconnects inside a span (a few seconds each) are counted per span in ``reconnects``.

    A span with an ``open`` line and no ``span`` line never ended cleanly (it is still running,
    or the process was killed or lost power). It is counted up to the end of its last closed
    file, with the reason ``unterminated``; its last, partly written file is not counted.
    """
    spans = [x for x in lines if x.get("kind") == "span"]
    ended = {int(s["start_us"]) for s in spans}
    for o in lines:
        start = int(o.get("start_us", 0))
        if o.get("kind") != "open" or start in ended:
            continue
        fs = [x for x in lines if x.get("kind") == "file" and int(x["span_start_us"]) == start]
        spans.append(
            {
                "kind": "span",
                "start_us": start,
                "end_us": max((int(x["last_us"]) for x in fs), default=start),
                "reason": "unterminated",
                "records": sum(int(x["records"]) for x in fs),
                "bytes": sum(int(x["bytes"]) for x in fs),
                "files": [x["path"] for x in fs],
                "client": {},
            }
        )
    spans.sort(key=lambda x: int(x["start_us"]))
    pauses = sorted((x for x in lines if x.get("kind") == "pause"), key=lambda x: int(x["t_us"]))
    days: dict[str, float] = {}
    for s in spans:
        a, b = int(s["start_us"]), int(s["end_us"])
        while a < b:
            day_end = (a // 86_400_000_000 + 1) * 86_400_000_000
            c = min(b, day_end)
            key = time.strftime("%Y-%m-%d", time.gmtime(a / 1e6))
            days[key] = days.get(key, 0.0) + (c - a) / 3.6e9
            a = c
    gaps = []
    for prev, nxt in itertools.pairwise(spans):
        a, b = int(prev["end_us"]), int(nxt["start_us"])
        if (b - a) / 1e6 >= min_gap_s:
            why = [p["reason"] for p in pauses if a <= int(p["t_us"]) <= b]
            gaps.append(
                {
                    "from_us": a,
                    "to_us": b,
                    "hours": (b - a) / 3.6e9,
                    "after": prev["reason"],
                    "paused_for": why,
                }
            )
    hours = [(int(s["end_us"]) - int(s["start_us"])) / 3.6e9 for s in spans]
    return {
        "spans": [
            {
                "start_us": int(s["start_us"]),
                "end_us": int(s["end_us"]),
                "hours": h,
                "reason": s["reason"],
                "records": s["records"],
                "reconnects": int(s.get("client", {}).get("gaps", 0)),
                "chain_breaks": int(s.get("client", {}).get("chain_breaks", 0)),
            }
            for s, h in zip(spans, hours, strict=True)
        ],
        "hours_by_utc_day": days,
        "gaps": gaps,
        "total_hours": sum(hours),
        "longest_span_hours": max(hours, default=0.0),
        "bytes": sum(int(s["bytes"]) for s in spans),
        "records": sum(int(s["records"]) for s in spans),
    }


# ---- snapshots -------------------------------------------------------------------------------
_TIME_KEY = {"open": "start_us", "span": "start_us", "file": "span_start_us", "pause": "t_us"}


def snapshot(src: str | Path, out: str | Path, ranges: list[tuple[int, int]]) -> dict[str, Any]:
    """Copy the spans of a store that started inside ``ranges`` into a new store at ``out``.

    A frozen phase 2 split names its data this way: ``ranges`` are ``[from_us, until_us)`` on a
    span's start, so a span is taken whole or not at all (rows never start inside a span, whose
    book snapshot is at its start). Each coverage line is kept, verbatim and in order, if its
    span started in a range (``open``, ``span``, ``file``) or, for a ``pause``, if it happened in
    one; a blank line is dropped, a last line with no newline is still being written and ends
    the log, and any other kind of line is refused. The files those lines name are hard-linked
    (they are write-once), and a ``file`` line's size must match. ``out`` must be new or empty
    and outside git, like every store. Returns what was taken."""
    src, out = Path(src).expanduser(), Path(out).expanduser()
    if not ranges or any(a >= b for a, b in ranges):
        raise ValueError(f"snapshot: each range needs from < until: {ranges}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"snapshot: {out} is not empty")
    if inside_git_repo(out) is not None:
        raise ValueError(f"snapshot: {out} is inside a git repository: raw data stays outside git")
    log = src / "coverage.jsonl"
    if not log.is_file():
        raise ValueError(f"snapshot: {src} has no coverage.jsonl, so it is not a store")
    kept: list[str] = []
    paths: dict[str, int | None] = {}
    starts: set[int] = set()
    with open(log) as f:
        for line in f:
            if not line.endswith("\n"):
                break
            if not line.strip():
                continue
            o = json.loads(line)
            key = _TIME_KEY.get(o.get("kind"))
            if key is None:
                raise ValueError(f"snapshot: unknown coverage line {line.strip()[:80]}")
            t = int(o[key])
            if not any(a <= t < b for a, b in ranges):
                continue
            kept.append(line)
            if o["kind"] != "pause":
                starts.add(t)
            if o["kind"] == "file":
                paths[str(o["path"])] = int(o["bytes"])
            for p in o.get("files", []) if o["kind"] == "span" else []:
                paths.setdefault(str(p), None)
    for p, size in paths.items():
        rel = Path(p)
        if rel.is_absolute() or rel.parts[:1] != ("raw",) or ".." in rel.parts:
            raise ValueError(f"snapshot: {p} is not a path under raw/")
        if not (src / rel).is_file():
            raise ValueError(f"snapshot: {p} is in the log but not in the store")
        if size is not None and (src / rel).stat().st_size != size:
            raise ValueError(f"snapshot: {p} is {(src / rel).stat().st_size} bytes, the log says {size}")
    (out / "raw").mkdir(parents=True, exist_ok=True)
    for p in paths:
        (out / p).parent.mkdir(parents=True, exist_ok=True)
        (out / p).hardlink_to(src / p)
    with open(out / "coverage.jsonl", "w") as f:
        f.writelines(kept)
    return {
        "spans": len(starts),
        "lines": len(kept),
        "files": len(paths),
        "bytes": sum((src / p).stat().st_size for p in paths),
    }
