"""A forward-test session: records in, aggregate JSON lines out.

The output file holds only aggregates (paper P&L components, counts, feed health), never raw
market data: no prices, no order ids, no book levels. One line per round (``round_s`` of
receive time), flushed and fsynced after every round, so a killed job keeps every finished
round.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from bisect import bisect_right
from collections import Counter, deque
from pathlib import Path
from typing import IO, Any

from market_maker.bitstamp import (
    PAIRS,
    PARSE_ERRORS,
    ChainCheck,
    PairSpec,
    channel_pair,
    orders_channel,
    parse_record,
    parse_snapshot,
)
from market_maker.book import Book
from market_maker.config import Config, make_agents, make_fair
from market_maker.engine import PairEngine
from market_maker.events import Add, Change, Delete, Event, Gap, Side, Snapshot, Trade
from market_maker.stream import Reorder, Sequencer

DELAY_EDGES_MS = (0, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GITHUB_SHA", "unknown")


def compare_books(book: Book, snap: Snapshot, top: int = 10) -> dict[str, float]:
    """How well the rebuilt book matches a later REST snapshot (aggregates only)."""
    ref = Book()
    ref.load(snap)
    out: dict[str, float] = {}
    for side, name in ((Side.BID, "bid"), (Side.ASK, "ask")):
        theirs = ref.depth(side, top)
        same = sum(book.level_qty(side, px) == q for px, q in theirs)
        out[f"top{top}_{name}_qty_match"] = same / max(1, len(theirs))
    levels = 0
    same_all = 0
    for side in (Side.BID, Side.ASK):
        for px, lvl in ref.levels[side].items():
            levels += 1
            same_all += book.level_qty(side, px) == lvl.qty
    out["all_levels_qty_match"] = same_all / max(1, levels)
    ids_mine, ids_ref = set(book.orders), set(ref.orders)
    union = ids_mine | ids_ref
    out["order_id_jaccard"] = len(ids_mine & ids_ref) / max(1, len(union))
    out["best_match"] = float(book.best_bid() == ref.best_bid() and book.best_ask() == ref.best_ask())
    return out


class LaggedBook:
    """A second copy of the book that applies the same events ``lag_us`` behind the stream, so
    a REST snapshot that arrives a second or two after its own exchange time can be compared
    with the rebuilt book at exactly that time."""

    def __init__(self, lag_us: int = 10_000_000) -> None:
        self.book = Book()
        self.lag_us = lag_us
        self.queue: deque[Add | Change | Delete | Snapshot | Gap] = deque()
        self.synced = False
        self.ts = 0

    def _apply(self, e: Add | Change | Delete | Snapshot | Gap) -> None:
        if isinstance(e, Gap):
            self.synced = False
            return
        if isinstance(e, Snapshot):
            self.book.load(e)
            self.synced, self.ts = True, e.ts
            return
        if not self.synced:
            return
        if e.ts > self.ts:
            self.book.settle()
            self.ts = e.ts
        if isinstance(e, Add):
            self.book.add(e)
        elif isinstance(e, Change):
            self.book.change(e)
        else:
            self.book.delete(e)

    def push(self, e: Add | Change | Delete | Snapshot | Gap, now_ts: int) -> None:
        self.queue.append(e)
        self.advance_to(now_ts - self.lag_us)

    def advance_to(self, ts: int) -> None:
        q = self.queue
        while q and (isinstance(q[0], (Gap, Snapshot)) or q[0].ts <= ts):
            self._apply(q.popleft())

    def state_at(self, ts: int) -> Book | None:
        """The book after every event at or before ``ts``; None if already past or unsynced."""
        if self.ts > ts:
            return None
        self.advance_to(ts)
        if not self.synced or self.ts > ts:
            return None
        self.book.settle()
        return self.book


class Session:
    def __init__(
        self,
        cfg: Config,
        out: str | Path | None,
        meta: dict[str, Any] | None = None,
        specs: dict[str, PairSpec] | None = None,
    ) -> None:
        self.cfg = cfg
        self.specs = specs or {p: PAIRS[p] for p in cfg.pairs}
        self.engines = {}
        for p in cfg.pairs:
            fair = make_fair(cfg, p)
            self.engines[p] = PairEngine(
                p, self.specs[p].price_decimals, make_agents(cfg, p, fair), list(fair.values())
            )
        self.seqs = {p: Sequencer() for p in cfg.pairs}
        self.reorder = {p: Reorder(round(cfg.reorder_ms * 1000)) for p in cfg.pairs}
        self.parse_errors: Counter[str] = Counter()
        self.off_grid_deletes: Counter[str] = Counter()
        self.lagged = {p: LaggedBook() for p in cfg.pairs}
        self.checks: dict[str, list[dict[str, float]]] = {p: [] for p in cfg.pairs}
        # REST snapshots waiting until the lagged book reaches their exchange time. A reply
        # can be handled before feed messages that were sent earlier (a busy host reads the
        # two connections in any order), so the comparison waits for the stream.
        self.pending_checks: dict[str, deque[Snapshot]] = {p: deque() for p in cfg.pairs}
        self.checks_skipped: Counter[str] = Counter()  # the stream was unsynced at that time
        self.delay_hist: dict[str, list[int]] = {p: [0] * (len(DELAY_EDGES_MS) + 1) for p in cfg.pairs}
        self.feed: Counter[str] = Counter()
        self.chain = ChainCheck()
        self.gap_reasons: dict[str, Counter[str]] = {p: Counter() for p in cfg.pairs}
        self.first_r = 0
        self.last_r = 0
        self.next_round = 0
        self.rounds = 0
        self._cpu0 = time.process_time()
        self._out: IO[str] | None = None
        if out is not None:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            self._out = open(out, "a")  # noqa: SIM115
            self._write(
                {
                    "kind": "header",
                    "config": cfg.to_json(),
                    "commit": git_commit(),
                    "python": platform.python_version(),
                    "host": platform.platform(),
                    "started_unix": time.time(),
                    **(meta or {}),
                }
            )

    # ---------------------------------------------------------------------------------------
    def _write(self, obj: dict[str, Any]) -> None:
        if self._out is None:
            return
        self._out.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self._out.flush()
        os.fsync(self._out.fileno())

    def feed_record(self, rec: dict[str, Any]) -> None:
        r = int(rec["r"])
        if not self.first_r:
            self.first_r = r
            self.next_round = r + self.cfg.round_s * 1_000_000
        self.last_r = r
        self.feed["records"] += 1
        self._release(r)  # the arrival clock moved: hand over the events that are now due
        if rec["c"] == "check":
            pair = rec["pair"]
            if pair in self.engines:
                self.pending_checks[pair].append(parse_snapshot(json.loads(rec["m"]), self.specs[pair]))
            return
        if rec["c"] == "ws":
            # counted here too, so a replay reports the same chain numbers as the live run
            self.chain.broke(json.loads(rec["m"]))
        refused = False
        try:
            pair, ev = parse_record(rec, self.specs)
        except PARSE_ERRORS:
            # A message the parser refuses must not end the session. The pair's book can no
            # longer be trusted, so the pair starts over as after a gap (the live client
            # writes a gap line and fetches a new snapshot; a replay waits for the next one).
            # Only that pair: the other pair's book and the chain are untouched. In a live
            # run the client's gap line comes first, so the pair's sequencer counts two gaps
            # for the one incident; `parse_errors` and the gap reasons count it once.
            # Anything else the parser refuses (a REST body, an unknown record kind) is raised:
            # the live client checks a REST body before it records it.
            pair = channel_pair(json.loads(rec["m"]).get("channel", "")) if rec["c"] == "ws" else None
            if pair is None or pair not in self.engines:
                raise
            self.parse_errors[pair] += 1
            ev, refused = Gap(0, "parse_error"), True
        if ev is None:
            return
        targets = list(self.engines) if (pair is None and isinstance(ev, Gap)) else [pair]
        if isinstance(ev, Gap) and pair is None:
            self.chain.reset()  # reconnect: every channel starts a new chain
        for p in targets:
            if p is None or p not in self.engines:
                continue
            if isinstance(ev, Gap) and not refused:
                self.gap_reasons[p][ev.reason] += 1
            if isinstance(ev, Delete) and not ev.px_exact:
                self.off_grid_deletes[p] += 1
            self._deliver(p, ev, r)
        self._release(r)
        if r >= self.next_round:
            self.write_round()
            while self.next_round <= r:
                self.next_round += self.cfg.round_s * 1_000_000

    def _release(self, r: int | None) -> None:
        """Hands the engines the events that are due at arrival time ``r`` (None: all)."""
        for p, ro in self.reorder.items():
            for ev, arrived in ro.release(r):
                self._apply(p, ev, arrived)

    def _deliver(self, p: str, ev: Event, r: int) -> None:
        """One parsed event, arrived at ``r``: through the pair's sequencer, then order
        messages and prints wait in the reorder buffer. A snapshot or a gap resets the book,
        so whatever is still waiting goes ahead of it."""
        for e in self.seqs[p].push(ev):
            if isinstance(e, (Add, Change, Delete, Trade)):
                self.reorder[p].push(e, r)
            else:
                for held, arrived in self.reorder[p].release(None):
                    self._apply(p, held, arrived)
                self._apply(p, e, r)

    def _apply(self, p: str, e: Event, r: int) -> None:
        """One event, in exchange-time order, into the pair's checks, lagged book and engine."""
        eng = self.engines[p]
        lag = self.lagged[p]
        if isinstance(e, (Add, Change, Delete, Trade)):
            d_ms = (r - e.ts) / 1000
            self.delay_hist[p][bisect_right(DELAY_EDGES_MS, d_ms)] += 1
        now = max(eng.ts, getattr(e, "ts", 0))
        self._run_checks(p, now - lag.lag_us)
        if not isinstance(e, Trade):
            lag.push(e, now)
        eng.on_event(e)

    def _run_checks(self, pair: str, upto: int | None) -> None:
        """Compare the snapshots whose exchange time the lagged book is about to pass
        (``upto``; None at the end of the session: all of them)."""
        pending = self.pending_checks[pair]
        while pending and (upto is None or pending[0].ts <= upto):
            snap = pending.popleft()
            book = self.lagged[pair].state_at(snap.ts)
            if book is None:
                self.checks_skipped[pair] += 1
            else:
                self.checks[pair].append(compare_books(book, snap))

    def feed_stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "records": self.feed["records"],
            "wall_s": (self.last_r - self.first_r) / 1e6,
            "cpu_s": time.process_time() - self._cpu0,
            "delay_ms_edges": list(DELAY_EDGES_MS),
            "pairs": {},
        }
        for p in self.engines:
            ch = self.checks[p]
            agg = {k: sum(c[k] for c in ch) / len(ch) for k in ch[0]} if ch else {}
            agg["n"] = len(ch)
            if ch:
                agg["min_order_id_jaccard"] = min(c["order_id_jaccard"] for c in ch)
                agg["exact"] = sum(all(v == 1.0 for v in c.values()) for c in ch)
            agg["skipped"] = self.checks_skipped[p]
            out["pairs"][p] = {
                "sequencer": dict(self.seqs[p].stats),
                "reorder": {k: self.reorder[p].stats[k] for k in ("events", "moved", "late")},
                "parse_errors": self.parse_errors[p],
                "off_grid_delete_prices": self.off_grid_deletes[p],
                "gaps": dict(self.gap_reasons[p]),
                "chain": {
                    "checked": self.chain.checked[orders_channel(p)],
                    "breaks": self.chain.breaks[orders_channel(p)],
                    "unchecked": self.chain.unchecked[orders_channel(p)],
                },
                "delay_hist": self.delay_hist[p],
                "book_checks": agg,
            }
        return out

    def write_round(self, kind: str = "round", final: bool = False) -> dict[str, Any]:
        self.rounds += 1
        obj = {
            "kind": kind,
            "round": self.rounds,
            "r": self.last_r,
            "feed": self.feed_stats(),
            "pairs": {p: e.report(final=final) for p, e in self.engines.items()},
        }
        self._write(obj)
        return obj

    def close(self, reason: str = "end") -> dict[str, Any]:
        self._release(None)
        for p, e in self.engines.items():
            e.flush()
            self._run_checks(p, None)
        obj = self.write_round("final", final=True)
        self._write({"kind": "end", "reason": reason, "ended_unix": time.time()})
        if self._out is not None:
            self._out.close()
            self._out = None
        return obj
