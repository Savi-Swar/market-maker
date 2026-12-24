"""Turn one pair's raw event stream into a clean, book-consistent stream.

The live client subscribes first, then fetches a REST snapshot, so order events that arrive
before the snapshot must be buffered and replayed on top of it. The sequencer:

- starts in SYNCING and buffers every order or trade event;
- on a Snapshot, checks that the buffer reaches back to the snapshot (its first order message
  is at or before the snapshot's exchange time; a print does not count, because a print can
  arrive late and says nothing about which order messages were received; Bitstamp's REST book is served about a second old, so
  a snapshot taken right after subscribing can predate the stream and leave a hole). A
  snapshot that is too old is refused and the sequencer keeps waiting (the client retries).
  A valid one is emitted, then the buffered events at or after its exchange time (the book
  applies them idempotently), and the sequencer goes LIVE;
- ignores sync snapshots while LIVE, and drops an event older than the snapshot it is built
  on that is delivered after it (the snapshot already holds it);
- on a Gap, emits the Gap and goes back to SYNCING (the client fetches a new snapshot).

The sequencer emits events in the order it is given them and counts out-of-order exchange
timestamps. Putting the two channels of a pair back into exchange-time order is the job of
``Reorder``, which the session runs after it.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any

from market_maker.bitstamp import PARSE_ERRORS, PairSpec, channel_pair, parse_record
from market_maker.events import Add, Change, Delete, Event, Gap, Snapshot, Trade

Market = Add | Change | Delete | Trade


class Reorder:
    """Puts one pair's order messages and prints back into exchange-time order.

    The venue sends them on two channels, and a print often arrives after order messages with
    a later exchange timestamp (first two recorded hours, 2026-12-24: 29% of BTC prints and
    23% of ETH prints, by 8 ms at the median and 168 ms at most). A model that reads price
    levels then sees the level shrink first and the print later, and counts the same
    execution twice.

    Each event is held until ``hold_us`` of arrival time has passed, then released smallest
    exchange timestamp first. Inside one timestamp the prints go first (a print is the cause
    of the order messages around it, and the venue delivers the two in either order), then
    the order messages in arrival order. An event that arrives after a later one has left
    is released when its own hold ends and counted as ``late``. ``hold_us`` of 0 passes
    events through in arrival order.
    """

    def __init__(self, hold_us: int) -> None:
        self.hold_us = hold_us
        self._heap: list[tuple[int, int, int, int, Market]] = []
        self._seq = 0
        self._last_ts = 0
        self._max_seq = -1
        self.stats: Counter[str] = Counter()

    def push(self, ev: Market, r: int) -> None:
        """``r`` is the arrival time on the local clock, in microseconds."""
        heapq.heappush(self._heap, (ev.ts, 0 if isinstance(ev, Trade) else 1, self._seq, r, ev))
        self._seq += 1

    def release(self, r: int | None) -> Iterator[tuple[Market, int]]:
        """Events due at arrival time ``r`` (None: all of them), each with its own arrival time."""
        while self._heap and (r is None or self._heap[0][3] + self.hold_us <= r):
            ts, _, seq, arrived, ev = heapq.heappop(self._heap)
            self.stats["events"] += 1
            if ts < self._last_ts:
                self.stats["late"] += 1  # its place in exchange time had already gone by
            else:
                self._last_ts = ts
            if seq < self._max_seq:
                self.stats["moved"] += 1  # released after an event that arrived later
            else:
                self._max_seq = seq
            yield ev, arrived

    def __len__(self) -> int:
        return len(self._heap)


class Sequencer:
    def __init__(self, max_buffer: int = 2_000_000) -> None:
        self.live = False
        self.buffer: list[Event] = []
        self.max_buffer = max_buffer
        self.last_ts = 0
        self.snap_ts = 0  # exchange time of the snapshot the stream is built on
        self.stats: Counter[str] = Counter()

    def push(self, ev: Event) -> Iterator[Event]:
        if isinstance(ev, Gap):
            self.live = False
            self.buffer.clear()
            self.stats["gaps"] += 1
            yield Gap(max(ev.ts, self.last_ts), ev.reason)
            return
        if isinstance(ev, Snapshot):
            if self.live:
                self.stats["snapshots_ignored_live"] += 1
                return
            first = next((e for e in self.buffer if not isinstance(e, Trade)), None)
            if first is None or first.ts > ev.ts:
                self.stats["snapshots_too_old"] += 1
                return
            self.stats["snapshots"] += 1
            yield ev
            self.last_ts = max(self.last_ts, ev.ts)
            kept = [e for e in self.buffer if e.ts >= ev.ts]
            self.stats["buffer_dropped"] += len(self.buffer) - len(kept)
            self.stats["buffer_replayed"] += len(kept)
            self.buffer.clear()
            self.live = True
            self.snap_ts = ev.ts
            for e in kept:
                yield from self._emit(e)
            return
        if not self.live:
            if len(self.buffer) >= self.max_buffer:
                raise RuntimeError("sequencer buffer overflow while waiting for a snapshot")
            self.buffer.append(ev)
            return
        if ev.ts < self.snap_ts:
            # sent before the snapshot was taken and delivered after it: already in the book
            self.stats["stale_dropped"] += 1
            return
        yield from self._emit(ev)

    def _emit(self, ev: Event) -> Iterator[Event]:
        if ev.ts < self.last_ts:
            self.stats["ts_backwards"] += 1
        else:
            self.last_ts = ev.ts
        self.stats["events"] += 1
        yield ev


def exchange_order(
    records: Iterable[dict[str, Any]], specs: dict[str, PairSpec], hold_us: int
) -> Iterator[tuple[str, Event]]:
    """Recorder lines -> (pair, event) in the order a session's engines get them: parsed,
    sequenced, then put in exchange-time order. For offline use (features), so that a model
    is fitted on the stream it will later read. A message the parser refuses resets its pair,
    as in the session. ``test_offline_stream_is_the_session_stream`` holds the two together."""
    seqs = {p: Sequencer() for p in specs}
    held = {p: Reorder(hold_us) for p in specs}

    def due(r: int | None) -> Iterator[tuple[str, Event]]:
        for p, ro in held.items():
            for e, _ in ro.release(r):
                yield p, e

    for rec in records:
        r = int(rec["r"])
        yield from due(r)
        if rec["c"] == "check":
            continue
        try:
            pair, ev = parse_record(rec, specs)
        except PARSE_ERRORS:
            pair = channel_pair(json.loads(rec["m"]).get("channel", "")) if rec["c"] == "ws" else None
            if pair is None or pair not in specs:
                raise
            ev = Gap(0, "parse_error")
        if ev is None:
            continue
        targets = list(specs) if (pair is None and isinstance(ev, Gap)) else [pair]
        for p in targets:
            if p is None or p not in seqs:
                continue
            for e in seqs[p].push(ev):
                if isinstance(e, (Add, Change, Delete, Trade)):
                    held[p].push(e, r)
                else:
                    for waiting, _ in held[p].release(None):
                        yield p, waiting
                    yield p, e
        yield from due(r)
    yield from due(None)
