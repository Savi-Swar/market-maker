"""Turn one pair's raw event stream into a clean, book-consistent stream.

The live client subscribes first, then fetches a REST snapshot, so order events that arrive
before the snapshot must be buffered and replayed on top of it. The sequencer:

- starts in SYNCING and buffers every order or trade event;
- on a Snapshot, checks that the buffer reaches back to the snapshot (its first event is at or
  before the snapshot's exchange time; Bitstamp's REST book is served about a second old, so
  a snapshot taken right after subscribing can predate the stream and leave a hole). A
  snapshot that is too old is refused and the sequencer keeps waiting (the client retries).
  A valid one is emitted, then the buffered events at or after its exchange time (the book
  applies them idempotently), and the sequencer goes LIVE;
- ignores sync snapshots while LIVE;
- on a Gap, emits the Gap and goes back to SYNCING (the client fetches a new snapshot).

Events are emitted in arrival order. Out-of-order exchange timestamps are passed through and
counted, never reordered.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator

from market_maker.events import Event, Gap, Snapshot


class Sequencer:
    def __init__(self, max_buffer: int = 2_000_000) -> None:
        self.live = False
        self.buffer: list[Event] = []
        self.max_buffer = max_buffer
        self.last_ts = 0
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
            if not self.buffer or self.buffer[0].ts > ev.ts:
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
            for e in kept:
                yield from self._emit(e)
            return
        if not self.live:
            if len(self.buffer) >= self.max_buffer:
                raise RuntimeError("sequencer buffer overflow while waiting for a snapshot")
            self.buffer.append(ev)
            return
        yield from self._emit(ev)

    def _emit(self, ev: Event) -> Iterator[Event]:
        if ev.ts < self.last_ts:
            self.stats["ts_backwards"] += 1
        else:
            self.last_ts = ev.ts
        self.stats["events"] += 1
        yield ev
