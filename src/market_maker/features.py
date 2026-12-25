"""Phase 2 dataset: causal book and order-flow features with future mid-move labels.

The builder consumes sequenced events (after ``stream.Sequencer``), keeps its own L3 book,
and samples on a clock of exchange time. A sample at time ``t`` uses only events with
timestamps before ``t`` (the book in force at ``t``); its labels are the mid moves to
``t + h`` in bps, read from the book in force at ``t + h``. Labels never cross a feed gap: a
gap (or a fresh snapshot) starts a new segment and drops samples whose horizon is unresolved.

Feature and sampling choices are proposals (DECISIONS.md D-17, D-18), not Savi's calls yet.
Derived rows are market data: they stay local (``*.npz`` is git-ignored) like the recordings.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from market_maker.book import Book
from market_maker.events import QTY_SCALE, Add, Change, Delete, Event, Gap, Side, Snapshot, Trade


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    sample_us: int = 200_000
    windows_us: tuple[int, ...] = (1_000_000, 10_000_000, 60_000_000)
    horizons_us: tuple[int, ...] = (1_000_000, 10_000_000, 60_000_000)
    depth_n: int = 5
    vol_window_us: int = 60_000_000


class _Window:
    """Running sums of several series over the last ``w`` microseconds."""

    def __init__(self, w: int, width: int) -> None:
        self.w = w
        self.items: deque[tuple[int, tuple[float, ...]]] = deque()
        self.sums = [0.0] * width

    def push(self, ts: int, vals: tuple[float, ...]) -> None:
        self.items.append((ts, vals))
        for i, v in enumerate(vals):
            self.sums[i] += v

    def expire(self, now: int) -> None:
        """Keep items with ts > now - w, i.e. inside (now - w, now]."""
        cut = now - self.w
        while self.items and self.items[0][0] <= cut:
            _, vals = self.items.popleft()
            for i, v in enumerate(vals):
                self.sums[i] -= v

    def clear(self) -> None:
        self.items.clear()
        self.sums = [0.0] * len(self.sums)


# per-ts flow series kept in windows: ofi, signed trade volume, trade count,
# best-bid depletion, best-ask depletion
_FLOW = ("ofi", "tvol", "tcount", "depl_bid", "depl_ask")


def feature_names(cfg: FeatureConfig) -> list[str]:
    names = ["spread_bps", "imb1", f"imb{cfg.depth_n}", "micro_bps", "vol_bps", "since_change_s"]
    for w in cfg.windows_us:
        s = f"{w // 1_000_000}s"
        names += [f"{f}_{s}" for f in _FLOW]
    return names


def label_names(cfg: FeatureConfig) -> list[str]:
    return [f"dmid_{h // 1_000_000}s_bps" for h in cfg.horizons_us]


@dataclass(slots=True)
class Row:
    ts: int
    seg: int
    x: list[float]
    y: list[float]


@dataclass(slots=True)
class _Pending:
    row: Row
    mid2: int
    due: list[int]  # absolute due ts per horizon
    dead: bool = False  # a label came due while the book had no mid: the row is dropped


@dataclass
class FeatureBuilder:
    cfg: FeatureConfig = field(default_factory=FeatureConfig)
    book: Book = field(default_factory=Book)
    seg: int = 0
    stats: dict[str, int] = field(
        default_factory=lambda: {"rows": 0, "dropped_unresolved": 0, "dropped_no_mid": 0, "skipped": 0}
    )

    def __post_init__(self) -> None:
        self._live = False
        self._ts = 0
        self._next_sample = 0
        self._wins = [_Window(w, len(_FLOW)) for w in self.cfg.windows_us]
        self._vol = _Window(self.cfg.vol_window_us, 1)
        if list(self.cfg.horizons_us) != sorted(self.cfg.horizons_us):
            raise ValueError("horizons must be ascending")
        self._queues: list[deque[_Pending]] = [deque() for _ in self.cfg.horizons_us]
        self._flow = [0.0] * len(_FLOW)  # accumulated over the current timestamp
        self._prev_top: tuple[int, int, int, int] | None = None  # bid px, bid qty, ask px, ask qty
        self._last_mid2: int | None = None
        self._last_change_ts = 0
        self._out: list[Row] = []
        # the newest sample (time, features): what an online model may use (fairvalue.py)
        self.latest: tuple[int, list[float]] | None = None
        # every sample in order, if a caller sets a deque here (a sequence model's window)
        self.history: deque[tuple[int, list[float]]] | None = None

    # ---- input ---------------------------------------------------------------------------
    def push(self, ev: Event) -> list[Row]:
        """Feed one sequenced event; returns rows whose labels became complete."""
        if isinstance(ev, Gap):
            self._reset()
            return self._drain()
        if isinstance(ev, Snapshot):
            if self._live:  # a resync while live: a new segment (after a Gap we are reset already)
                self._reset()
            self.book.load(ev)
            self._live = True
            self._ts = ev.ts
            self._next_sample = ev.ts - ev.ts % self.cfg.sample_us + self.cfg.sample_us
            self._prev_top = self._top()
            self._last_mid2 = self.book.mid2()
            self._last_change_ts = ev.ts
            return self._drain()
        if not self._live:
            return []
        if ev.ts > self._ts:
            self._close_ts()
            self._advance(ev.ts)
            self._ts = ev.ts
        if isinstance(ev, Trade):
            sign = 1.0 if ev.aggressor is Side.BID else -1.0
            self._flow[1] += sign * ev.qty / QTY_SCALE
            self._flow[2] += 1.0
        elif isinstance(ev, Add):
            self.book.add(ev)
        elif isinstance(ev, Change):
            self.book.change(ev)
        elif isinstance(ev, Delete):
            self.book.delete(ev)
        return self._drain()

    def finish(self) -> list[Row]:
        """End of input: unresolved samples are dropped."""
        self._drop_pending()
        return self._drain()

    # ---- internals -----------------------------------------------------------------------
    def _drain(self) -> list[Row]:
        out, self._out = self._out, []
        return out

    def _drop_pending(self) -> None:
        self.stats["dropped_unresolved"] += sum(1 for p in self._queues[-1] if not p.dead)
        for q in self._queues:
            q.clear()

    def _reset(self) -> None:
        self._drop_pending()
        for w in self._wins:
            w.clear()
        self._vol.clear()
        self._flow = [0.0] * len(_FLOW)
        self.book = Book()
        self._live = False
        self.latest = None
        if self.history is not None:
            self.history.clear()
        self.seg += 1

    def _top(self) -> tuple[int, int, int, int] | None:
        b, a = self.book.best_bid(), self.book.best_ask()
        if b is None or a is None or b >= a:
            return None
        return (b, self.book.level_qty(Side.BID, b), a, self.book.level_qty(Side.ASK, a))

    def _close_ts(self) -> None:
        """The timestamp ``self._ts`` is over: settle aggressors, then fold its flow into windows."""
        self.book.settle()
        top = self._top()
        prev = self._prev_top
        if top is not None and prev is not None:
            bp, bq, ap, aq = top
            pbp, pbq, pap, paq = prev
            # Cont, Kukanov & Stoikov (2014) order-flow imbalance at the best quotes
            e = 0.0
            e += bq if bp >= pbp else 0.0
            e -= pbq if bp <= pbp else 0.0
            e -= aq if ap <= pap else 0.0
            e += paq if ap >= pap else 0.0
            self._flow[0] += e / QTY_SCALE
            if bp == pbp and bq < pbq:
                self._flow[3] += (pbq - bq) / QTY_SCALE
            if ap == pap and aq < paq:
                self._flow[4] += (paq - aq) / QTY_SCALE
            if bp != pbp or ap != pap:
                self._last_change_ts = self._ts
        if top is not None:
            self._prev_top = top
        if any(self._flow):
            vals = tuple(self._flow)
            for w in self._wins:
                w.push(self._ts, vals)
        self._flow = [0.0] * len(_FLOW)
        mid2 = self.book.mid2()
        if mid2 is not None and self._last_mid2 is not None and mid2 != self._last_mid2:
            r = 1e4 * math.log(mid2 / self._last_mid2)
            self._vol.push(self._ts, (r * r,))
        if mid2 is not None:
            self._last_mid2 = mid2

    def _advance(self, new_ts: int) -> None:
        """The book now in force holds for every time in (self._ts, new_ts]: resolve labels due
        in that interval and take the samples that fall in it."""
        mid2 = self.book.mid2()
        # samples
        while self._next_sample <= new_ts:
            t = self._next_sample
            self._next_sample += self.cfg.sample_us
            if mid2 is None:
                self.stats["skipped"] += 1
                continue
            x = self._features(t, mid2)
            self.latest = (t, x)
            if self.history is not None:
                self.history.append((t, x))
            row = Row(t, self.seg, x, [math.nan] * len(self.cfg.horizons_us))
            pend = _Pending(row, mid2, [t + h for h in self.cfg.horizons_us])
            for q in self._queues:
                q.append(pend)
        # labels: one queue per horizon, each in due order; a row is complete when its longest
        # horizon resolves (horizons are ascending). A label is the mid in force at its due
        # time; if the book has no mid then (a side empty, or crossed) the row is dropped and
        # counted, never filled from a later mid.
        last = len(self._queues) - 1
        for i, q in enumerate(self._queues):
            while q and q[0].due[i] <= new_ts:
                p = q.popleft()
                if p.dead:
                    continue
                if mid2 is None:
                    p.dead = True
                    self.stats["dropped_no_mid"] += 1
                    continue
                p.row.y[i] = 1e4 * (mid2 - p.mid2) / p.mid2
                if i == last:
                    self._out.append(p.row)
                    self.stats["rows"] += 1

    def _features(self, t: int, mid2: int) -> list[float]:
        top = self._top()
        assert top is not None
        bp, bq, ap, aq = top
        mid = mid2 / 2
        spread_bps = 1e4 * (ap - bp) / mid
        imb1 = (bq - aq) / (bq + aq)
        n = self.cfg.depth_n
        bids = heapq.nlargest(n, self.book.levels[Side.BID])
        asks = heapq.nsmallest(n, self.book.levels[Side.ASK])
        db = sum(self.book.levels[Side.BID][p].qty for p in bids)
        da = sum(self.book.levels[Side.ASK][p].qty for p in asks)
        imbn = (db - da) / (db + da) if db + da else 0.0
        micro = (bp * aq + ap * bq) / (aq + bq)
        micro_bps = 1e4 * (micro - mid) / mid
        self._vol.expire(t)
        vol_bps = math.sqrt(max(0.0, self._vol.sums[0]))
        since = (t - self._last_change_ts) / 1e6
        x = [spread_bps, imb1, imbn, micro_bps, vol_bps, since]
        for w in self._wins:
            w.expire(t)
            x += list(w.sums)
        return x


def build_rows(events: Iterable[Event], cfg: FeatureConfig | None = None) -> Iterator[Row]:
    fb = FeatureBuilder(cfg or FeatureConfig())
    for ev in events:
        yield from fb.push(ev)
    yield from fb.finish()


def rows_from_records(
    records: Iterable[dict[str, Any]], pairs: Iterable[str], cfg: FeatureConfig, hold_us: int | None = None
) -> tuple[dict[str, list[Row]], dict[str, dict[str, int]]]:
    """Rows per pair from recorder lines, read in the event order a session's engines get
    (sequenced, then exchange-time order with the session's hold; DECISIONS D-14)."""
    from market_maker.bitstamp import PAIRS
    from market_maker.config import Config
    from market_maker.stream import exchange_order

    if hold_us is None:
        hold_us = round(Config().reorder_ms * 1000)
    specs = {p: PAIRS[p] for p in pairs}
    builders = {p: FeatureBuilder(cfg) for p in specs}
    rows: dict[str, list[Row]] = {p: [] for p in specs}
    for p, e in exchange_order(records, specs, hold_us):
        rows[p] += builders[p].push(e)
    for p in specs:
        rows[p] += builders[p].finish()
    return rows, {p: dict(builders[p].stats) for p in specs}
