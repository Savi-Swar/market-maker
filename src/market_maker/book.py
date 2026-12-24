"""Order-level (L3) book rebuilt from add / change / delete events.

Each price level keeps its orders in arrival order (a dict used as an ordered set), so the
venue's time priority is the dict order. Best prices use heaps with lazy deletion.

Rules for events that do not fit (all counted in ``anomalies``):

- add of an id already in the book: treated as a change (idempotent replay after a snapshot);
- change or delete of an unknown id: ignored;
- change with a larger quantity or a new price: the order loses time priority (moves to the
  back of its new level), the usual exchange rule for amendments.

Aggressive orders. Bitstamp publishes an incoming marketable order as ``order_created`` at its
limit price (crossing the book), then ``order_changed`` at each execution price, then
``order_deleted``, all in the same microsecond; the prints arrive on the trades channel, often
before the create. Such an add (one that crosses the opposite best) is held aside in
``aggressors``, not in the book. Its changes and delete update it there. Whatever is still
alive when its exchange timestamp ends (``settle``) rests at its limit price, at the back.
"""

from __future__ import annotations

import heapq
from collections import Counter
from dataclasses import dataclass

from market_maker.events import Add, Change, Delete, Side, Snapshot


@dataclass(slots=True)
class Order:
    oid: int
    side: Side
    px: int
    qty: int


class Level:
    __slots__ = ("orders", "qty")

    def __init__(self) -> None:
        self.orders: dict[int, None] = {}
        self.qty = 0


class Book:
    def __init__(self) -> None:
        self.orders: dict[int, Order] = {}
        self.levels: tuple[dict[int, Level], dict[int, Level]] = ({}, {})
        self._heaps: tuple[list[int], list[int]] = ([], [])  # bids stored negated
        self.aggressors: dict[int, Order] = {}
        self.anomalies: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()
        self.ts = 0

    # ---- queries -------------------------------------------------------------------------
    def best(self, side: Side) -> int | None:
        heap = self._heaps[side]
        levels = self.levels[side]
        while heap:
            px = -heap[0] if side is Side.BID else heap[0]
            if px in levels:
                return px
            heapq.heappop(heap)
        return None

    def best_bid(self) -> int | None:
        return self.best(Side.BID)

    def best_ask(self) -> int | None:
        return self.best(Side.ASK)

    def mid2(self) -> int | None:
        """bid + ask (twice the mid), or None if a side is empty or the book is crossed."""
        b, a = self.best_bid(), self.best_ask()
        if b is None or a is None or b >= a:
            return None
        return b + a

    def crossed(self) -> bool:
        b, a = self.best_bid(), self.best_ask()
        return b is not None and a is not None and b >= a

    def level_qty(self, side: Side, px: int) -> int:
        lvl = self.levels[side].get(px)
        return lvl.qty if lvl else 0

    def level_ids(self, side: Side, px: int) -> list[int]:
        lvl = self.levels[side].get(px)
        return list(lvl.orders) if lvl else []

    def depth(self, side: Side, n: int) -> list[tuple[int, int]]:
        levels = self.levels[side]
        pxs = sorted(levels, reverse=side is Side.BID)[:n]
        return [(p, levels[p].qty) for p in pxs]

    def __len__(self) -> int:
        return len(self.orders)

    # ---- updates -------------------------------------------------------------------------
    def _insert(self, o: Order) -> None:
        levels = self.levels[o.side]
        lvl = levels.get(o.px)
        if lvl is None:
            lvl = levels[o.px] = Level()
            heapq.heappush(self._heaps[o.side], -o.px if o.side is Side.BID else o.px)
        lvl.orders[o.oid] = None
        lvl.qty += o.qty
        self.orders[o.oid] = o

    def _remove(self, o: Order) -> None:
        levels = self.levels[o.side]
        lvl = levels[o.px]
        del lvl.orders[o.oid]
        lvl.qty -= o.qty
        if not lvl.orders:
            del levels[o.px]
        del self.orders[o.oid]

    def crosses(self, side: Side, px: int) -> bool:
        """Would an order at ``px`` on ``side`` cross the resting opposite best?"""
        best = self.best(side.other)
        if best is None:
            return False
        return px >= best if side is Side.BID else px <= best

    def add(self, ev: Add) -> None:
        self.ts = ev.ts
        if ev.oid in self.aggressors:
            self.anomalies["add_existing_aggressor"] += 1
            return
        # (a market buy by value is created with size 0 at a price above every ask; its
        # reports then give what is left, and it is deleted in the same timestamp)
        if ev.oid not in self.orders and ev.qty >= 0 and self.crosses(ev.side, ev.px):
            self.aggressors[ev.oid] = Order(ev.oid, ev.side, ev.px, ev.qty)
            self.counts["aggressor_adds"] += 1
            return
        if ev.oid in self.orders:
            self.anomalies["add_existing"] += 1
            self.change(Change(ev.ts, ev.oid, ev.side, ev.px, ev.qty), count=False)
            return
        if ev.qty <= 0:
            self.anomalies["add_nonpositive"] += 1
            return
        self._insert(Order(ev.oid, ev.side, ev.px, ev.qty))

    def change(self, ev: Change, count: bool = True) -> None:
        self.ts = ev.ts
        ag = self.aggressors.get(ev.oid)
        if ag is not None:  # execution report of an aggressive order: size only
            if ag.qty <= 0:  # a market order created without a size: only its delete ends it
                return
            if ev.qty <= 0:
                del self.aggressors[ev.oid]
            else:
                ag.qty = min(ag.qty, ev.qty)
            return
        o = self.orders.get(ev.oid)
        if o is None:
            if count:
                self.anomalies["change_unknown"] += 1
            return
        if ev.qty <= 0:
            self._remove(o)
            return
        if ev.px != o.px or ev.side != o.side or ev.qty > o.qty:
            if count:
                self.anomalies["change_requeue"] += 1
            self._remove(o)
            self._insert(Order(ev.oid, ev.side, ev.px, ev.qty))
            return
        lvl = self.levels[o.side][o.px]
        lvl.qty += ev.qty - o.qty
        o.qty = ev.qty

    def delete(self, ev: Delete) -> None:
        self.ts = ev.ts
        if self.aggressors.pop(ev.oid, None) is not None:
            return
        o = self.orders.get(ev.oid)
        if o is None:
            self.anomalies["delete_unknown"] += 1
            return
        self._remove(o)

    def settle(self) -> None:
        """End of an exchange timestamp: surviving aggressors rest at their limit price."""
        if not self.aggressors:
            return
        for o in list(self.aggressors.values()):
            if o.qty <= 0:  # a market order still open when its timestamp ends: nothing to rest
                self.anomalies["aggressor_without_size"] += 1
                continue
            if self.crosses(o.side, o.px):
                self.anomalies["aggressor_rested_crossing"] += 1
            self.counts["aggressor_rested"] += 1
            self._insert(o)
        self.aggressors.clear()

    def load(self, snap: Snapshot) -> None:
        self.orders.clear()
        self.aggressors.clear()
        self.levels = ({}, {})
        self._heaps = ([], [])
        self.ts = snap.ts
        for side, rows in ((Side.BID, snap.bids), (Side.ASK, snap.asks)):
            for px, qty, oid in rows:
                if oid in self.orders or qty <= 0:
                    self.anomalies["snapshot_bad_row"] += 1
                    continue
                self._insert(Order(oid, side, px, qty))

    def check(self) -> None:
        """Internal invariants (tests and debug only): level sums and order index agree."""
        n = 0
        for side in (Side.BID, Side.ASK):
            for px, lvl in self.levels[side].items():
                assert lvl.orders, f"empty level {side} {px}"
                total = 0
                for oid in lvl.orders:
                    o = self.orders[oid]
                    assert o.px == px and o.side == side
                    total += o.qty
                    n += 1
                assert total == lvl.qty, f"level {side} {px}: {total} != {lvl.qty}"
        assert n == len(self.orders)
