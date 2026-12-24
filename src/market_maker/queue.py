"""Queue-position fill models for paper (never sent) limit orders.

A paper order rests at one price on one side. Every model answers one question per market
event: how much of the paper order would have been filled?

Shared rules (the same for every model; applied by the engine, see ``shared_*`` below):

- **Post-only.** At activation a bid at or above the best ask (an ask at or below the best bid)
  is rejected, never filled as a taker.
- **Trade-through.** A print on our side at a price strictly worse than ours for the passive
  side (a sell print below our bid, a buy print above our ask) means the aggressor swept our
  price; we fill ``min(remaining, print qty)``.
- **Crossing order.** An incoming opposite order whose price reaches ours, while our price is
  strictly better than the real book's best on our side (nobody would be ahead of us), would
  have traded with us first: we fill ``min(remaining, its size)``. This is the stale quote
  being picked off. What an agent knows about the incoming order differs:

  - *With order information* (the L3 model): decided when the order is created, by its venue
    type (``may_take``). A maker-or-cancel order never fills us, the venue cancels it instead.
    A fill-or-kill order fills us only through its prints. Any other type does, including an
    immediate-or-cancel order that found no real order and is deleted in the same
    microsecond. ``Agent.cross_passive = False`` limits this to orders that were aggressive
    in the real book.
  - *Without it* (every L2 model, and L3 with ``Agent.order_info = False``): a level feed
    shows a crossing order only if it rests when its timestamp ends, and never its type, so
    it fills ``min(remaining, resting size)`` (``shared_rest``). An aggressive order shows
    only through its prints, which the trade-through rule already reads.
    ``Agent.cross_passive = False`` turns this off: only prints fill.
- **Aggressor remainder (order information only).** An aggressive order whose limit reaches
  our price and that ends its timestamp with size left (an IOC remainder deleted, or a
  remainder that rests) exhausted every real order up to its limit, so it would have reached
  us: ``min(remaining, its remainder)``. This needs evidence that it traded: a print, or a
  size below its created size. An order the venue refused (created and deleted whole in one
  timestamp, no print) took nothing.
- The volume one aggressive order gives us through these two rules never exceeds its size
  (``PaperOrder.credit``), whichever arrives first (prints often arrive before the create).
- ``FillOnTouch`` fills the whole remaining order under both rules.
- **No impact.** Our fills never remove liquidity from the real book (we are small).

The models differ at our own price:

- ``L3Exact`` (the truth this project measures against): uses order ids. At activation every
  order resting at our price is ahead of us. Their remaining size falls when they are filled,
  reduced or cancelled. A print at our price whose passive order was *never* ahead of us (it
  arrived after us) would have hit us first: we fill ``min(remaining, qty)``. This is decided
  at the end of the print's exchange timestamp, after any same-microsecond cancels ahead of
  us. If orders ahead of us still show size then, price-time priority was violated in what
  we observed; it is counted (``priority_violations``) and not filled.
- ``L2BackOfQueue``: L2 only. Ahead = the level's size at activation. Prints at our price eat
  the queue ahead first, the excess fills us. Size decreases that are not prints are assumed to
  be cancels from behind us; at the end of each timestamp ahead is capped at the level's size.
- ``L2Proportional``: as ``L2BackOfQueue`` but a non-print decrease (cancel) removes queue
  ahead in proportion ``ahead / level size``. Cancels are inferred per exchange timestamp as
  the level's decrease minus the volume printed there at that timestamp.
- ``FillOnTouch``: any print at our price fills the whole remaining order.
- ``ProRata``: a print at our price fills ``qty * remaining / (level size + remaining)``.
- ``TradeThrough``: nothing fills at our own price; only the shared rules fill (the most
  pessimistic common rule).

L2 models receive only level sizes and prints without order ids (``L2View``, ``L2Trade``);
that keeps them honest about what an L2 feed shows.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from market_maker.book import Book
from market_maker.events import SUB_FOK, SUB_MOC, Add, Change, Delete, Side, Trade


class OrderState(Enum):
    PENDING = "pending"  # submitted, not yet at the venue (latency)
    ACTIVE = "active"
    DONE = "done"


@dataclass(slots=True)
class PaperOrder:
    lid: int
    side: Side
    px: int
    qty: int
    submit_ts: int
    active_ts: int
    rem: int = 0
    state: OrderState = OrderState.PENDING
    cancel_ts: int | None = None  # when the cancel takes effect at the venue
    rejected: bool = False
    st: Any = None  # model state
    credit: dict[int, int] = field(default_factory=dict)  # aggressor oid -> volume given to us

    def __post_init__(self) -> None:
        if self.rem == 0:
            self.rem = self.qty


@dataclass(frozen=True, slots=True)
class L2Trade:
    ts: int
    px: int
    qty: int
    passive_side: Side


@dataclass(slots=True)
class LevelDelta:
    ts: int
    side: Side
    px: int
    delta: int  # signed change of the level's total size
    after: int  # the level's size after the change


class L2View:
    """What an L2 feed shows: level sizes and best prices, no order ids."""

    __slots__ = ("_book",)

    def __init__(self, book: Book) -> None:
        self._book = book

    def level_qty(self, side: Side, px: int) -> int:
        return self._book.level_qty(side, px)

    def best(self, side: Side) -> int | None:
        return self._book.best(side)


def is_through(order: PaperOrder, px: int) -> bool:
    return px < order.px if order.side is Side.BID else px > order.px


def reaches(order: PaperOrder, side: Side, px: int) -> bool:
    """Does an incoming order on ``side`` at ``px`` reach our resting order's price?"""
    if side is order.side:
        return False
    return px <= order.px if order.side is Side.BID else px >= order.px


def strictly_better(order: PaperOrder, best_same_side: int | None) -> bool:
    if best_same_side is None:
        return True
    return order.px > best_same_side if order.side is Side.BID else order.px < best_same_side


def would_cross(order: PaperOrder, best_other: int | None) -> bool:
    if best_other is None:
        return False
    return order.px >= best_other if order.side is Side.BID else order.px <= best_other


def may_take(sub: int) -> bool:
    """Can an incoming order of this venue subtype trade with a quote of ours it reaches?

    A maker-or-cancel order never trades: the venue cancels it instead. A fill-or-kill order
    trades only if all of it can at once, which the feed cannot tell us for a book with our
    quote added, so it fills us only through its own prints (the trade-through and queue rules).
    """
    return sub not in (SUB_MOC, SUB_FOK)


class FillModel:
    name: ClassVar[str] = "base"
    uses_ids: ClassVar[bool] = False
    fills_all: ClassVar[bool] = False  # shared rules fill the whole remaining order

    def __init__(self) -> None:
        self.stats: Counter[str] = Counter()

    # ---- shared rules -------------------------------------------------------------------
    def activate(self, order: PaperOrder, book: Book) -> bool:
        """Returns False if rejected (post-only)."""
        if would_cross(order, book.best(order.side.other)):
            self.stats["post_only_rejects"] += 1
            return False
        self._activate(order, book)
        return True

    def _take(self, order: PaperOrder, aggr: int, qty: int, cap: int | None) -> int:
        if self.fills_all:
            f = order.rem
        else:
            room = qty if cap is None else min(qty, cap - order.credit.get(aggr, 0))
            f = max(0, min(order.rem, room))
        if f:
            order.credit[aggr] = order.credit.get(aggr, 0) + f
        return f

    def shared_through(self, order: PaperOrder, tr: Trade, aggr_size: int | None) -> int:
        self.stats["through_prints"] += 1
        return self._take(order, tr.buy_oid if tr.aggressor is Side.BID else tr.sell_oid, tr.qty, aggr_size)

    def shared_cross(self, order: PaperOrder, oid: int, qty: int) -> int:
        self.stats["crossing_orders"] += 1
        return self._take(order, oid, qty, qty)

    def shared_rest(self, order: PaperOrder, qty: int) -> int:
        """Without order-level information: a crossing order counts once it rests."""
        self.stats["crossing_orders"] += 1
        return order.rem if self.fills_all else min(order.rem, qty)

    def shared_remainder(self, order: PaperOrder, oid: int, rem: int, size: int) -> int:
        """L3 only (needs the aggressive order's own events): see the engine's ``_close_ts``."""
        if self.ahead_qty(order) > 0:
            self.stats["remainder_with_ahead"] += 1
            return 0
        self.stats["aggressor_remainders"] += 1
        return self._take(order, oid, rem, size)

    def ahead_qty(self, order: PaperOrder) -> float:
        return 0.0

    # ---- model hooks --------------------------------------------------------------------
    def _activate(self, order: PaperOrder, book: Book) -> None:
        order.st = None

    # A print at our own price, before the book applies anything.
    def on_print_l3(self, order: PaperOrder, tr: Trade, book: Book) -> int:
        return 0

    def on_print_l2(self, order: PaperOrder, tr: L2Trade, view: L2View) -> int:
        return 0

    # L3 models: an order event (add / change / delete), before the book applies it.
    def on_order_event(self, order: PaperOrder, ev: Add | Change | Delete, book: Book) -> None:
        return None

    # L2 models: the size change at the order's level, after the book applied an event.
    def on_level(self, order: PaperOrder, d: LevelDelta, view: L2View) -> None:
        return None

    # The exchange timestamp ``ts`` is over; may return a fill.
    def on_ts_end(self, order: PaperOrder, ts: int, view: L2View) -> int:
        return 0


# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _Ahead:
    start: int  # size when we joined
    book: int  # latest size from add/change events
    traded: int = 0  # printed volume seen since we joined
    rem: int = 0

    def remaining(self) -> int:
        return max(0, min(self.book, self.start - self.traded))


@dataclass(slots=True)
class _L3State:
    ahead: dict[int, _Ahead] = field(default_factory=dict)
    was_ahead: set[int] = field(default_factory=set)  # ahead when we joined, still ahead of us
    ahead_qty: int = 0
    behind_printed: int = 0  # volume printed at our price, behind us, at the current ts


class L3Exact(FillModel):
    name = "l3"
    uses_ids = True

    def _activate(self, order: PaperOrder, book: Book) -> None:
        st = _L3State()
        for oid in book.level_ids(order.side, order.px):
            q = book.orders[oid].qty
            st.ahead[oid] = _Ahead(q, q, 0, q)
            st.ahead_qty += q
        st.was_ahead = set(st.ahead)
        order.st = st

    def _update(self, st: _L3State, oid: int, a: _Ahead) -> None:
        new = a.remaining()
        st.ahead_qty += new - a.rem
        a.rem = new
        if new == 0:
            del st.ahead[oid]

    def ahead_qty(self, order: PaperOrder) -> float:
        st: _L3State = order.st
        return float(st.ahead_qty)

    def on_print_l3(self, order: PaperOrder, tr: Trade, book: Book) -> int:
        st: _L3State = order.st
        oid = tr.passive_oid
        if oid in st.was_ahead:
            a = st.ahead.get(oid)
            if a is not None:
                a.traded += tr.qty
                self._update(st, oid, a)
            return 0
        if oid not in book.orders:
            self.stats["prints_on_unseen_passive"] += 1
        # Decided at the end of this timestamp: a cancel ahead of us at the same microsecond
        # may arrive after the print.
        st.behind_printed += tr.qty
        return 0

    def on_order_event(self, order: PaperOrder, ev: Add | Change | Delete, book: Book) -> None:
        st: _L3State = order.st
        a = st.ahead.get(ev.oid)
        if a is None:
            return
        if isinstance(ev, Delete):
            a.book = 0
            self._update(st, ev.oid, a)
            return
        if ev.px != order.px or ev.side is not order.side or ev.qty > a.book:
            # lost time priority (amended up or moved): it is behind us now
            self.stats["ahead_requeued"] += 1
            st.ahead_qty -= a.rem
            del st.ahead[ev.oid]
            st.was_ahead.discard(ev.oid)
            return
        a.book = ev.qty
        self._update(st, ev.oid, a)

    def on_ts_end(self, order: PaperOrder, ts: int, view: L2View) -> int:
        st: _L3State = order.st
        if not st.behind_printed:
            return 0
        printed, st.behind_printed = st.behind_printed, 0
        if st.ahead_qty > 0:
            self.stats["priority_violations"] += 1
            return 0
        self.stats["behind_prints_filled"] += 1
        return min(order.rem, printed)


# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class _L2State:
    ahead: float = 0.0
    dec: int = 0  # level decreases at the current ts
    printed: int = 0  # printed volume at our level at the current ts
    level_start: int = 0  # level size before the current ts's changes


class L2BackOfQueue(FillModel):
    name = "l2_back"

    def _activate(self, order: PaperOrder, book: Book) -> None:
        q = book.level_qty(order.side, order.px)
        order.st = _L2State(ahead=float(q), level_start=q)

    def on_print_l2(self, order: PaperOrder, tr: L2Trade, view: L2View) -> int:
        st: _L2State = order.st
        st.printed += tr.qty
        take = min(st.ahead, float(tr.qty))
        st.ahead -= take
        return min(order.rem, int(tr.qty - take))

    def on_level(self, order: PaperOrder, d: LevelDelta, view: L2View) -> None:
        if d.delta < 0:
            order.st.dec += -d.delta

    def _cancels(self, st: _L2State) -> None:
        """Cancels are assumed to come from behind us: no change to ahead."""

    def on_ts_end(self, order: PaperOrder, ts: int, view: L2View) -> int:
        st: _L2State = order.st
        self._cancels(st)
        level_now = view.level_qty(order.side, order.px)
        st.ahead = min(st.ahead, float(level_now))
        st.dec = 0
        st.printed = 0
        st.level_start = level_now
        return 0


class L2Proportional(L2BackOfQueue):
    name = "l2_prop"

    def _cancels(self, st: _L2State) -> None:
        cancels = st.dec - st.printed
        if cancels > 0 and st.level_start > 0 and st.ahead > 0:
            st.ahead -= st.ahead * min(1.0, cancels / st.level_start)


class FillOnTouch(FillModel):
    name = "touch"
    fills_all = True

    def on_print_l2(self, order: PaperOrder, tr: L2Trade, view: L2View) -> int:
        return order.rem


class ProRata(FillModel):
    name = "pro_rata"

    def on_print_l2(self, order: PaperOrder, tr: L2Trade, view: L2View) -> int:
        level = view.level_qty(order.side, order.px)
        return min(order.rem, tr.qty * order.rem // (level + order.rem))


class TradeThrough(FillModel):
    name = "through"


MODELS: dict[str, type[FillModel]] = {
    m.name: m for m in (L3Exact, L2BackOfQueue, L2Proportional, FillOnTouch, ProRata, TradeThrough)
}
