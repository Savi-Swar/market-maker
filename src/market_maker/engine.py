"""Event loop: one book per pair, many paper agents per book.

An agent is (strategy, fill model, order latency, ledger). Every agent sees the same events
and the same book; agents never affect the book or each other (paper orders, no impact).

Per event, in order:

1. If the exchange time moved forward: close the previous timestamp (deferred fills), resolve
   markouts at the mid in force, activate orders whose latency has elapsed, retire orders
   whose cancel has reached the venue.
2. Fill models see the event before the book applies it (L3: raw event with ids; L2: the
   print without ids).
3. The book applies the event; L2 models see the size change at their level.
4. Strategies observe the book; an agent requotes when the top of book changed, it was
   filled, or its timer is due.

Fills take the mid in force at the start of their exchange timestamp, the same for every
model, so attribution differences come from the fills alone.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from market_maker.book import Book
from market_maker.events import Add, Change, Delete, Event, Gap, Side, Snapshot, Trade
from market_maker.fairvalue import FairValue
from market_maker.ledger import Fill, Ledger
from market_maker.queue import (
    FillModel,
    L2Trade,
    L2View,
    LevelDelta,
    OrderState,
    PaperOrder,
    is_through,
    may_take,
    reaches,
    strictly_better,
)
from market_maker.strategy import Quote, Strategy


@dataclass
class Agent:
    name: str
    strategy: Strategy
    model: FillModel
    ledger: Ledger
    latency_us: int = 100_000
    timer_us: int = 1_000_000
    min_requote_us: int = 100_000
    # Fill on an incoming order that crosses only our paper quote (it would rest in the real
    # book). False: only orders that were aggressive in the real book can fill us this way;
    # for an agent without order information, nothing but prints fills it.
    cross_passive: bool = True
    # Use what only an order-level feed shows about incoming orders: their type, their size
    # and their remainder. False (always the case for an L2 model): the agent sees a crossing
    # order only if it rests, as a level feed would show it (``l3:queue-only`` keeps exact
    # queue position and gives up the rest).
    order_info: bool = True
    # Queue filter (phase 2 variant, D-22): place an order at a price only if the size resting
    # there when the agent decides (the queue the order would join) is at most this, in book
    # units. An order already resting is kept: what joins later is behind it. None: no filter.
    max_ahead: int | None = None
    orders: list[PaperOrder] = field(default_factory=list)
    live: dict[Side, PaperOrder | None] = field(default_factory=lambda: {Side.BID: None, Side.ASK: None})
    last_action: dict[Side, int] = field(default_factory=lambda: {Side.BID: 0, Side.ASK: 0})
    next_timer: int = 0
    stats: Counter[str] = field(default_factory=Counter)
    _lid: int = 0

    @property
    def full(self) -> bool:
        """Does this agent read incoming orders at order level (type, size, remainder)?"""
        return self.model.uses_ids and self.order_info

    def submit(self, ts: int, side: Side, q: Quote) -> None:
        self._lid += 1
        o = PaperOrder(self._lid, side, q.px, q.qty, ts, ts + self.latency_us)
        self.orders.append(o)
        self.live[side] = o
        self.stats["submitted"] += 1

    def cancel(self, ts: int, side: Side) -> None:
        o = self.live[side]
        if o is None:
            return
        self.live[side] = None
        if o.state is OrderState.DONE:
            return
        o.cancel_ts = ts + self.latency_us
        self.stats["cancels"] += 1

    def drop_all(self) -> None:
        """Feed gap: queue positions are unknown, so every paper order is withdrawn at once."""
        for o in self.orders:
            o.state = OrderState.DONE
        self.orders.clear()
        self.live = {Side.BID: None, Side.ASK: None}


@dataclass(slots=True)
class _Aggr:
    side: Side
    px: int  # limit price
    size: int
    rem: int


class PairEngine:
    def __init__(
        self,
        pair: str,
        price_decimals: int,
        agents: list[Agent],
        fair: Sequence[FairValue] = (),
    ) -> None:
        self.pair = pair
        self.fair = list(fair)  # shared fair-value sources: each sees every event once
        self.price_decimals = price_decimals
        self.book = Book()
        self.view = L2View(self.book)
        self.agents = agents
        # Agents place no order before this exchange time (a replay that scores a window:
        # the book and the estimators run from the start of the recording, trading does not).
        self.quote_from = 0
        self.ts = 0
        self.synced = False
        self.mid2_ts: int | None = None  # mid in force at the start of the current timestamp
        self.last_mid2: int | None = None
        self.stats: Counter[str] = Counter()
        self._top: tuple[int | None, int | None] = (None, None)
        # State of the current exchange timestamp, cleared when it ends:
        self._aggr: dict[int, _Aggr] = {}  # aggressive orders
        self._printed: set[int] = set()  # ids of orders that were the aggressor of a print
        # (agent, paper order, incoming order id): crossings an agent without order
        # information may be filled by, if the incoming order still rests at the end.
        # Keyed, so an order re-priced inside its own timestamp is one crossing, not two.
        self._pending: dict[tuple[int, int, int], tuple[Agent, PaperOrder, int]] = {}

    # ---------------------------------------------------------------------------------------
    def _mid2(self) -> int | None:
        m = self.book.mid2()
        if m is not None:
            self.last_mid2 = m
        return self.last_mid2

    def _record(self, a: Agent, o: PaperOrder, qty: int, ts: int) -> None:
        if qty <= 0 or self.mid2_ts is None:
            return
        qty = min(qty, o.rem)
        o.rem -= qty
        if o.cancel_ts is not None:
            a.stats["fills_while_cancelling"] += 1
        a.ledger.fill(Fill(ts, o.side, o.px, qty, self.mid2_ts, a.model.name))
        a.stats["fill_events"] += 1
        if o.rem == 0:
            o.state = OrderState.DONE
            if a.live[o.side] is o:
                a.live[o.side] = None

    def _close_ts(self) -> None:
        for a in self.agents:
            for o in a.orders:
                if o.state is OrderState.ACTIVE:
                    self._record(a, o, a.model.on_ts_end(o, self.ts, self.view), self.ts)
        # Order information only: an aggressive order that reached our price and still had
        # size left when its timestamp ended (an IOC remainder deleted, or a remainder that
        # rests) had exhausted every real order up to its limit, so it would have reached us
        # too. That holds only for an order that did trade: one the venue refused (a
        # maker-or-cancel order that would have crossed, a fill-or-kill order that could not
        # fill) is created and deleted whole in one timestamp and took nothing.
        for oid, ag in self._aggr.items():
            if ag.rem <= 0:
                continue
            if not (ag.rem < ag.size or oid in self._printed):
                self.stats["aggressors_refused"] += 1
                continue
            for a in self.agents:
                if not a.full:
                    continue
                for o in a.orders:
                    if o.state is OrderState.ACTIVE and reaches(o, ag.side, ag.px):
                        self._record(a, o, a.model.shared_remainder(o, oid, ag.rem, ag.size), self.ts)
        self.book.settle()
        # Without order information a crossing order is seen only as a level feed shows it:
        # if it rests when its timestamp ends (then no real order is left at its price or
        # better on our side, so we would have been first). Its type is unknown: it fills.
        for a, o, oid in self._pending.values():
            r = self.book.orders.get(oid)
            if r is not None and o.state is OrderState.ACTIVE and reaches(o, r.side, r.px):
                self._record(a, o, a.model.shared_rest(o, r.qty), self.ts)
        self._reset_ts_state()

    def _reset_ts_state(self) -> None:
        self._aggr.clear()
        self._printed.clear()
        self._pending.clear()

    def flush(self) -> None:
        """End of input: close the last exchange timestamp (deferred fills, aggressors)."""
        if self.synced and self.ts:
            self._close_ts()

    def _housekeep(self, ts: int) -> None:
        for a in self.agents:
            keep = []
            for o in a.orders:
                if o.state is OrderState.PENDING and o.active_ts <= ts:
                    if o.cancel_ts is not None and o.cancel_ts <= o.active_ts:
                        o.state = OrderState.DONE
                    elif a.model.activate(o, self.book):
                        o.state = OrderState.ACTIVE
                    else:
                        o.state = OrderState.DONE
                        o.rejected = True
                        a.stats["post_only_rejects"] += 1
                        if a.live[o.side] is o:
                            a.live[o.side] = None
                if o.state is not OrderState.DONE and o.cancel_ts is not None and o.cancel_ts <= ts:
                    o.state = OrderState.DONE
                if o.state is not OrderState.DONE:
                    keep.append(o)
            a.orders = keep

    # ---------------------------------------------------------------------------------------
    def on_event(self, ev: Event) -> None:
        for f in self.fair:
            f.on_event(ev)
        if isinstance(ev, Gap):
            self.stats["gaps"] += 1
            self.synced = False
            for a in self.agents:
                a.drop_all()
            self._reset_ts_state()  # tidy only: every order those entries point at is gone
            return
        if isinstance(ev, Snapshot):
            self.book.load(ev)
            self.synced = True
            self.ts = max(self.ts, ev.ts)
            self.mid2_ts = self._mid2()
            self.stats["snapshots"] += 1
            return
        if not self.synced:
            return

        ts = ev.ts
        if ts > self.ts:
            if self.ts:
                self._close_ts()
            self.ts = ts
            self.mid2_ts = self._mid2()
            for a in self.agents:
                a.ledger.advance(ts, self.mid2_ts)
            self._housekeep(ts)
        self.stats["events"] += 1

        # 2. models see the event before the book applies it
        if isinstance(ev, Trade):
            self.stats["trades"] += 1
            l2t = L2Trade(ev.ts, ev.px, ev.qty, ev.passive_side)
            aggr = ev.buy_oid if ev.aggressor is Side.BID else ev.sell_oid
            self._printed.add(aggr)
            ag = self._aggr.get(aggr)
            # A market buy by value is created with size 0: its size is not known, so its
            # prints are not capped (they are its own executions and cannot exceed it).
            size = None if ag is None or ag.size <= 0 else ag.size
            for a in self.agents:
                m = a.model
                for o in a.orders:
                    if o.state is not OrderState.ACTIVE or o.side is not ev.passive_side:
                        continue
                    if is_through(o, ev.px):
                        q = m.shared_through(o, ev, size)
                    elif ev.px == o.px:
                        q = (
                            m.on_print_l3(o, ev, self.book)
                            if m.uses_ids
                            else m.on_print_l2(o, l2t, self.view)
                        )
                    else:
                        continue
                    self._record(a, o, q, ts)
        else:
            assert isinstance(ev, (Add, Change, Delete))
            old = self.book.orders.get(ev.oid)
            # An incoming order (or a resting one moved to a new price) that reaches our price.
            incoming = isinstance(ev, Add) or (
                isinstance(ev, Change) and old is not None and (old.px != ev.px or old.side != ev.side)
            )
            arrives = incoming and not isinstance(ev, Delete) and ev.qty > 0
            taker = not isinstance(ev, Delete) and may_take(ev.sub)
            if isinstance(ev, Add) and ev.oid not in self.book.orders and self.book.crosses(ev.side, ev.px):
                self._aggr[ev.oid] = _Aggr(ev.side, ev.px, ev.qty, ev.qty)
            elif ev.oid in self._aggr and not isinstance(ev, Add):
                self._aggr[ev.oid].rem = ev.qty
            touched: list[tuple[Side, int, int]] = []
            if old is not None:
                touched.append((old.side, old.px, self.book.level_qty(old.side, old.px)))
            if not isinstance(ev, Delete) and (old is None or old.px != ev.px or old.side != ev.side):
                touched.append((ev.side, ev.px, self.book.level_qty(ev.side, ev.px)))
            aggressive = isinstance(ev, Add) and ev.oid in self._aggr
            for a in self.agents:
                m = a.model
                for o in a.orders:
                    if o.state is not OrderState.ACTIVE:
                        continue
                    if arrives and reaches(o, ev.side, ev.px):
                        if not a.full:
                            if a.cross_passive:
                                # decided when the timestamp ends: does the order rest?
                                self._pending[(id(a), id(o), ev.oid)] = (a, o, ev.oid)
                        elif (aggressive or a.cross_passive) and strictly_better(o, self.book.best(o.side)):
                            if taker:
                                self._record(a, o, m.shared_cross(o, ev.oid, ev.qty), ts)
                            else:
                                a.stats["crossings_refused"] += 1
                    if m.uses_ids and o.state is OrderState.ACTIVE:
                        m.on_order_event(o, ev, self.book)
            # 3. apply
            if isinstance(ev, Add):
                self.book.add(ev)
            elif isinstance(ev, Change):
                self.book.change(ev)
            else:
                self.book.delete(ev)
            for side, px, before in touched:
                after = self.book.level_qty(side, px)
                if after == before:
                    continue
                d = LevelDelta(ts, side, px, after - before, after)
                for a in self.agents:
                    if a.model.uses_ids:
                        continue
                    for o in a.orders:
                        if o.state is OrderState.ACTIVE and o.side is side and o.px == px:
                            a.model.on_level(o, d, self.view)

        # 4. strategies
        top = (self.book.best_bid(), self.book.best_ask())
        top_changed = top != self._top
        self._top = top
        crossed = self.book.crossed()
        if crossed:
            self.stats["crossed_events"] += 1
        for a in self.agents:
            a.strategy.observe(ts, self.book)
            filled = a.stats["fill_events"] != a.stats["_seen_fills"]
            if not (top_changed or filled or ts >= a.next_timer) or crossed:
                continue
            a.stats["_seen_fills"] = a.stats["fill_events"]
            a.next_timer = ts + a.timer_us
            self._requote(a, ts)

    def _requote(self, a: Agent, ts: int) -> None:
        if ts < self.quote_from:
            return
        want = a.strategy.quotes(ts, self.book, a.ledger.inv)
        if want is None:  # the strategy leaves its orders as they are
            return
        for side, q in ((Side.BID, want.bid), (Side.ASK, want.ask)):
            cur = a.live[side]
            if cur is not None and cur.state is OrderState.DONE:
                a.live[side] = cur = None
            if q is None:
                if cur is not None:
                    a.cancel(ts, side)
                    a.last_action[side] = ts
                continue
            if cur is not None and abs(cur.px - q.px) <= a.strategy.requote_ticks:
                continue
            if ts - a.last_action[side] < a.min_requote_us:
                continue
            if cur is not None:
                a.cancel(ts, side)
            a.last_action[side] = ts
            if a.max_ahead is not None and self.book.level_qty(side, q.px) > a.max_ahead:
                a.stats["queue_too_long"] += 1  # the old order is gone, no new one joins
                continue
            a.submit(ts, side, q)

    # ---------------------------------------------------------------------------------------
    def report(self, final: bool = False) -> dict[str, Any]:
        mid2 = self.last_mid2
        out: dict[str, Any] = {
            "pair": self.pair,
            "ts": self.ts,
            "engine": dict(self.stats),
            "book_anomalies": dict(self.book.anomalies),
            "book_counts": dict(self.book.counts),
            "agents": {},
        }
        if self.fair:
            out["fair_values"] = {f.name: f.report() for f in self.fair}
        for a in self.agents:
            snap: dict[str, Any] = {} if mid2 is None else a.ledger.snapshot(self.ts, mid2, final=final)
            snap["strategy"] = a.strategy.name
            snap["model"] = a.model.name
            snap["latency_ms"] = a.latency_us / 1000
            snap["cross_passive"] = a.cross_passive
            snap["order_info"] = a.order_info
            snap["orders"] = {k: v for k, v in a.stats.items() if not k.startswith("_")}
            snap["model_stats"] = dict(a.model.stats)
            out["agents"][a.name] = snap
        return out
