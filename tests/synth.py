"""A tiny price-time exchange that emits Bitstamp-format WebSocket messages.

Used to make synthetic fixtures (raw market data never goes in the repo) and as ground truth
for the fill models: the same exogenous order flow runs once without and once with a hidden
"ghost" order. The ghost's true fills come from real price-time matching; the L3 model, which
reads only the ghost-free feed, must reproduce them.

Message order mirrors what the live feed showed (2026-12-24): for a marketable order, the
prints come first, then ``order_created`` at the limit price, ``order_changed`` for each
execution (price shown is the execution price), the resting orders' changes/deletes, and a
final ``order_deleted`` for an IOC remainder, all at one microtimestamp.

Order kinds follow the venue's ``order_subtype``: a plain limit order (0), immediate-or-cancel
(4), maker-or-cancel (5: refused if it would trade) and fill-or-kill (6: refused unless all of
it can trade). A refused order is published as ``order_created`` then ``order_deleted`` with
its whole size at one microtimestamp and no print, as the live feed shows; so is an
immediate-or-cancel order that finds nothing to trade with.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

PRICE_DEC = 2
GHOST = -1  # the ghost order's id
SUBTYPE = {"limit": 0, "ioc": 4, "moc": 5, "fok": 6}


def px_str(px: int) -> str:
    return str(Decimal(px).scaleb(-PRICE_DEC).quantize(Decimal("0.01")))


def amt_str(q: int) -> str:
    return str(Decimal(q).scaleb(-8).quantize(Decimal("0.00000001")))


def order_msg(
    event: str, oid: int, side: int, px: int, qty: int, ts: int, traded: int = 0, sub: int = 0
) -> dict[str, Any]:
    return {
        "data": {
            "id": oid,
            "id_str": str(oid),
            "order_type": side,
            "order_subtype": sub,
            "datetime": str(ts // 1_000_000),
            "microtimestamp": str(ts),
            "amount": qty / 1e8,
            "amount_str": amt_str(qty),
            "amount_traded": amt_str(traded),
            "amount_at_create": amt_str(qty + traded),
            "price": px / 100,
            "price_str": px_str(px),
            "is_liquidation": False,
        },
        "channel": "live_orders_btcusd",
        "event": event,
    }


def trade_msg(tid: int, px: int, qty: int, aggr_side: int, buy: int, sell: int, ts: int) -> dict[str, Any]:
    return {
        "data": {
            "id": tid,
            "timestamp": str(ts // 1_000_000),
            "amount": qty / 1e8,
            "amount_str": amt_str(qty),
            "price": px / 100,
            "price_str": px_str(px),
            "type": aggr_side,
            "microtimestamp": str(ts),
            "buy_order_id": buy,
            "sell_order_id": sell,
        },
        "channel": "live_trades_btcusd",
        "event": "trade",
    }


@dataclass
class _O:
    oid: int
    side: int  # 0 bid, 1 ask
    px: int
    qty: int
    sub: int = 0


@dataclass
class SynthExchange:
    ghost_visible: bool = False
    levels: tuple[dict[int, list[_O]], dict[int, list[_O]]] = field(default_factory=lambda: ({}, {}))
    orders: dict[int, _O] = field(default_factory=dict)
    msgs: list[dict[str, Any]] = field(default_factory=list)
    ghost_fills: int = 0
    ghost_log: dict[int, int] = field(default_factory=dict)  # exchange timestamp -> size filled
    refused: set[int] = field(default_factory=set)  # orders the venue turned away
    tid: int = 1000
    snap: dict[str, Any] | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)

    def best(self, side: int) -> int | None:
        lv = self.levels[side]
        if not lv:
            return None
        return max(lv) if side == 0 else min(lv)

    def _rest(self, o: _O) -> None:
        self.levels[o.side].setdefault(o.px, []).append(o)
        self.orders[o.oid] = o

    def _unrest(self, o: _O) -> None:
        q = self.levels[o.side][o.px]
        q.remove(o)
        if not q:
            del self.levels[o.side][o.px]
        del self.orders[o.oid]

    def place_ghost(self, side: int, px: int, qty: int) -> None:
        self._rest(_O(GHOST, side, px, qty))

    def cancel(self, oid: int, ts: int) -> None:
        o = self.orders.get(oid)
        if o is None or oid == GHOST:
            return
        self._unrest(o)
        self.msgs.append(order_msg("order_deleted", oid, o.side, o.px, o.qty, ts, sub=o.sub))

    def _available(self, side: int, px: int) -> int:
        """Size an incoming order on ``side`` limited at ``px`` could trade with (ghost included)."""
        return sum(
            o.qty
            for lpx, q in self.levels[1 - side].items()
            if (lpx <= px if side == 0 else lpx >= px)
            for o in q
        )

    def limit(self, oid: int, side: int, px: int, qty: int, ts: int, kind: str = "limit") -> None:
        opp = 1 - side
        sub = SUBTYPE[kind]
        ioc = kind == "ioc"
        avail = self._available(side, px)
        if (kind == "moc" and avail > 0) or (kind == "fok" and avail < qty):
            self.refused.add(oid)
            self.msgs.append(order_msg("order_created", oid, side, px, qty, ts, sub=sub))
            self.msgs.append(order_msg("order_deleted", oid, side, px, qty, ts, sub=sub))
            return
        trades: list[dict[str, Any]] = []
        after: list[dict[str, Any]] = []
        rem = qty
        traded = 0
        execs: list[tuple[int, int]] = []
        while rem > 0:
            b = self.best(opp)
            if b is None or (side == 0 and b > px) or (side == 1 and b < px):
                break
            q = self.levels[opp][b]
            r = q[0]
            f = min(rem, r.qty)
            rem -= f
            traded += f
            r.qty -= f
            if r.oid == GHOST:
                self.ghost_fills += f
                self.ghost_log[ts] = self.ghost_log.get(ts, 0) + f
            else:
                self.tid += 1
                buy, sell = (oid, r.oid) if side == 0 else (r.oid, oid)
                trades.append(trade_msg(self.tid, b, f, side, buy, sell, ts))
                execs.append((b, f))
                if r.qty == 0:
                    after.append(order_msg("order_deleted", r.oid, r.side, r.px, 0, ts, f, r.sub))
                else:
                    after.append(order_msg("order_changed", r.oid, r.side, r.px, r.qty, ts, f, r.sub))
            if r.qty == 0:
                self._unrest(r)
        self.msgs.extend(trades)
        if traded == 0:
            self.msgs.append(order_msg("order_created", oid, side, px, qty, ts, sub=sub))
            if ioc:  # published as created then deleted, as the live feed shows
                self.msgs.append(order_msg("order_deleted", oid, side, px, qty, ts, sub=sub))
            else:
                self._rest(_O(oid, side, px, qty, sub))
            return
        self.msgs.append(order_msg("order_created", oid, side, px, qty, ts, sub=sub))
        left = qty
        for epx, f in execs:
            left -= f
            self.msgs.append(order_msg("order_changed", oid, side, epx, left, ts, f, sub))
        self.msgs.extend(after)
        if rem > 0:
            if ioc:
                self.msgs.append(order_msg("order_deleted", oid, side, px, rem, ts, sub=sub))
            else:
                self._rest(_O(oid, side, px, rem, sub))

    def snapshot(self, ts: int) -> dict[str, Any]:
        def rows(side: int) -> list[list[str]]:
            pxs = sorted(self.levels[side], reverse=side == 0)
            return [
                [px_str(p), amt_str(o.qty), str(o.oid)]
                for p in pxs
                for o in self.levels[side][p]
                if o.oid != GHOST
            ]

        return {
            "timestamp": str(ts // 1_000_000),
            "microtimestamp": str(ts),
            "bids": rows(0),
            "asks": rows(1),
        }


@dataclass
class Flow:
    """A seeded exogenous order flow: (ts, kind, args)."""

    cmds: list[tuple[int, str, tuple[Any, ...]]]
    start_ts: int


def make_flow(seed: int, n: int = 600, mid: int = 5_000_000, start_ts: int = 1_798_000_000_000_000) -> Flow:
    rng = random.Random(seed)
    cmds: list[tuple[int, str, tuple[Any, ...]]] = []
    ts = start_ts
    oid = 10_000
    live: list[int] = []
    # initial book: 5 levels a side, several orders each
    for side in (0, 1):
        for lvl in range(1, 6):
            for _ in range(rng.randint(1, 3)):
                oid += 1
                px = mid - lvl if side == 0 else mid + lvl
                cmds.append((ts, "limit", (oid, side, px, rng.randint(1, 50) * 100_000, "limit")))
                live.append(oid)
    ts += 1000
    center = mid
    for _ in range(n):
        ts += rng.choice((1000, 2000, 5000, 20_000))
        u = rng.random()
        if u < 0.40:  # makers: mostly maker-or-cancel, as on the venue; refused if they cross
            oid += 1
            side = rng.randint(0, 1)
            off = rng.randint(0, 4)
            px = center - off if side == 0 else center + 1 + off
            kind = "moc" if rng.random() < 0.8 else "limit"
            cmds.append((ts, "limit", (oid, side, px, rng.randint(1, 40) * 100_000, kind)))
            live.append(oid)
        elif u < 0.67 and live:
            victim = live.pop(rng.randrange(len(live)))
            cmds.append((ts, "cancel", (victim,)))
        elif u < 0.77:  # small immediate-or-cancel probes at or inside the touch; many find nothing
            oid += 1
            side = rng.randint(0, 1)
            d = rng.randint(-1, 2)
            px = center + 1 - d if side == 0 else center + d
            cmds.append((ts, "limit", (oid, side, px, rng.randint(1, 20) * 100_000, "ioc")))
        else:
            oid += 1
            side = rng.randint(0, 1)
            through = rng.randint(0, 3)
            px = center + 1 + through if side == 0 else center - through
            kind = rng.choices(("ioc", "limit", "fok"), (0.6, 0.25, 0.15))[0]
            cmds.append((ts, "limit", (oid, side, px, rng.randint(1, 60) * 100_000, kind)))
            live.append(oid)
            if rng.random() < 0.3:
                center += 1 if side == 0 else -1
    return Flow(cmds, start_ts)


def run_flow(
    flow: Flow,
    ghost: tuple[int, int, int, int] | None = None,
    snap_after: int = 20,
    check_after: tuple[int, ...] = (),
) -> SynthExchange:
    """Run the flow. ``ghost`` = (after_cmd_index, side, px, qty): placed after that command.
    A REST-style snapshot is taken after command ``snap_after`` (``ex.snap``)."""
    ex = SynthExchange()
    for i, (ts, kind, args) in enumerate(flow.cmds):
        if kind == "limit":
            ex.limit(args[0], args[1], args[2], args[3], ts, kind=args[4])
        else:
            ex.cancel(args[0], ts)
        if i == snap_after:
            ex.snap = ex.snapshot(ts)
        if i in check_after:
            ex.checks.append(ex.snapshot(ts))
        if ghost is not None and i == ghost[0]:
            ex.place_ghost(ghost[1], ghost[2], ghost[3])
    return ex


def to_records(ex: SynthExchange, rest_delay_us: int = 30_000) -> list[dict[str, Any]]:
    """Recorder lines: subscription acks, every message with a receive time 50 ms after its
    exchange time, and the REST snapshot delivered ``rest_delay_us`` after its own time, so
    the sequencer has to buffer, drop and replay."""
    assert ex.snap is not None
    snap_ts = int(ex.snap["microtimestamp"])
    first = int(ex.msgs[0]["data"]["microtimestamp"])
    recs: list[dict[str, Any]] = []
    for ch in ("live_orders_btcusd", "live_trades_btcusd"):
        ack = {"event": "bts:subscription_succeeded", "channel": ch, "data": {}}
        recs.append({"r": first, "c": "ws", "m": json.dumps(ack)})
    sent = False
    for m in ex.msgs:
        ts = int(m["data"]["microtimestamp"])
        if not sent and ts > snap_ts + rest_delay_us:
            recs.append(
                {"r": snap_ts + rest_delay_us, "c": "rest", "pair": "btcusd", "m": json.dumps(ex.snap)}
            )
            sent = True
        recs.append({"r": ts + 50_000, "c": "ws", "m": json.dumps(m)})
    if not sent:
        recs.append({"r": snap_ts + rest_delay_us, "c": "rest", "pair": "btcusd", "m": json.dumps(ex.snap)})
    for c in ex.checks:  # delivered ~1 s late, like the live REST book
        r = int(c["microtimestamp"]) + 1_000_000
        idx = next((i for i, x in enumerate(recs) if x["r"] > r), len(recs))
        recs.insert(idx, {"r": r, "c": "check", "pair": "btcusd", "m": json.dumps(c)})
    return recs
