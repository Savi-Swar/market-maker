"""Bitstamp public WebSocket v2 / HTTP v2 wire format -> normalized events.

Channels (public, no account): ``live_orders_<pair>`` (order_created / order_changed /
order_deleted, one message per order event, with order ids) and ``live_trades_<pair>``
(prints with both order ids). The REST ``/api/v2/order_book/<pair>/?group=2`` endpoint gives
the full order-level book as ``[price, amount, order_id]`` rows with a microtimestamp.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from market_maker.events import (
    QTY_DECIMALS,
    Add,
    Change,
    Delete,
    Event,
    Gap,
    Side,
    Snapshot,
    Trade,
    to_units,
    to_units_nearest,
)

WS_URL = "wss://ws.bitstamp.net"
REST_BOOK_URL = "https://www.bitstamp.net/api/v2/order_book/{pair}/?group=2"


@dataclass(frozen=True, slots=True)
class PairSpec:
    """Venue facts for one pair. price_decimals from /api/v2/markets (2 for BTC/USD, ETH/USD)."""

    pair: str
    price_decimals: int
    tick: int = 1  # in price units

    def px(self, s: str) -> int:
        return to_units(s, self.price_decimals)

    def px_nearest(self, s: str) -> tuple[int, bool]:
        return to_units_nearest(s, self.price_decimals)

    def to_float_px(self, px: int) -> float:
        return px / math.pow(10, self.price_decimals)


PAIRS: dict[str, PairSpec] = {
    "btcusd": PairSpec("btcusd", 2),
    "ethusd": PairSpec("ethusd", 2),
}


class FeedError(RuntimeError):
    pass


def orders_channel(pair: str) -> str:
    return f"live_orders_{pair}"


def trades_channel(pair: str) -> str:
    return f"live_trades_{pair}"


def subscribe_messages(pair: str) -> list[str]:
    return [
        json.dumps({"event": "bts:subscribe", "data": {"channel": ch}})
        for ch in (orders_channel(pair), trades_channel(pair))
    ]


def channel_pair(channel: str) -> str | None:
    for prefix in ("live_orders_", "live_trades_"):
        if channel.startswith(prefix):
            return channel[len(prefix) :]
    return None


class ChainCheck:
    """Missed-message detector for the orders channels.

    Every ``live_orders`` message carries ``event_id`` and ``pre_event_id``; on one channel,
    ``pre_event_id`` is the previous message's ``event_id`` (observed 2026-12-24: 156,121 of
    156,121 consecutive messages; not in Bitstamp's public docs). A message whose
    ``pre_event_id`` differs from the last ``event_id`` seen on its channel means something in
    between was not delivered. A null ``pre_event_id`` after the first message counts too:
    the venue's page describes it as a restart that needs a full recovery (read through
    excerpts, never observed). The first message on a channel after ``reset`` has nothing to
    compare with. Messages without an ``event_id`` (trades) are ignored; an order message
    without one (never seen) is counted in ``unchecked``.
    """

    def __init__(self) -> None:
        self._last: dict[str, str] = {}
        self.checked: Counter[str] = Counter()  # by channel
        self.breaks: Counter[str] = Counter()
        self.unchecked: Counter[str] = Counter()  # order messages with no usable event_id

    def reset(self) -> None:
        """A new connection: the next message on each channel has no predecessor."""
        self._last.clear()

    def broke(self, msg: dict[str, Any]) -> bool:
        eid, pre = msg.get("event_id"), msg.get("pre_event_id")
        ch = str(msg.get("channel", ""))
        if not isinstance(eid, str):
            # if the venue drops or retypes the id, the check goes blind: say so in numbers
            if ch.startswith("live_orders_") and str(msg.get("event", "")).startswith("order_"):
                self.unchecked[ch] += 1
            return False
        last = self._last.get(ch)
        self._last[ch] = eid
        if last is None:
            return False
        self.checked[ch] += 1
        if pre != last:
            self.breaks[ch] += 1
            return True
        return False


def _qty(d: dict[str, Any], key: str = "amount") -> int:
    return to_units(str(d[f"{key}_str"]), QTY_DECIMALS)


def parse_ws(msg: dict[str, Any], spec: PairSpec) -> Event | None:
    """One decoded WebSocket message -> an event, or None for control messages."""
    ev = msg.get("event")
    data = msg.get("data") or {}
    if ev == "order_created":
        return Add(
            int(data["microtimestamp"]),
            int(data["id_str"]),
            Side(int(data["order_type"])),
            spec.px(str(data["price_str"])),
            _qty(data),
            int(data.get("order_subtype", 0)),
        )
    if ev == "order_changed":
        return Change(
            int(data["microtimestamp"]),
            int(data["id_str"]),
            Side(int(data["order_type"])),
            spec.px(str(data["price_str"])),
            _qty(data),
            int(data.get("order_subtype", 0)),
        )
    if ev == "order_deleted":
        # A market order's delete line carries its average execution price, which is off the
        # tick grid (seen live 2026-12-24: 8 decimals on a 2-decimal pair). The price of a
        # deleted order is never used, so it is rounded and flagged instead of refused.
        px, exact = spec.px_nearest(str(data["price_str"]))
        return Delete(
            int(data["microtimestamp"]),
            int(data["id_str"]),
            Side(int(data["order_type"])),
            px,
            _qty(data),
            exact,
        )
    if ev == "trade":
        return Trade(
            int(data["microtimestamp"]),
            int(data["id"]),
            spec.px(str(data["price_str"])),
            _qty(data),
            Side(int(data["type"])),  # 0: buy aggressor, 1: sell aggressor
            int(data["buy_order_id"]),
            int(data["sell_order_id"]),
        )
    if ev == "bts:request_reconnect":
        return Gap(0, "request_reconnect")
    if ev == "bts:error":
        raise FeedError(f"venue error: {data}")
    return None  # bts:subscription_succeeded, heartbeats, ...


def parse_snapshot(book: dict[str, Any], spec: PairSpec) -> Snapshot:
    def rows(side: list[list[str]]) -> tuple[tuple[int, int, int], ...]:
        return tuple((spec.px(p), to_units(a, QTY_DECIMALS), int(oid)) for p, a, oid in side)

    return Snapshot(int(book["microtimestamp"]), rows(book["bids"]), rows(book["asks"]))


# What the parser raises for a message it refuses (FeedError, a venue error, is not one of them).
PARSE_ERRORS = (ValueError, KeyError, TypeError, ArithmeticError)


def parses(msg: dict[str, Any], specs: dict[str, PairSpec]) -> bool:
    """False for a message on one of our channels that the parser refuses."""
    pair = channel_pair(msg.get("channel", ""))
    if pair is None or pair not in specs:
        return True
    try:
        parse_ws(msg, specs[pair])
    except PARSE_ERRORS:
        return False
    return True


def parse_record(rec: dict[str, Any], specs: dict[str, PairSpec]) -> tuple[str | None, Event | None]:
    """A recorder line -> (pair, event). See recorder.py for the line format."""
    kind = rec["c"]
    if kind == "ws":
        msg = json.loads(rec["m"])
        pair = channel_pair(msg.get("channel", ""))
        if msg.get("event") == "bts:request_reconnect":
            return None, Gap(0, "request_reconnect")
        if pair is None or pair not in specs:
            if msg.get("event") == "bts:error":
                raise FeedError(f"venue error: {msg.get('data')}")
            return None, None
        return pair, parse_ws(msg, specs[pair])
    if kind == "rest":
        pair = rec["pair"]
        if pair not in specs:
            return None, None
        return pair, parse_snapshot(json.loads(rec["m"]), specs[pair])
    if kind == "check":
        return None, None  # book-check snapshots are compared by the session, not replayed
    if kind == "gap":
        return rec.get("pair"), Gap(0, str(rec["m"]))
    raise ValueError(f"unknown record kind {kind!r}")
