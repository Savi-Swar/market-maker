"""Normalized market events.

Prices and quantities are integers so that every sum is exact:

- price: in units of 10**-price_decimals of the quote currency (cents for BTC/USD);
- qty: in units of 10**-8 of the base currency (satoshis for BTC).

Timestamps are exchange microtimestamps (int microseconds since the epoch). ``recv_us`` is the
local receive time, kept only to measure feed delay.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import IntEnum

QTY_DECIMALS = 8
QTY_SCALE = 100_000_000  # 10**QTY_DECIMALS


class Side(IntEnum):
    BID = 0  # buy
    ASK = 1  # sell

    @property
    def sign(self) -> int:
        """+1 for a buy, -1 for a sell (the sign of the inventory change when filled)."""
        return 1 if self is Side.BID else -1

    @property
    def other(self) -> Side:
        return Side.ASK if self is Side.BID else Side.BID


@dataclass(frozen=True, slots=True)
class Add:
    ts: int
    oid: int
    side: Side
    px: int
    qty: int


@dataclass(frozen=True, slots=True)
class Change:
    """A resting order's remaining quantity (and possibly price) changed, id unchanged."""

    ts: int
    oid: int
    side: Side
    px: int
    qty: int


@dataclass(frozen=True, slots=True)
class Delete:
    ts: int
    oid: int
    side: Side
    px: int
    qty: int = 0  # remaining size at deletion (an IOC remainder; 0 after a full fill)


@dataclass(frozen=True, slots=True)
class Trade:
    """A print. ``aggressor`` is the side of the incoming order (BID = a buy took the ask)."""

    ts: int
    tid: int
    px: int
    qty: int
    aggressor: Side
    buy_oid: int
    sell_oid: int

    @property
    def passive_side(self) -> Side:
        return self.aggressor.other

    @property
    def passive_oid(self) -> int:
        return self.sell_oid if self.aggressor is Side.BID else self.buy_oid


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A full order-level book. Orders are (px, qty, oid) in the venue's listed order."""

    ts: int
    bids: tuple[tuple[int, int, int], ...]
    asks: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class Gap:
    """The feed was interrupted (disconnect, reconnect request, sequence problem)."""

    ts: int
    reason: str


Event = Add | Change | Delete | Trade | Snapshot | Gap


def to_units(s: str | Decimal, decimals: int) -> int:
    """Exact decimal string -> integer units. Raises if the value has more decimals."""
    d = Decimal(s) if isinstance(s, str) else s
    scaled = d.scaleb(decimals)
    if scaled != scaled.to_integral_value():
        raise ValueError(f"{s} has more than {decimals} decimals")
    return int(scaled)
