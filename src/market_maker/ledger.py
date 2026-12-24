"""Paper P&L and its attribution.

For fill i (sign s = +1 buy / -1 sell, size q, price p, mid m at the fill, mid m(t+h) a horizon
h later, mid M at the end) the mark-to-market P&L before fees splits exactly:

    s q (M - p) = s q (m - p)            spread captured
                + s q (m(t+h) - m)       adverse selection (markout at h)
                + s q (M - m(t+h))       inventory (holding the position past h)

Fees are a separate line at the venue's maker rate. The identity is exact because all three
terms are kept as integers in "x2 units" (qty units x twice the price units; mids are kept as
bid + ask so the half never rounds). Markouts at every horizon are recorded; the primary
horizon (``primary_us``) is the one the decomposition uses. A markout whose horizon runs past
the end of the session is marked at the end mid and counted as clipped.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from market_maker.events import QTY_SCALE, Side


@dataclass(slots=True)
class Fill:
    ts: int
    side: Side
    px: int
    qty: int
    mid2: int
    model: str = ""


@dataclass(slots=True)
class _Pending:
    due: int
    sq: int  # s * q
    mid2: int  # mid2 at the fill


@dataclass(slots=True)
class Ledger:
    price_decimals: int
    horizons_us: tuple[int, ...] = (1_000_000, 10_000_000, 60_000_000)
    primary_us: int = 60_000_000
    fee_bps: dict[str, float] = field(default_factory=lambda: {"base": 30.0, "top": 0.0})

    inv: int = 0  # qty units
    cash2: int = 0  # x2 units: -sum s q 2p
    spread2: int = 0
    inv_term2: int = 0  # resolved part of the inventory term (needs the end mid; see snapshot)
    notional: int = 0  # sum q p (qty units x price units)
    n_fills: int = 0
    n_buy: int = 0
    n_sell: int = 0
    vol_buy: int = 0
    vol_sell: int = 0
    max_abs_inv: int = 0
    clipped: int = 0
    _as2: dict[int, int] = field(default_factory=dict)
    _pending: dict[int, deque[_Pending]] = field(default_factory=dict)
    # Inventory term: sum over fills of s q (M - m(t+h)) = M * sum(s q) - sum(s q m(t+h)).
    _sq_mh2: int = 0  # sum s q m(t+h)*2 over resolved primary markouts
    _sq_resolved: int = 0  # sum s q over resolved primary markouts
    _last_ts: int = 0
    _inv_time: int = 0  # integral of |inv| dt (qty units x us)

    def __post_init__(self) -> None:
        if self.primary_us not in self.horizons_us:
            raise ValueError("primary horizon must be one of the horizons")
        for h in self.horizons_us:
            self._as2[h] = 0
            self._pending[h] = deque()

    # ---- events --------------------------------------------------------------------------
    def advance(self, ts: int, mid2: int | None) -> None:
        """Time moves to ``ts``; ``mid2`` is the mid in force just before ``ts``."""
        if self._last_ts:
            self._inv_time += abs(self.inv) * (ts - self._last_ts)
        self._last_ts = ts
        if mid2 is None:
            return
        for h, dq in self._pending.items():
            while dq and dq[0].due <= ts:
                p = dq.popleft()
                self._resolve(h, p, mid2)

    def _resolve(self, h: int, p: _Pending, mid2_h: int) -> None:
        self._as2[h] += p.sq * (mid2_h - p.mid2)
        if h == self.primary_us:
            self._sq_mh2 += p.sq * mid2_h
            self._sq_resolved += p.sq

    def fill(self, f: Fill) -> None:
        s = f.side.sign
        sq = s * f.qty
        self.inv += sq
        self.cash2 -= sq * 2 * f.px
        self.spread2 += sq * (f.mid2 - 2 * f.px)
        self.notional += f.qty * f.px
        self.n_fills += 1
        if s > 0:
            self.n_buy += 1
            self.vol_buy += f.qty
        else:
            self.n_sell += 1
            self.vol_sell += f.qty
        self.max_abs_inv = max(self.max_abs_inv, abs(self.inv))
        for h in self.horizons_us:
            self._pending[h].append(_Pending(f.ts + h, sq, f.mid2))

    # ---- reporting -----------------------------------------------------------------------
    def _usd(self, x2: int) -> float:
        return float(x2) / (2.0 * math.pow(10, self.price_decimals) * QTY_SCALE)

    def snapshot(self, ts: int, mid2: int, final: bool = False) -> dict[str, Any]:
        """Totals as of ``ts`` with the end mid ``mid2``. Pending markouts are marked at
        ``mid2`` (counted as clipped when ``final``). Does not change the ledger unless final."""
        as2 = dict(self._as2)
        sq_mh2 = self._sq_mh2
        sq_res = self._sq_resolved
        n_pending = 0
        for h, dq in self._pending.items():
            for p in dq:
                as2[h] += p.sq * (mid2 - p.mid2)
                if h == self.primary_us:
                    sq_mh2 += p.sq * mid2
                    sq_res += p.sq
                    n_pending += 1
        if final:
            self.clipped += n_pending
        total2 = self.cash2 + self.inv * mid2
        inventory2 = mid2 * sq_res - sq_mh2
        notional_usd = self.notional / math.pow(10, self.price_decimals) / QTY_SCALE
        fees = {k: notional_usd * bps / 1e4 for k, bps in self.fee_bps.items()}
        out: dict[str, Any] = {
            "ts": ts,
            "fills": self.n_fills,
            "buys": self.n_buy,
            "sells": self.n_sell,
            "vol_buy": self.vol_buy / QTY_SCALE,
            "vol_sell": self.vol_sell / QTY_SCALE,
            "notional_usd": notional_usd,
            "inv": self.inv / QTY_SCALE,
            "max_abs_inv": self.max_abs_inv / QTY_SCALE,
            "inv_abs_time": self._inv_time / QTY_SCALE / 1e6,  # base-ccy seconds
            "pnl_prefee_usd": self._usd(total2),
            "spread_usd": self._usd(self.spread2),
            "adverse_usd": {str(h // 1_000_000): self._usd(v) for h, v in as2.items()},
            "inventory_usd": self._usd(inventory2),
            "fees_usd": fees,
            "pending_markouts": n_pending,
            "clipped_markouts": self.clipped,
            # exact integer check of the identity: spread + adverse(primary) + inventory == total
            "identity_ok": self.spread2 + as2[self.primary_us] + inventory2 == total2,
        }
        return out
