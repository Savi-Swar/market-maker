"""Quoting strategies. Two baselines (controls) live here; Savi's strategy is a later decision.

A strategy maps the book and the inventory to at most one bid and one ask. Every parameter
default is a "proposed" decision in DECISIONS.md.

- ``NaiveTouch``: join the best bid and best ask with a fixed size; no skew. Stops quoting the
  side that would push inventory past the cap.
- ``AvellanedaStoikov``: Avellaneda & Stoikov (2008), worked in basis points of the mid so the
  same parameters fit any pair. Reservation price r = m - q gamma sigma^2 tau and total spread
  gamma sigma^2 tau + (2 / gamma) ln(1 + gamma / k), with q in lots, sigma the EWMA volatility
  of 1 s mid returns (bps per sqrt second) and tau a fixed horizon (the stationary form).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import ClassVar

from market_maker.book import Book
from market_maker.fairvalue import FairValue


@dataclass(frozen=True, slots=True)
class Quote:
    px: int
    qty: int


@dataclass(slots=True)
class Quotes:
    bid: Quote | None
    ask: Quote | None


class Strategy:
    name: ClassVar[str] = "base"
    requote_ticks: int = 0  # move an order only if the wanted price differs by more than this

    def __init__(self, lot: int, max_lots: int, tick: int) -> None:
        self.lot = lot
        self.max_lots = max_lots
        self.tick = tick

    def observe(self, ts: int, book: Book) -> None:
        """Called on every event with the updated book (for estimators)."""

    def quotes(self, ts: int, book: Book, inv: int) -> Quotes | None:
        """Wanted quotes, or None to leave the current orders untouched."""
        raise NotImplementedError

    def _caps(self, inv: int, q: Quotes) -> Quotes:
        cap = self.max_lots * self.lot
        if inv + self.lot > cap:
            q.bid = None
        if inv - self.lot < -cap:
            q.ask = None
        return q


class Hold(Strategy):
    """Never touches orders (tests submit paper orders directly)."""

    name = "hold"

    def quotes(self, ts: int, book: Book, inv: int) -> Quotes | None:
        return None


class NaiveTouch(Strategy):
    name = "naive"

    def quotes(self, ts: int, book: Book, inv: int) -> Quotes:
        b, a = book.best_bid(), book.best_ask()
        if b is None or a is None or b >= a:
            return Quotes(None, None)
        return self._caps(inv, Quotes(Quote(b, self.lot), Quote(a, self.lot)))


@dataclass(slots=True)
class EwmaVol:
    """EWMA variance of mid log returns sampled on a fixed clock, in bps^2 per second."""

    sample_us: int = 1_000_000
    half_life_s: float = 300.0
    warmup: int = 60
    var: float = 0.0
    n: int = 0
    _next: int = 0
    _last_mid2: int | None = None
    _alpha: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        dt = self.sample_us / 1e6
        self._alpha = 1 - 0.5 ** (dt / self.half_life_s)

    def update(self, ts: int, mid2: int | None) -> None:
        if mid2 is None:
            return
        if self._last_mid2 is None:
            self._last_mid2, self._next = mid2, ts + self.sample_us
            return
        while ts >= self._next:
            r = math.log(mid2 / self._last_mid2) * 1e4
            per_s = r * r / (self.sample_us / 1e6)
            self.var = per_s if self.n == 0 else self.var + self._alpha * (per_s - self.var)
            self.n += 1
            self._last_mid2 = mid2
            self._next += self.sample_us

    @property
    def ready(self) -> bool:
        return self.n >= self.warmup

    @property
    def sigma_bps(self) -> float:
        return math.sqrt(self.var)


class AvellanedaStoikov(Strategy):
    name = "as"

    def __init__(
        self,
        lot: int,
        max_lots: int,
        tick: int,
        gamma: float = 0.05,  # per lot per bp
        k: float = 1.5,  # per bp
        tau_s: float = 60.0,
        requote_bps: float = 0.25,
        vol: EwmaVol | None = None,
        fair: FairValue | None = None,
        skew_mult: float = 1.0,
        max_sigma_bps: float | None = None,
    ) -> None:
        super().__init__(lot, max_lots, tick)
        self.gamma, self.k, self.tau_s, self.requote_bps = gamma, k, tau_s, requote_bps
        self.vol = vol or EwmaVol()
        self.fair = fair  # None: the mid (the paper's choice)
        # Phase 2 variants (D-22). skew_mult scales the inventory term of the reservation
        # price only (the spread keeps gamma); above max_sigma_bps (EWMA volatility, bps per
        # sqrt second) the strategy quotes only the side that reduces its inventory.
        self.skew_mult = skew_mult
        self.max_sigma_bps = max_sigma_bps

    def observe(self, ts: int, book: Book) -> None:
        self.vol.update(ts, book.mid2())

    def offsets_bps(self, q_lots: float) -> tuple[float, float]:
        """(reservation offset from mid, half spread), both in bps."""
        s2t = self.vol.var * self.tau_s
        r_off = -q_lots * self.gamma * s2t * self.skew_mult
        half = (self.gamma * s2t + (2 / self.gamma) * math.log(1 + self.gamma / self.k)) / 2
        return r_off, half

    def quotes(self, ts: int, book: Book, inv: int) -> Quotes:
        m2 = book.mid2()
        if m2 is None or not self.vol.ready:
            return Quotes(None, None)
        b, a = book.best_bid(), book.best_ask()
        assert b is not None and a is not None
        mid = m2 / 2
        r_off, half = self.offsets_bps(inv / self.lot)
        if self.fair is not None:  # centre on the fair value instead of the mid
            r_off += self.fair.offset_bps(ts, book)
        bps = mid * 1e-4
        bid = math.floor((mid + (r_off - half) * bps) / self.tick) * self.tick
        ask = math.ceil((mid + (r_off + half) * bps) / self.tick) * self.tick
        bid = min(bid, a - self.tick)  # post-only: never cross
        ask = max(ask, b + self.tick)
        self.requote_ticks = max(0, int(self.requote_bps * bps / self.tick))
        q = self._caps(inv, Quotes(Quote(bid, self.lot), Quote(ask, self.lot)))
        if self.max_sigma_bps is not None and self.vol.sigma_bps > self.max_sigma_bps:
            # too volatile: only the side that brings the inventory back toward zero
            if inv >= 0:
                q.bid = None
            if inv <= 0:
                q.ask = None
        return q


STRATEGIES: dict[str, type[Strategy]] = {s.name: s for s in (NaiveTouch, AvellanedaStoikov)}
