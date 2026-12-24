"""Shared test helpers: run recorder lines through sequencer + engine with directly placed
paper orders (no strategy)."""

from __future__ import annotations

from typing import Any

from market_maker.bitstamp import PAIRS, parse_record
from market_maker.engine import Agent, PairEngine
from market_maker.events import Side
from market_maker.ledger import Fill, Ledger
from market_maker.queue import MODELS, PaperOrder
from market_maker.strategy import Hold
from market_maker.stream import Sequencer

SPEC = PAIRS["btcusd"]


class LogLedger(Ledger):
    """A ledger that also keeps when each fill happened (tests compare fill sequences)."""

    def fill(self, f: Fill) -> None:
        log: dict[int, int] = self.__dict__.setdefault("log", {})
        log[f.ts] = log.get(f.ts, 0) + f.qty
        super().fill(f)


def hold_agent(model: str, latency_us: int = 0, cross_passive: bool = True, order_info: bool = True) -> Agent:
    return Agent(
        f"hold/{model}",
        Hold(lot=100_000, max_lots=1000, tick=1),
        MODELS[model](),
        LogLedger(SPEC.price_decimals),
        latency_us=latency_us,
        cross_passive=cross_passive,
        order_info=order_info,
    )


def place(
    agent: Agent, side: Side, px: int, qty: int, active_ts: int, cancel_ts: int | None = None
) -> PaperOrder:
    o = PaperOrder(len(agent.orders) + 1, side, px, qty, active_ts, active_ts)
    o.cancel_ts = cancel_ts
    agent.orders.append(o)
    agent.live[side] = o
    return o


def run_records(records: list[dict[str, Any]], agents: list[Agent]) -> PairEngine:
    eng = PairEngine("btcusd", SPEC.price_decimals, agents)
    seq = Sequencer()
    for rec in records:
        _, ev = parse_record(rec, {"btcusd": SPEC})
        if ev is None:
            continue
        for e in seq.push(ev):
            eng.on_event(e)
    eng.flush()
    return eng


def filled(agent: Agent) -> int:
    return agent.ledger.vol_buy + agent.ledger.vol_sell


def fill_log(agent: Agent) -> dict[int, int]:
    """Exchange timestamp -> size filled at it."""
    return dict(agent.ledger.__dict__.get("log", {}))
