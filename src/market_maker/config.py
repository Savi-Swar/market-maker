"""Run configuration. Every default here is a "proposed" decision in DECISIONS.md."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from market_maker.bitstamp import PAIRS
from market_maker.engine import Agent
from market_maker.events import QTY_SCALE
from market_maker.fairvalue import FairValue, LinearModel, LinearSpec, Microprice, SeqModel
from market_maker.ledger import Ledger
from market_maker.queue import MODELS
from market_maker.seqmodel import SeqSpec
from market_maker.strategy import AvellanedaStoikov, NaiveTouch, Strategy


@dataclass(frozen=True)
class Config:
    pairs: tuple[str, ...] = ("btcusd", "ethusd")
    # Lot per pair in base units (D-5): about 50 USD at late-2026 prices, above the venue's
    # 10 USD minimum and small next to typical top-of-book size.
    lots: dict[str, float] = field(default_factory=lambda: {"btcusd": 0.001, "ethusd": 0.02})
    max_lots: int = 5
    latency_ms: float = 100.0  # order entry and cancel latency (D-6)
    latency_variants_ms: tuple[float, ...] = (10.0, 500.0)  # L3-only sensitivity agents
    aggressive_only_variant: bool = True  # L3 agent that ignores passive crossings (D-13)
    queue_only_variant: bool = True  # L3 queue position, an L2 feed's view of the rest (D-13)
    prints_only_variant: bool = True  # L2 back-of-queue that fills from prints alone (D-13)
    horizons_s: tuple[int, ...] = (1, 10, 60)
    primary_horizon_s: int = 60  # the horizon the decomposition uses (D-7)
    fee_bps: dict[str, float] = field(default_factory=lambda: {"base": 30.0, "top": 0.0})
    strategies: tuple[str, ...] = ("naive", "as")
    models: tuple[str, ...] = tuple(MODELS)
    as_gamma: float = 0.05
    as_k: float = 1.5
    as_tau_s: float = 60.0
    as_requote_bps: float = 0.25
    # Phase 2 (D-21): Avellaneda-Stoikov centred on a fair value other than the mid, under
    # the L3 model only. "linear" needs a fitted model per pair (model parameters, no data).
    fair_values: tuple[str, ...] = ("micro",)
    linear_models: dict[str, str] = field(default_factory=dict)  # pair -> path of a LinearSpec
    seq_models: dict[str, str] = field(default_factory=dict)  # pair -> path of a SeqSpec
    seq_horizon_s: int = 10  # which of the sequence model's outputs centres the quotes
    # Phase 2 variants (D-22, prereg/phase2-variants.md): an L3 agent with one thing changed
    # from its base, named ``<strategy>:<variant>/l3`` (``VARIANTS``). None by default: only a
    # replay started with ``--variants`` runs them.
    variants: tuple[str, ...] = ()
    variant_wide_k: float = 0.75  # as:wide: half the base k, about twice the fixed spread
    variant_skew_mult: float = 3.0  # as:skew: three times the inventory skew, same spread
    variant_inv_max_lots: int = 2  # as:inv2: inventory cap of 2 lots, not 5
    # as:calm: while the EWMA volatility is above this (bps per sqrt second), quote only the
    # side that reduces the inventory
    variant_calm_sigma_bps: float = 0.7
    # naive:front: join the touch only if at most this many lots rest there (the queue ahead)
    variant_front_lots: float = 150.0
    round_s: int = 600
    # how long an event is held so prints and order messages can be put in exchange-time
    # order (D-14); 0 = arrival order
    reorder_ms: float = 500.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def make_fair(cfg: Config, pair: str) -> dict[str, FairValue]:
    """The pair's shared fair-value sources, by name. "linear" is left out for a pair
    without a fitted model."""
    out: dict[str, FairValue] = {}
    for name in cfg.fair_values:
        if name == "micro":
            out[name] = Microprice()
        elif name == "linear":
            if pair in cfg.linear_models:
                out[name] = LinearModel(LinearSpec.load(cfg.linear_models[pair]))
        elif name == "seq":
            if pair in cfg.seq_models:
                out[name] = SeqModel(SeqSpec.load(cfg.seq_models[pair]), cfg.seq_horizon_s * 1_000_000)
        else:
            raise ValueError(f"unknown fair value {name}")
    return out


# variant -> the strategy it changes (its base is that strategy under L3 with nothing changed)
VARIANTS = {"wide": "as", "skew": "as", "inv2": "as", "calm": "as", "front": "naive"}


def variants_config(pairs: tuple[str, ...], round_s: int, linear_models: dict[str, str]) -> Config:
    """The replay that scores the phase 2 variants: ``as/l3`` and ``naive/l3``, the five
    ``VARIANTS`` and ``as:linear/l3``, and nothing else. Every pair needs a linear model file."""
    missing = [p for p in pairs if p not in linear_models]
    if missing:
        raise ValueError(f"no linear model for {missing}")
    return Config(
        pairs=pairs,
        round_s=round_s,
        strategies=("naive", "as"),
        models=("l3",),
        latency_variants_ms=(),
        aggressive_only_variant=False,
        queue_only_variant=False,
        prints_only_variant=False,
        fair_values=("linear",),
        linear_models={p: linear_models[p] for p in pairs},
        variants=tuple(VARIANTS),
    )


def make_strategy(
    cfg: Config, name: str, pair: str, fair: FairValue | None = None, variant: str | None = None
) -> Strategy:
    """``variant``: one of ``VARIANTS`` for this strategy. ``front`` changes nothing in the
    strategy: its filter is the agent's (``make_agents``)."""
    spec = PAIRS[pair]
    lot = round(cfg.lots[pair] * QTY_SCALE)
    if variant is not None and VARIANTS.get(variant) != name:
        raise ValueError(f"unknown variant {variant} of {name}")
    if name == "naive":
        return NaiveTouch(lot, cfg.max_lots, spec.tick)
    if name == "as":
        return AvellanedaStoikov(
            lot,
            cfg.variant_inv_max_lots if variant == "inv2" else cfg.max_lots,
            spec.tick,
            gamma=cfg.as_gamma,
            k=cfg.variant_wide_k if variant == "wide" else cfg.as_k,
            tau_s=cfg.as_tau_s,
            requote_bps=cfg.as_requote_bps,
            fair=fair,
            skew_mult=cfg.variant_skew_mult if variant == "skew" else 1.0,
            max_sigma_bps=cfg.variant_calm_sigma_bps if variant == "calm" else None,
        )
    raise ValueError(f"unknown strategy {name}")


def make_agents(cfg: Config, pair: str, fair: dict[str, FairValue] | None = None) -> list[Agent]:
    spec = PAIRS[pair]
    agents: list[Agent] = []

    def ledger() -> Ledger:
        return Ledger(
            spec.price_decimals,
            horizons_us=tuple(h * 1_000_000 for h in cfg.horizons_s),
            primary_us=cfg.primary_horizon_s * 1_000_000,
            fee_bps=dict(cfg.fee_bps),
        )

    for s in cfg.strategies:
        for m in cfg.models:
            agents.append(
                Agent(
                    f"{s}/{m}",
                    make_strategy(cfg, s, pair),
                    MODELS[m](),
                    ledger(),
                    latency_us=int(cfg.latency_ms * 1000),
                )
            )
        if cfg.aggressive_only_variant:
            agents.append(
                Agent(
                    f"{s}/l3:aggr-only",
                    make_strategy(cfg, s, pair),
                    MODELS["l3"](),
                    ledger(),
                    latency_us=int(cfg.latency_ms * 1000),
                    cross_passive=False,
                )
            )
        if cfg.queue_only_variant:
            agents.append(
                Agent(
                    f"{s}/l3:queue-only",
                    make_strategy(cfg, s, pair),
                    MODELS["l3"](),
                    ledger(),
                    latency_us=int(cfg.latency_ms * 1000),
                    order_info=False,
                )
            )
        if cfg.prints_only_variant:
            agents.append(
                Agent(
                    f"{s}/l2_back:prints-only",
                    make_strategy(cfg, s, pair),
                    MODELS["l2_back"](),
                    ledger(),
                    latency_us=int(cfg.latency_ms * 1000),
                    cross_passive=False,
                )
            )
        for lat in cfg.latency_variants_ms:
            agents.append(
                Agent(
                    f"{s}/l3@{lat:g}ms",
                    make_strategy(cfg, s, pair),
                    MODELS["l3"](),
                    ledger(),
                    latency_us=int(lat * 1000),
                )
            )
    if "as" in cfg.strategies:
        for name, source in (fair or {}).items():
            agents.append(
                Agent(
                    f"as:{name}/l3",
                    make_strategy(cfg, "as", pair, fair=source),
                    MODELS["l3"](),
                    ledger(),
                    latency_us=int(cfg.latency_ms * 1000),
                )
            )
    for v in cfg.variants:
        if v not in VARIANTS:
            raise ValueError(f"unknown variant {v}")
        strat = VARIANTS[v]
        if strat not in cfg.strategies:
            continue
        agents.append(
            Agent(
                f"{strat}:{v}/l3",
                make_strategy(cfg, strat, pair, variant=v),
                MODELS["l3"](),
                ledger(),
                latency_us=int(cfg.latency_ms * 1000),
                max_ahead=round(cfg.variant_front_lots * cfg.lots[pair] * QTY_SCALE)
                if v == "front"
                else None,
            )
        )
    return agents
