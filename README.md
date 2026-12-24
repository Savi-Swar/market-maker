# market-maker

A paper market maker on a live public crypto order book, built to measure, not to make money.
Fills are simulated exactly from queue position on an order-level (L3) feed, and every paper
dollar is attributed to its source. No real orders are ever sent.

**Status (2026-12-24):** plumbing built and tested; pilot pending; no scored results yet.

## Problem

Most retail market-making backtests report one P&L number from an L2 feed, filling paper orders
with a guess about queue position. Two questions get skipped:

1. **Where does the P&L come from?** Spread captured, adverse selection, inventory, and fees
   usually move in opposite directions. A strategy that "makes money" may be earning spread and
   giving it all back to informed flow, or the reverse.
2. **How wrong is the fill model?** On an L2 feed you cannot know how much size is ahead of you
   in the queue. Common approximations (back of queue from L2 size, fill on touch, pro-rata)
   can each move the answer by more than the strategy's edge.

This project answers both on live data, with a pre-registered forward test. A losing market
maker with a clean adverse-selection breakdown is a valid result.

## Approach

- **Venue: Bitstamp's public WebSocket v2** (`live_orders_<pair>` + `live_trades_<pair>`). It
  publishes every order event with its id and every print with both order ids, with no account
  or key. Coinbase Exchange's `full` channel was the first choice; on 2026-12-24 it refused
  unauthenticated subscriptions ("level2, level3, and full channels now require
  authentication"), see [DECISIONS.md](DECISIONS.md) D-1.
- **L3 book** rebuilt from the feed: snapshot sync with buffered replay, aggressive orders held
  aside until their timestamp settles, time priority per level. Missed messages are detected from
  the feed's own chain (each order message names the one before it): a break drops the pair's
  paper orders and resyncs, and is counted. Checked against later REST
  snapshots at their own exchange time by a lagged shadow book.
- **Queue simulator.** A paper order joins the back of its price level. Under the L3 rule it
  fills only after every order that was ahead of it is gone, when a print hits an order that
  arrived after it, when an order crosses it while it is alone at the top, or when an
  aggressive order sweeps through or ends with size left. Five L2 approximations run beside it
  on the same events: back of queue (cancels from behind), proportional cancels, fill on
  touch, pro-rata, and trade-through only.
- **Attribution.** For each fill, `s q (M - p)` splits exactly into spread `s q (m - p)`,
  adverse selection `s q (m(t+h) - m)` and inventory `s q (M - m(t+h))`, kept in integer units
  so the identity holds to the unit. Markouts at 1 s, 10 s and 60 s. Fees at Bitstamp's public
  maker schedule (base tier and top tier).
- **Agents.** Two control strategies, naive touch-joining and Avellaneda-Stoikov, each under
  every fill model, plus L3 sensitivity agents (order latency 10 ms and 500 ms; crossing fills
  from aggressive orders only). Savi's own strategy is added after its decisions are signed
  off (DECISIONS.md).
- **Forward test.** Prediction bands frozen and pushed before any scored data, a verifier pass
  on the scorer, a pin tag, then 2 to 4 weeks of live sessions scored once.

### Phase 2 (planned): a learned short-horizon fair value

The same recorded L3 feed trains a model of mid-price moves over 1 s, 10 s and 60 s from book
and order-flow features (order-flow imbalance, queue depletion, trade signs). A linear or
logistic baseline is compared with one small sequence model (DeepLOB-style CNN/LSTM or a small
transformer), on a strict time split with no leakage across it; training uses the development
window only. The measured question: plugged into the same quoting strategy as its fair value,
does the model cut the adverse-selection component against the plain mid or the microprice? It
is scored in the same forward test with its own frozen prediction. Reported: out-of-sample
accuracy or R² with error bars, the adverse-selection change in USD per fill, and any decay over
the weeks. Feature and model choices are Savi's (DECISIONS.md D-17 to D-21). Built so far:
the causal feature and label builder (`features.py`, tested for causality by rewriting the
future) and the ridge and logistic baselines on a purged time split (`ml.py`); no model has
been trained on real data yet. Raw data for it is recorded on one laptop only (never
published, see D-2) in a compact container, `compact.py`: about 8 bytes per order message
against about 500 as JSON, with every message checked to decode back to the original before
it is accepted (156,442 of 156,442 lines of a real 6-minute recording round-trip; replaying
the compact file gives the same session output as replaying the raw one). The recorder stops
on battery power, a closed lid, low disk or a full store and logs every gap (`store.py`).

Related: [exchange-engine](https://github.com/Savi-Swar/exchange-engine) project 2 grades
backtest fill simulators against Nasdaq ITCH's true queue. This repo does not repeat that
work; it applies the same question to a live crypto venue whose public feed is order-level.

## What is verified so far

- **Fill rules against a real matching engine** (`tests/test_truth.py`). A small price-time
  exchange emits Bitstamp-format messages. The same seeded order flow runs twice: once as is
  (the feed the models read) and once with a hidden "ghost" order (its true fills). Over 200
  cases with the ghost about one resting order's size, the L3 model reproduces the ghost's
  fills exactly in every case. The L2 approximations miss in 3 to 27 cases each. With a ghost
  of 50 to 400 lots (the flow's orders are 1 to 60), the no-impact assumption breaks: L3
  misses 3 of 200 cases, with 35 lots of total error against 399 or more for every L2
  approximation. These counts are pinned by `test_truth_counts_match_readme`.
- **Each fill rule is load-bearing.** `scripts/mutants.py` breaks each of 22 rules (queue
  ahead, cancel timing, dedup, crossing, credit cap, remainder, latency, fill marking, each L2
  model's own rule) in a copy of HEAD; the test suite fails for all 22.
- **Book rebuild against the venue.** In a 6-minute live smoke run on 2026-12-24 (local, not a
  result), the rebuilt book equalled all 10 REST snapshots taken during the run: every level's
  size and every order id, compared at each snapshot's own exchange time.
- **Attribution identity** holds exactly for every agent, every round (checked in code and in
  tests against an independent mark-to-market).

## Results

None yet. The pilot and the forward test have not run. This section will hold the scored
numbers, against the frozen bands, when they exist.

## How to run

```bash
uv sync
make check                       # lint, types, tests, frozen-prediction check
uv run market-maker live --minutes 30 --out results/local/session.jsonl
uv run market-maker live --minutes 5 --out scratch/a.jsonl --record scratch/raw.jsonl.zst  # local only
uv run market-maker replay scratch/raw.jsonl.zst --out scratch/b.jsonl
```

Output is aggregate JSON lines (one per 10-minute round): per agent fills, notional, P&L
components, markouts, fees, inventory, order counts, and feed health (sequencer counts, feed
delay histogram, book-check match rates). It never contains prices, order ids or book levels.

## Limits

- **No impact.** Paper fills never remove liquidity from the real book, and other traders do
  not react to our quotes. This is why the L3 rule matches the true fills for small paper orders
  (one lot is about one resting order's size) and not for large ones: an order big enough to
  change what later traders do breaks the assumption, as the synthetic test shows (3 of 200
  cases miss with 50 to 400 lot orders).
- **Post-only crossings are unknowable.** An incoming order that would cross only our paper
  quote may have been post-only (rejected in reality) or a plain limit (a fill). The default
  counts it as a fill; an L3 sensitivity agent counts only aggressive orders.
- **Latency is assumed**, not measured: 100 ms order entry and cancel, with 10 ms and 500 ms
  sensitivity agents.
- **Hidden or iceberg liquidity**, if Bitstamp has any, is invisible; prints on unseen orders
  and priority violations are counted to bound it.
- **Fees** come from Bitstamp's public schedule as read on 2026-12-24 (0.30% maker at the base
  tier, 0.00% at the top tier); the schedule page itself was read through excerpts and is
  flagged for a direct check.
- **Mid as fair value** for markouts and spread capture.
