# Decisions

Each decision has the default the code uses now, the alternatives, and a one-line reason.
Work proceeds on the defaults. **Strategy decisions are Savi's** (marked S): they are
"proposed" until Savi signs the line. Measurement and plumbing decisions (marked M) are
proposed by the build session; Savi may overrule any of them. A changed decision is recorded
here with its date, and, if it touches a frozen prediction, in a dated addendum under `prereg/`.

Savi's strategy work starts after the Akuna test on 2027-01-09. Control batches these
sign-offs to Savi.

---

## Venue, data and host

### D-1 Venue: Bitstamp public WebSocket v2 (M)

- **Default:** Bitstamp `live_orders_<pair>` (order_created / order_changed / order_deleted, each
  with the order id) and `live_trades_<pair>` (prints with buy and sell order ids), plus the
  REST `order_book/<pair>/?group=2` (every resting order with its id). No account, no key.
- **Checked 2026-12-24:** Coinbase Exchange `full` (and `level3`) on wss://ws-feed.exchange.coinbase.com
  answered an unauthenticated subscribe with "Failed to subscribe", reason "level2, level3, and
  full channels now require authentication". Using it would need an account and API key, which
  needs Savi's own words.
- **Alternatives:** Kraken WebSocket v2 `level3` (needs an auth token); Bitfinex raw books `R0`
  (order-level but its public trades carry no order ids, so a print cannot be tied to a resting
  order); Coinbase with an account (Savi's call).
- **Why:** of the free, no-account feeds found, Bitstamp's is the only one where every print names
  both orders, which is what an exact queue position needs. Measured on 2026-12-24: about 230
  order adds a second on BTC/USD, and the rebuilt book equalled 10 of 10 REST snapshots.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-2 Data terms: publish aggregates only (M)

- **Default:** raw messages are never committed, never put in artifacts, never printed in public
  logs. Recording to disk (`--record`) is for local debugging only and stays gitignored; the
  forward test does not record. Outputs hold aggregates of our own paper agents and feed-health
  counts, with no prices, order ids or book levels (pinned by
  `test_session_output_holds_no_raw_market_data`).
- **Terms read 2026-12-24:** Bitstamp's API page offers a data license for redistribution and
  commercial use (partners@bitstamp.net); I found no statement on personal, non-commercial
  recording, so nothing raw is published. REST limits: 400 requests a second, 10,000 per 10
  minutes; we make about 4 REST calls an hour per pair, plus up to 5 per reconnect. The WebSocket may send
  `bts:request_reconnect`; we reconnect and resync.
- **Reading adopted 2026-12-24 (Control):** private recording for research, never
  redistributed. For phase 2 the raw feed is recorded on Savi's Mac only (`market-maker
  record`), in `~/Projects/.mm-data/`, outside every git repository: only while on AC power
  with the lid open, at most 15 GB, and only while at least 20 GiB of disk stays free. It is
  never uploaded, committed, put in an artifact or printed in a public log. If Bitstamp's
  terms turn out to forbid even private recording, the store is deleted and phase 2 stops.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-3 Host for the forward test: this repo's scheduled workflow (M)

- **Default:** a GitHub Actions workflow in this public repo runs one live session at a time
  (`concurrency: forward`, 330 minutes, inside the 355-minute job limit), every 6 hours,
  and commits each session's aggregate JSON to the `forward-results` branch. The job is green
  whatever the session's exit code, so failures do not email Savi; the exit code is data.
- **Alternatives:** `~/Projects/bin/offload` dispatched from the Mac (needs the Mac awake and on
  AC every 6 hours for weeks; it is often on battery or asleep); the Mac itself on AC (same
  problem, plus it shares the machine with timing work).
- **Why:** independent of the laptop, free for public repos, one runner slot out of the
  account's 20, and no new accounts. Gaps between sessions (scheduler delay) are measured and
  reported as coverage.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

---

## Strategy (Savi's calls)

### D-4 Instruments (S)

- **Proposed:** BTC/USD and ETH/USD, both run, scored pooled and per pair.
- **Alternatives:** BTC/USD only; add a wider-spread pair (spread in bps is far larger than
  BTC's one cent, so spread capture is not negligible).
- **Why:** the two most liquid Bitstamp USD pairs, one-tick spreads most of the time, so queue
  position is what decides fills, which is the fill-model question.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-5 Lot size and inventory cap (S)

- **Proposed:** 0.001 BTC and 0.02 ETH per quote (about 50 USD), at most 5 lots long or short.
- **Alternatives:** 0.0002 BTC (the venue's stated minimum); a notional-based lot.
- **Why:** above the 10 USD minimum, small next to typical top-of-book size, so the no-impact
  assumption is reasonable.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-6 Fair value (S)

- **Proposed:** the mid, (best bid + best ask) / 2, for quoting and for markouts.
- **Alternatives:** microprice (size-weighted mid); a short-horizon trade-flow-adjusted mid.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-7 Control strategy 1: naive touch-joining (S)

- **Proposed:** quote the best bid and best ask with one lot, no skew; requote when the top of
  book moves (at most once per 100 ms per side) and once a second otherwise.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-8 Control strategy 2: Avellaneda-Stoikov (S)

- **Proposed:** the stationary form in basis points of the mid: reservation price
  `m - q gamma sigma^2 tau`, total spread `gamma sigma^2 tau + (2/gamma) ln(1 + gamma/k)`, with
  q in lots, sigma the EWMA volatility of 1-second mid log returns (half-life 300 s, 60-sample
  warm-up), gamma = 0.05 per lot per bp, k = 1.5 per bp, tau = 60 s; move an order only when the
  wanted price differs by more than 0.25 bp; never cross the book.
- **Why:** gamma gives about 1 bp of skew per lot at typical BTC volatility; k puts the quotes
  about 1 bp from the mid, so this control sits behind the touch where naive sits at it.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-9 When to pull quotes (S)

- **Proposed:** no quotes while the book is crossed or not synced; on a feed gap every paper
  order is withdrawn at once (its queue position is unknown) and the strategy requotes after
  the next snapshot sync. No other pulling rules in the controls.
- **Alternatives:** pull on large prints, on volatility spikes, or ahead of scheduled news.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-10 Savi's strategy (S, open)

- To decide after 2027-01-09: fair value, spread, inventory skew, quote-pulling rules,
  instrument. It runs as a new agent beside the controls, under every fill model, with its own
  prediction file frozen before its forward test.
- Savi: ______ (open: no default to sign; Savi's own strategy, after 2027-01-09)

---

## Measurement

### D-11 Order latency (M)

- **Default:** 100 ms from decision to the order resting at the venue, and the same for a
  cancel to take effect (fills can happen while a cancel is in flight; they are counted).
  L3 sensitivity agents run at 10 ms and 500 ms.
- **Why:** a cloud machine far from the venue; Bitstamp's feed arrived 100 to 200 ms after its
  exchange timestamps on the local smoke run (clock offset included).
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-12 Attribution horizon and markouts (M)

- **Default:** markouts at 1 s, 10 s and 60 s against the mid; the exact three-way split uses
  60 s (adverse selection = the 60 s markout; inventory = what holding the position earned
  after that). A markout running past the session end is marked at the end mid and counted.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-13 Crossing orders that rest in the real book (M)

- **Default (changed 2026-12-24 after Verifier 2's review of PR 1):** the feed's
  `order_subtype` decides. A maker-or-cancel order (5) never fills us: the venue cancels it if
  it would trade. A fill-or-kill order (6) fills us only through its own prints. Every other
  type that reaches our quote while we would be first trades with us, including an
  immediate-or-cancel order (4) that found no real order. The aggressor-remainder rule needs
  evidence the order traded (a print, or a size below its created size).
- **What an L2 model sees:** a crossing order only if it rests when its timestamp ends, with
  no type, so it counts a fill. `l3:queue-only` is exact queue position with that view;
  `l2_back:prints-only` is an L2 model that counts no fill from the book crossing its quote;
  `l3:aggr-only` fills only from orders that were aggressive in the real book.
- **Why:** before this change the L3 model filled on orders the venue had refused (Verifier 2
  measured 8% of naive L3 volume on BTC/USD and 7% on ETH/USD from never-traded orders, and
  the remainder rule's volume was almost all from them). In a 6-minute recording 99% of the
  orders that rested were maker-or-cancel, so the old default counted mostly fills that could
  not have happened.
- **Market orders (added 2026-12-24, from the first two recorded hours):** subtypes 1 and 2
  (and some of 20 and 24) are market orders. They are created and deleted inside one
  microsecond and never rest. A sell is created at price 0 with its size, so the rules above
  apply as written. A buy by value is created at 999999999.00 with size 0: its size is not
  known, so its prints are not capped by it (they are its own executions), and it fills a
  paper ask only through those prints. Its delete line carries its average execution price,
  which is off the tick grid; a deleted order's price is never used, so it is rounded and
  counted (`off_grid_delete_prices`). 36 such orders in 2.1 hours on the two pairs; one had
  an off-grid delete price, and that one message ended both pilot sessions of 2026-12-24.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-14 Fill models compared (M)

- **Default:** L3 exact (the truth), and five L2 approximations: back of queue with cancels
  assumed behind us, proportional cancels, fill on touch, pro-rata, trade-through only. Exact
  rules are in `src/market_maker/queue.py`; each has a test that fails if the rule changes.
  Two more agents split the L2 error into queue position and order type (D-13).
- **Event order (added 2026-12-24):** every model reads the feed in exchange-time order,
  with the prints of a timestamp ahead of its order messages. The venue sends prints and
  order messages on two channels, and in the first two recorded hours 29% of BTC/USD prints
  and 23% of ETH/USD prints arrived after order messages with a later exchange timestamp
  (median 8 ms late, at most 168 ms). In arrival order a level model sees the level shrink
  first and the print later and counts one execution twice, which is an error of the wiring
  and not of level data: an L2 feed carries the same timestamps. So the session holds each
  event for `reorder_ms` (500) of arrival time and releases by exchange timestamp; an event
  that still misses its place is counted (`reorder.late`). On the recordings so far (development data) the
  effect on fill counts has no fixed direction. With the touch-joining strategy the level
  models moved by under 2% either way, pro-rata rose about 10% on BTC/USD, and the L3 model
  moved by under 1% on the 2.1 hours and the 6-minute recording, by 1.9% (214 to 210) on the
  12-minute one, and by up to 4% on a reviewer's (corrected 2026-12-30; it said under 1% on all of
  mine). With Avellaneda-Stoikov
  it is larger: back of queue fell 13%, and the L3 model went from 209 to 248 fills on
  BTC/USD in 2.1 hours and from 59 to 47 on ETH/USD in a reviewer's 40 minutes.
  Simulated time is exchange time, so the hold delays no simulated decision.
- **Inside one timestamp the prints go first.** The other order (order messages first) is
  also defensible, and the choice is not immaterial. A reviewer replayed two recordings both
  ways (development data, not a result). 4 minutes: the notional of 10 of 44 agents differed,
  by at most 2.3% (ETH/USD touch; back of queue, trade-through and queue-only about 1.1%;
  BTC/USD pro-rata 0.8%), and the L3 agents did not move. 40 minutes: notional or P&L
  differed for 18 of 44 agents; the largest were ETH/USD Avellaneda-Stoikov at L3 with 10 ms
  latency (notional 1,186 against 899, 24%) and with pro-rata (9,589 against 8,355, 13%);
  the zero-latency L3 agents kept their notional and differed by 3 to 7 fills.
- **Alternative:** order messages first inside a timestamp; or run both and report the
  difference as its own line.
- **Alternative:** arrival order (`reorder_ms: 0`), which is what a naive consumer of the two
  channels gets; the gap it adds can be reported as a separate line.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-15 Fees (M)

- **Default:** maker fee on traded notional at Bitstamp's public schedule: 30 bps at the base
  tier (under 10,000 USD of 30-day volume) and 0 bps at the top tier (over 1 bn USD), both
  reported, plus the pre-fee P&L. Read 2026-12-24 through excerpts of
  bitstamp.net/fee-schedule/; to confirm on the page itself.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-16 Sessions (M)

- **Default:** each session starts flat, runs 330 minutes, and marks any inventory left at
  the end at the mid (no simulated flattening cost). Inventory does not carry across sessions.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

---

## Phase 2: learned short-horizon fair value (added 2026-12-24 at Savi's direction via Control)

### D-17 Prediction target (S)

- **Proposed:** the sign and size of the mid-price change over 1 s, 10 s and 60 s after each
  sample, in bps; mid = (best bid + best ask) / 2 from the rebuilt L3 book; samples every
  200 ms of exchange time (`features.py`), each using only events before it.
- **Alternatives:** microprice change; classify up/flat/down with a dead band; sample on a
  clock (every 100 ms) instead of on events.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-18 Features (S)

- **Proposed:** order-flow imbalance over several windows, top-of-book and depth imbalance,
  queue depletion rate at the best levels, signed trade volume and count, spread, recent
  volatility, time since the last best-price change. All computed causally from the L3 events.
- **Alternatives:** raw top-10 book snapshots as model input (DeepLOB style), with no hand
  features.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-19 Models (S)

- **Proposed:** a linear (ridge) regression and a logistic classifier as baselines, against one
  small sequence model: a DeepLOB-style CNN + LSTM on the last 100 book states, or a small
  transformer. Both sized to train on a laptop or a free runner (no GPU spend).
- **Built 2026-12-24 (`seqmodel.py`), each default proposed:** a 1-D convolution (16
  channels, 5 taps) over the last 50 samples (10 s at 200 ms) of the D-18 features, then a
  GRU (32 units) and a linear head with one output per horizon; about 6,600 weights. Squared
  error on labels scaled by their training standard deviation; Adam, 8 epochs at most; the
  last 20% of the development window, after a purge gap, picks the epoch to keep. Training
  uses PyTorch on a CPU; a session runs the trained model through a numpy forward pass that
  is tested against PyTorch, so runners need no PyTorch. The input is the hand features, not
  raw book levels (the DeepLOB input stays the alternative in D-18). A model file records
  the share of a zero forecast's validation loss that its kept epoch removes (`val_skill`);
  proposed rule: a model with `val_skill` at or below 0 is reported as such and is not given
  to a session.
- **Alternatives:** raw top-10 levels as input; a small transformer in place of the GRU; a
  longer window; Huber loss for the heavy-tailed labels; classification with a dead band.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-20 Data split and leakage rules (M)

- **Proposed:** strict time split: a development window (train and validate, walk-forward
  inside it) then a held-out window that is read once, after the phase 2 prediction is frozen.
  A gap of at least the longest horizon (60 s) plus the longest feature window between windows;
  features use only events before the sample time; normalization fitted on training data
  only.
- **Enforced in code (added 2026-12-25, after the verifier's read of PR 3):** `baseline` and
  `fit-linear` refuse a gap under the longest horizon plus the longest window of the features
  file they read (120 s for the defaults); a split never shares a row, whatever the gap. The
  development window's cut applies to labels: a row trains the model only if its label is
  read at or before the cut (`ts + horizon <= cut`; the sequence model, trained on every
  horizon at once, uses the longest), so nothing the book does after the cut moves the model. The model file records the cut, the horizon, the gap and the last label
  time. A label is the mid in force at its due time; if the book has no mid then (one side
  empty), the row is dropped and counted (`dropped_no_mid`), never filled from a later mid.
- **The sequence model's gap (added 2026-12-25, after the verifier's read of PR 4):** a row
  of that model reads its last `window` samples, each with its own feature windows, so its
  smallest gap is the longest horizon + the longest feature window + (`window` - 1) samples:
  129.8 s for the defaults (60 s + 60 s + 49 samples), and `fit-seq` and `eval-seq` default
  to 130 s. The same gap is used in three places and refused when smaller: between the rows
  the model is fitted on and its validation rows; between the model's last training row and
  the split it is scored at (`eval-seq` refuses a model trained closer than that, so train
  with `--until-unix` at or before split - gap + longest horizon); and for the ridge it is
  compared with. That ridge is the one `baseline` fits: standardized on the rows a gap before
  the split, penalty chosen by walk-forward inside them. `eval-seq` also refuses a features
  file that is not the model's (other feature names, another feature config) and rows out of
  time order.
- **Coverage (added 2026-12-24):** the Mac records only on AC power, so the data has gaps.
  `market-maker coverage` reports hours recorded per UTC day and every gap with its cause
  (battery, lid, sleep, disk, error). Rows never cross a gap (each span is its own segment),
  and the held-out window is chosen as whole spans, so no test window straddles a gap. The
  coverage table is published with the result. A span that never ended cleanly (process
  killed, power lost) is counted only up to its last closed hourly file, with the reason
  `unterminated`; whatever its last, partly written file holds is not counted, and not used
  when the store is read as a directory (`replay`, `features`): a store read takes only the
  files the coverage log has as closed, in the order written. Naming that file directly still
  reads it up to its last whole block.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-21 Economic test (S)

- **Proposed:** the same quoting strategy run twice in the forward test, once with the model's
  fair value and once with the plain mid (and once with the microprice). The primary measure is
  the adverse-selection component (60 s markout) in USD per fill, with a session bootstrap
  interval; secondary: out-of-sample R² or accuracy per horizon, and weekly decay.
- **Built 2026-12-24 (`fairvalue.py`), each default proposed:** the strategy is the
  Avellaneda-Stoikov control under the L3 model at the default latency, with its reservation
  price centred on mid + offset. Agents: `as/l3` (mid), `as:micro/l3` (microprice of the best
  quotes; runs in every session from the start, it needs no training) and `as:linear/l3` (the
  ridge forecast of the 10 s mid move; runs only for a pair with a fitted model) and
  `as:seq/l3` (the sequence model's 10 s output, same rule). The forecast
  is clipped to +-5 bps and counts as 0 when its newest feature sample is more than 1 s old.
  The forecast is the move from the mid at the sample time (at most 200 ms earlier on the
  feature clock, 1 s at the limit) and is added to the mid at quote time.
  **Alternative:** anchor it to the sample-time mid, so a move already made since the sample
  is taken off the forecast.
  Markouts and the attribution stay against the mid for every agent, so the three are
  compared on one scale.
- **The fitted model is a file of parameters** (feature means, scales, weights, intercept and
  the training window), fitted on the development window only (`market-maker fit-linear
  --until-unix`). It holds no market data, so it can be committed for the sessions to load;
  it is committed before the phase 2 prediction is frozen and not changed after.
- **Pilot note (2026-12-25):** like every other proposed default, `as:micro/l3` runs in the
  unscored pilot sessions from the merge on. Nothing is scored before the pin tag, and the
  pin tag freezes whatever is signed here.
- **Alternatives:** the 1 s or 60 s horizon; the sequence model's forecast in place of the
  ridge one (D-19); skew the spread instead of the centre; pull the quote on the side the
  forecast is against.
- Savi: signed as the default, 2026-12-29 ("are you waiting on things for me. i okay everything!", relayed by Control)

### D-22 Phase 2 variants: six one-change agents on the held-out recording (S)

Added 2026-12-30 at Savi's direction via Control ("5-6 more variants, so one weak result
doesn't leave us with nothing"), before the phase 2 held-out window opens. Prediction:
`prereg/phase2-variants.md`, tag `phase2-variants-1`. Every value below is proposed.

- **Proposed:** six agents under the L3 model at the default latency, each one change from a
  base agent that runs beside it on the same events, replayed offline on the recording made
  in the phase 2 held-out window (a replay, not a forward test; sessions do not run them):

  | agent | base | the one change |
  | --- | --- | --- |
  | `as:wide/l3` | `as/l3` | k = 0.75 instead of 1.5: the fixed part of the spread is 2.58 bps instead of 1.31 |
  | `as:skew/l3` | `as/l3` | three times the inventory skew of the reservation price, same spread |
  | `as:inv2/l3` | `as/l3` | inventory cap of 2 lots instead of 5 |
  | `as:calm/l3` | `as/l3` | while the EWMA volatility is above 0.7 bps per sqrt second, quote only the side that brings the inventory back toward zero (its usual full lot), and neither side when flat |
  | `as:linear/l3` | `as/l3` | reservation price centred on the ridge's 10 s forecast (D-21's agent, with the model files frozen by `phase2-1`) |
  | `naive:front/l3` | `naive/l3` | join the touch only if at most 150 lots rest at that price when the agent decides; an order already resting is kept |

- **Where the two thresholds come from** (development data only, three development spans,
  the first 6 million records of each for the volatility and 2.5 million of two of them for
  the queue): the median EWMA volatility at `as/l3`'s requotes was 0.60 to 0.77 bps per sqrt
  second on BTC/USD and 0.64 to 0.73 on ETH/USD, so 0.7 splits the time about in half; the
  median size resting at the touch when `naive/l3` joined it was 142 to 156 lots on BTC/USD
  and 180 lots on ETH/USD, so 150 lots keeps about half the joins.
- **Why the queue filter is on the naive agent.** `as/l3` quotes at a price nobody else is
  at: in the same samples the size resting at its price when it joined was zero for at
  least 90% of its BTC/USD joins and at least half of its ETH/USD joins. A queue rule would
  change almost nothing there. The naive agent joins the touch, where there is a queue.
- **Measure:** pre-fee P&L in bps of traded notional, variant minus base (primary), and the
  ratio of filled notional; one-hour blocks, a block bootstrap, and Holm's correction over
  the twelve comparisons (six variants on two pairs). Every one is reported.
- **Alternatives:** other values of each parameter; a volatility rule that pulls both sides
  (it would leave the inventory open while it waits); a queue rule that also cancels an order
  whose queue has not moved; the sequence model's forecast as a seventh variant (left out:
  phase2-1 predicts it does not beat the ridge at 10 s, and its inference would make the
  replay several times slower).
- Savi: ______
