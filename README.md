# market-maker

A paper market maker on a live public crypto order book, built to measure, not to make money.
Fills are simulated from exact queue position on an order-level (L3) feed (where that still
differs from the true fills is under Limits), and every paper dollar is attributed to its source. No real orders are ever sent.

**Status (2026-12-30):** forward test 1 is running (window to 2027-01-15, code at tag
`forward-1`); the phase 2 prediction is frozen (tag `phase2-1`), with a family of six variants
frozen beside it (tag `phase2-variants-1`); both are scored after 2027-01-29. No scored results
yet.

## Problem

Most retail market-making backtests report one P&L number from an L2 feed, filling paper orders
with a guess about queue position. Two questions get skipped:

1. **Where does the P&L come from?** Spread captured, adverse selection, inventory, and fees
   usually move in opposite directions. A strategy that "makes money" may be earning spread and
   giving it all back to informed flow, or the reverse.
2. **How wrong is the fill model?** On an L2 feed you cannot know how much size is ahead of you
   in the queue, or what kind of order just appeared across your quote. Common approximations
   (back of queue from L2 size, fill on touch, pro-rata) can each move the answer by more than
   the strategy's edge.

This project is built to answer both on live data, with a pre-registered forward test. A losing market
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
  arrived after it, when an order that can trade crosses it while it is alone at the top, or
  when an aggressive order sweeps through or ends with size left. Five L2 approximations run
  beside it on the same events: back of queue (cancels from behind), proportional cancels,
  fill on touch, pro-rata, and trade-through only.
- **Order types.** The feed gives each order's type. A maker-or-cancel order (99% of the
  orders that rested in a 6-minute recording) is cancelled by the venue if it would trade, so
  it can never fill our quote; an immediate-or-cancel order that finds nothing is created and
  deleted in one microsecond and would have traded with a quote of ours it reached. The L3
  model uses this. An L2 model cannot: it sees a crossing order only if it rests, as a new
  level, with no type. Two extra agents separate the two kinds of L2 error: `l3:queue-only`
  (exact queue position, L2's view of incoming orders) and `l2_back:prints-only` (an L2 model
  that never counts a fill from the book crossing its quote).
- **Attribution.** For each fill, `s q (M - p)` splits exactly into spread `s q (m - p)`,
  adverse selection `s q (m(t+h) - m)` and inventory `s q (M - m(t+h))`, kept in integer units
  so the identity holds to the unit. Markouts at 1 s, 10 s and 60 s. Fees at Bitstamp's public
  maker schedule (base tier and top tier).
- **Agents.** Two control strategies, naive touch-joining and Avellaneda-Stoikov, each under
  every fill model, plus the two agents above and L3 sensitivity agents (order latency 10 ms
  and 500 ms; crossing fills from aggressive orders only). Savi's own strategy is added after
  its decisions are signed off (DECISIONS.md).
- **L2 against L3.** For each strategy, every L2 approximation is scored against L3 truth over
  the same sessions: the ratio of filled notional, the P&L gap, and each component (spread,
  adverse selection at 1 s, 10 s and 60 s, inventory, pre-fee P&L) as a difference in bps of
  each agent's own notional, all with session bootstrap intervals (`score.py`, `vs_l3`).
- **Forward test.** Prediction bands frozen and pushed before any scored data, a verifier pass
  on the scorer, a pin tag, then 21 days of live sessions scored once. The prediction is
  [`prereg/forward-1.md`](prereg/forward-1.md) (101 bands, 21 days, code at tag `forward-1`).
  The bands test sign and order of magnitude, not precision. Each band comes from three pilot
  sessions by one rule per kind of number: a quantity of one sign spans half the smallest to
  twice the largest pilot magnitude; inventory, whose sign follows the price drift, is the
  pilot range widened by 1 bps each way; fills per hour span a quarter of the smallest to four
  times the largest pilot value, rounded outward to 5; and the feed bands are operating limits,
  not pilot values. 4 of them restate others (after fees = before fees minus
  30 bps) and 1 is an accounting check, so a result is read claim group by claim group, not as
  a count of passes.

### Phase 2: a learned short-horizon fair value

The same recorded L3 feed trains a model of mid-price moves over 1 s, 10 s and 60 s from book
and order-flow features (order-flow imbalance, queue depletion, trade signs). A linear or
logistic baseline is compared with one small sequence model (a convolution + GRU), on a strict time split with no leakage across it; training uses the development
window only. The measured question: plugged into the same quoting strategy as its fair value,
does the model cut the adverse-selection component against the plain mid or the microprice?
That is tested in two steps, each with its own frozen prediction. The first,
[`prereg/phase2-1.md`](prereg/phase2-1.md), scores the models' forecasts offline (out-of-sample
R² against the ridge) on data recorded after the development window. The economic question
(D-21: the adverse-selection change per fill, and any decay over the weeks) runs in a second
forward test after forward-1's window ends; forward-1 runs no learned model. Feature and model
choices are Savi's (DECISIONS.md D-17 to D-19 and D-21; D-20, the data split and leakage rules,
is a measurement rule).

Built so far:
the causal feature and label builder (`features.py`, tested for causality by rewriting the
future; a row whose label comes due while the book has no mid is dropped and counted), the
ridge and logistic baselines on a purged time split (`ml.py`: the two sides never share a row,
a gap under the longest horizon plus the longest window is refused, and a row trains a model
only if its label is read by the end of the development window), and the plug-in
(`fairvalue.py`): the Avellaneda-Stoikov control centred on the mid, on the microprice
(`as:micro/l3`, in every forward-1 session), on a fitted linear forecast (`as:linear/l3`) or on
the sequence model's forecast (`as:seq/l3`), the last two only with a model file (none in
forward-1). The sequence
model (`seqmodel.py`) is a small convolution + GRU over the last 10 s of feature samples,
trained with PyTorch and run in sessions by a numpy forward pass that a test holds equal to
PyTorch's. On synthetic rows whose label depends only on features 3 and 6 samples back it
reaches R² above 0.6 where a ridge on the current row stays within 0.05 of 0; that shows the code can
learn a sequence, and says nothing about the market. It is scored beside the same ridge the
baseline command fits (a test on labels that are linear in the current row holds the two
ridges equal, and within 0.005 of least squares in R²), on rows at least a gap after its last training
row, where the gap also counts the model's own 10 s window; a features file made with other
features or another config is refused. The online forecasts are computed by the same feature
code that made the training rows, and tests check the two give identical features, windows and
forecasts.

On the 46.8 development hours (three folds split at UTC midnights, six fold values per number
below) the ridge explains 2.27 to 4.75% of the variance of the 1 s mid move, 0.95 to 2.93% of
the 10 s move, and nothing at 60 s (-0.02 to 0.16%). The sequence model is worse than the
ridge on BTC/USD at every horizon. On ETH/USD it is ahead of the ridge at 1 s in all three
folds (by 0.0006 to 0.0068 in R²), mixed at 10 s (-0.0101, -0.0021, +0.0018) and behind at
60 s in all three (-0.0794 to -0.0241). These are development numbers, not results: the final
models (ridge on all of it, sequence model on its first 80% by time) and their bands are frozen
in [`prereg/phase2-1.md`](prereg/phase2-1.md), to be scored once on rows recorded from
31 December 2026 00:00 UTC to 29 January 2027 00:00 UTC. Phase 2 is void if either pair has
fewer than 24 hours of such rows (432,000 test windows) or has no `eval-seq` output.

**Six variants on the same held-out recording**
([`prereg/phase2-variants.md`](prereg/phase2-variants.md), tag `phase2-variants-1` pushed
2026-12-30 15:48 UTC, D-22),
frozen before that window opened so that phase 2 does not rest on one number. Each is a
paper agent under the exact queue model with one thing changed from a base agent that runs
beside it, replayed offline on the recording made in the window:

| agent | base | the one change |
| --- | --- | --- |
| `as:wide/l3` | `as/l3` | k = 0.75 instead of 1.5: a fixed spread of 2.58 bps instead of 1.31 |
| `as:skew/l3` | `as/l3` | three times the inventory skew |
| `as:inv2/l3` | `as/l3` | inventory cap of 2 lots instead of 5 |
| `as:calm/l3` | `as/l3` | in high volatility, quote only the side that brings the inventory back toward zero |
| `as:linear/l3` | `as/l3` | the ridge's 10 s forecast as fair value |
| `naive:front/l3` | `naive/l3` | join the touch only when the queue there is short |

Each is compared with its base on both pairs by pre-fee P&L per traded dollar, with a block
bootstrap over one-hour blocks and Holm's correction over the twelve comparisons.
`prereg/phase2-1.md` stays the primary result. All twelve verdicts will be listed here
whatever they show, the void ones included; anything else looked at on that recording is post
hoc and will be labelled so. A rejection means better or worse per dollar traded than the
base, not more dollars earned: most variants trade less than their base, and "earns more"
needs the USD-per-hour interval clear of zero (addendum 1). The same test on four-hour blocks
is reported beside each verdict and decides nothing. The tag was pushed after the verifier had read
the scorer and the bands and before its clearance; one test (the requote clock after a join the
queue filter blocks) and three mutants were added after the tag and pin what the tagged code
does, which is unchanged. A replay is not a forward test, and forward-1 runs none of these
agents.

Raw data for it is recorded on one laptop only (never
published, see D-2) in a compact container, `compact.py`: 8.3 bytes per message on average in the first
2.1-hour span (28.8 MB for 3,475,711 messages). Every message is checked to decode back to the original (same
keys in the same order, same values and number types; whitespace is not kept) before it is
accepted, and is stored as received if it does not, or if a key is written twice. A bare
number may read back spelled differently: 471 of 45,585 messages (1.04%) in one 150-second
live recording carry a small amount that comes back in exponent form; the value, and the amount as text, are kept. Checked on
real data: 156,442 of 156,442 lines of a 6-minute recording round-trip (with keys sorted,
before the key-order check existed), and 39,795 of 39,795 order and trade messages of a
90-second live run pass the key-order check added on 2026-12-25. Replaying the compact file
gives the same session output as replaying the raw one. A read of the store uses only
files the recorder closed. The recorder stops
on battery power, a closed lid, low disk or a full store and logs every gap (`store.py`).

Related: [exchange-engine](https://github.com/Savi-Swar/exchange-engine) project 2 grades
backtest fill simulators against Nasdaq ITCH's true queue. This repo does not repeat that
work; it applies the same question to a live crypto venue whose public feed is order-level.

## What is verified so far

- **Fill rules against a real matching engine** (`tests/test_truth.py`). A small price-time
  exchange emits Bitstamp-format messages, with the venue's order types and refusals. The
  same seeded order flow runs twice: once as is (the feed the models read) and once with a
  hidden "ghost" order (its true fills). What is compared is the fill sequence, the size
  filled at every exchange timestamp, not only the total.
  - Ghost about one resting order's size, 200 cases. In 177 the ghost changes no
    accept-or-refuse decision of the venue, and the L3 model reproduces the fill sequence
    exactly in all 177. In the other 23 the ghost would have turned a maker-or-cancel order
    away or completed a fill-or-kill order, which no feed recorded without it can show; L3
    has the sequence wrong in 6 of them and the total right in all 200.
  - The approximations have the sequence wrong in 46 to 126 of the 200 cases and the total
    wrong in 2 to 20. Exact queue position without order types (`l3:queue-only`) has the
    sequence wrong in 32.
  - Ghost of 50 to 400 lots (the flow's orders are 1 to 60), 200 cases: L3 is exact in all 94
    where no venue decision changes and has the sequence wrong in 48 of the other 106. Its
    total is wrong in 10 cases, 332 lots of error against 672 or more for every other model.
  These counts are pinned by `test_truth_counts_match_readme`.
- **Each rule is load-bearing.** `scripts/mutants.py` breaks each of 645 rules in a copy of
  HEAD; the test suite fails for all 645. 49 are fill and feed rules (queue ahead, cancel
  timing, dedup, crossing, order types, evidence of execution, what a level feed shows,
  re-priced orders, credit cap, remainder, feed gap, latency, fill marking, each L2 model's
  own rule, each named agent's settings, the book check's wait, its counts and each of its
  measures). 144 are forward-test rules: the live client (gap line and new snapshot on a
  missed message, new chain per connection, stop hook, the 60 s silence rule), the
  missed-message chain, the scorer (bps, fees, paired-session gaps, each component's difference from L3 truth, each markout horizon,
  session selection and its bounds, live sessions only, killed and failed sessions, every
  bootstrap statistic, the interval, feed pooling, one session per file and per start,
  coverage cut at the window), the command line (each selection argument, the bands file's
  hash in the output, and refusing to grade a bands file that is not its pinned version in
  the manifest: missing, edited, truncated, lengthened, rewritten with a new pin, or pinned for another path) and the grader (inclusive bounds, missing value, identity, every way
  a bands file can be malformed, a claim on something that is not a number). 36 are the rules for
  market orders, exchange-time order, refused messages, and what counts as a usable
  snapshot (next item). 86 are phase 2 rules: the fair-value plug-in, the feature clock and
  what a sample or label at an event's own time sees, a clean start after a gap, each
  feature's definition, a label due while the book has no mid, the fit window (cut applied to
  labels, penalty chosen inside it), the split and its smallest allowed gap, both baselines
  fitted on training rows only, the metrics and their bootstrap, the three commands, the
  scorer's comparison with the plain-mid twin, and the offline reader giving features the
  event order a session gets. 32 are recorder rules: each guard (battery, unknown power,
  closed lid, free-disk floor, store cap and their default values), sleep handling, file
  rotation, the coverage record of a span that never ended, the container's key-order and
  repeated-key checks, and a store read taking closed files only, in the order written. 113 are
  sequence-model rules: the numpy forward pass against PyTorch, window building, the training
  cut (applied to the longest label) and validation purge, the smallest allowed gap and each
  of its three parts, what the scalers and the zero-forecast loss are fitted on, the shuffle,
  every field of the evaluation table and the ridge it is compared with, the checks that a
  model is scored a gap after its training and on its own features, the online window's
  contiguity and age checks, the recorded validation skill, the stated defaults, and each
  argument of the two commands. 46 are the phase 2 prediction's own tools: the store snapshot
  that names its development and held-out data (whole spans by their start, each range's
  bounds, pauses by their time, a torn last line, unknown lines, file sizes, paths outside
  `raw/`, a target that is not empty or is inside git), the row selection that splits held-out
  rows by their own time (each range's bounds, every range used, segments kept apart across
  files, files made with other features, rows out of time order) and the offline grader (inclusive
  bounds, a missing source, path, null or non-finite value, every way its bands file can be
  malformed, and the pin check and named inputs of `grade-offline`). 139 came with the phase 2
  variants: each variant's one change and that a session runs none of them, the replay
  window (no order before its start, no record at or after its end), the blocks (differences
  of round lines, the final line, a quiet agent, a whole session only, files that overlap or
  differ in commit, configuration, model files or window, a named commit, window and block
  length), the p-value, Holm's adjustment and its family size, and
  the two band rules with their outward rounding, the floor at the development interval,
  the fill ratio's rules on its logarithm, the two void claims, the held-out run's fixed
  settings and its protocol claims, the four-hour sensitivity and the block autocorrelation, and the engine's wait between two
  actions on a side. Reviewers wrote many of them. 121 are reviewers' hand mutants
  as written: 50 on the phase 2 and recorder rules (the verifier's second read of PR 3, 27 of
  which had survived my tests), 58 on the sequence model (PR 4, from a list of 62 of which 33
  had survived), 12 on the scorer's comparison with L3 truth (Verifier 2, PR 5, from a list of
  13 of which 3 had survived, one of them equivalent) and 1 on the store snapshot (Verifier 2,
  PR 8). In PR 2, 69 of the 107 forward-test rules and 7 of the 35 feed fixes came from
  Verifier 2's reads: its surviving mutants and the rules added for its items.
- **Three feed facts found by replaying the first two recorded hours** (2026-12-24, local,
  not a result). Each now has a rule, tests and mutants.
  - *Prints arrive late.* Prints and order messages come on two channels. 1,613 of 5,540
    BTC/USD prints (29.1%) and 386 of 1,662 ETH/USD prints (23.2%) arrived after order
    messages with a later exchange timestamp: 8 to 9 ms late at the median, 168 ms at most.
    In arrival order a level model sees the level shrink, then the print, and counts one
    execution twice (in the test, 3 lots where 1 traded). The order-level model matches the
    print to the order it hit, so it does not count twice, but its fills still depend on the
    order of events: in those hours the touch-joining strategy at L3 went from 1,604 to
    1,599 fills on BTC/USD and 855 to 849 on ETH/USD, and the Avellaneda-Stoikov one from
    209 to 248 and 154 to 156. On a reviewer's 40-minute recording: touch-joining 307 to 303
    and 136 to 131, Avellaneda-Stoikov on ETH/USD 59 to 47. The session now holds events 500 ms and
    feeds every model in exchange-time order, prints first inside a timestamp. Replayed
    through the fixed code, the same hours give no event out of place (0 of 3,474,193), no
    book anomaly, and 16 of 16 book checks exact; in arrival order 29,100 events are out of
    place and the book counts 8 anomalies. Back-of-queue fills, arrival order to exchange
    order (one run, development data): 3,515 to 3,461 on BTC/USD and 5,390 to 5,382 on
    ETH/USD for the touch-joining strategy; 656 to 573 and 1,043 to 915 for the
    Avellaneda-Stoikov one. Pro-rata on BTC/USD moved the other way (5,556 to 6,126).
  - *Market orders.* 36 orders were market orders (subtypes 1 and 2, and some of 20 and 24;
    D-13), each created and deleted inside one microsecond. A buy by value is created with size 0 at 999999999.00,
    and its prints were capped by that size of 0 when its order lines came first: no fill
    for a paper ask it traded through. They are no longer capped.
  - *One message ended a session.* A market order's delete line carries its average
    execution price, with 8 decimals on a 2-decimal pair. The parser raised, and both pilot
    sessions on hosted runners on 2026-12-24 ended on the same message. A deleted order's price is never
    used: it is rounded and counted. Any other message the parser refuses now resets its
    pair (gap, new snapshot) instead of ending the session, and is counted.
- **Order types on real data** (one 6-minute recording, 2026-12-24, local, not a result). Of
  3,658 orders created and deleted whole in one microsecond with no print, 3,030 were
  immediate-or-cancel orders that reached no real order and 628 were maker-or-cancel. Of
  those 628, 501 crossed the rebuilt book, so the venue refused them; the other 127 did not
  cross it, and why they were deleted is not known (a reviewer's recording shows the same
  split: 971 crossing, 425 not). Replaying it with the naive strategy, the L3 model counts 51 fills on
  BTC/USD and 39 on ETH/USD. The five L2 models count 134 to 265 and 264 to 310, because most
  of what crosses their quote is a maker-or-cancel order that would have been refused; exact
  queue position without order types counts 143 and 267. The L2 model that trusts only
  prints counts 29 and 10: it misses the immediate-or-cancel orders. A second, 12-minute
  recording gives the same order: L3 210 and 102, the five L2 models 559 to 832 and 824 to
  856, prints only 104 and 41. The forward test measures what this does to P&L.
  - *Corrected 2026-12-24.* The counts first published here came from replays that fed the
    models in arrival order, in which a print can arrive after order messages with a later
    exchange timestamp and be counted a second time by a level model (see the feed facts
    below). They were: first recording, L3 51 and 39, the five L2 models 134 to 239 and 264
    to 307, prints only 31 and 10; second recording, L3 214 and 102, L2 561 to 762 and 823
    to 851, prints only 122 and 44. The counts above are the same two recordings through the
    fixed code in exchange-time order; the fixed code run in arrival order gives the old
    counts again, number for number.
  - On these two recordings the change has no fixed direction: on BTC/USD in the second
    recording four L2 models fell by under 2%, and pro-rata on BTC/USD rose 10.8% (first
    recording) and 9.1% (second). BTC/USD, second recording: back of queue, proportional, touch and trade-through went from 569, 577, 635,
    561 to 566, 570, 625, 559; pro-rata rose (239 to 265 and 762 to 832 on BTC/USD); L3 went
    from 214 to 210 on one pair of one recording. Exact queue position without order types
    was read again too: 143 and 267 both ways on the first recording, 573 and 824 to 570 and
    825 on the second. As a ratio to L3 (rounded down to 0.1) the five L2 models went from
    2.6-4.6 to 2.6-5.1 times (BTC/USD) and from 6.7-7.8 to 6.7-7.9 times (ETH/USD) on the
    first recording, and from 2.6-3.5 to 2.6-3.9 (BTC/USD) and stayed at 8.0-8.3 (ETH/USD) on the second.
  - Other recordings move differently, so none of this is a rule: on the 2.1 recorded hours
    proportional, touch and trade-through rose slightly on ETH/USD, and on a reviewer's 40
    minutes proportional rose on BTC/USD and pro-rata fell on ETH/USD.
- **Book rebuild against the venue.** The rebuilt book is compared with later REST snapshots
  at each snapshot's own exchange time: every level's size and every order id. In two live
  runs of this code on 2026-12-24 (local, not results) it was equal in 80 of 80 checks: 10
  in a 6-minute run and 70 in a 12-minute run with a check every 20 s. A reviewer's
  independent 5-minute run was equal in 9 of 9 checks on BTC/USD and not in all 9 on ETH/USD
  (at least one check differed; over the 9, 97.8% of top-10 ask levels matched and the lowest
  order-id overlap was 99.8%). The cause was not found. One race that could do it is fixed: the
  comparison used to run when the REST reply was handled, even if feed messages sent before
  the snapshot were still unread (0.1% of messages in the 12-minute run arrived more than a
  second late). It now waits until the stream has passed the snapshot's time by 10 s, and a
  test delivers the reply early to prove it. On the fixed code the reviewer's 8-minute run was
  equal in 30 of 30. Each session reports how many checks were exact and how many could not
  be compared.
- **Attribution identity** holds exactly for every agent, every round (checked in code and in
  tests against an independent mark-to-market).

## Results

None yet. Three unscored pilot sessions set the bands and are excluded from scoring by name
(`prereg/forward-1.md`); the scored window starts with the first session at the pinned commit that started after the
tag was pushed: it runs from 2026-12-25 13:34:45 UTC to 2027-01-15 13:34:45 UTC. This
section will hold the scored numbers, against the frozen bands, when they exist.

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
  change what later traders do breaks the assumption, as the synthetic test shows (the total
  is wrong in 10 of 200 cases with 50 to 400 lot orders).
- **A paper quote cannot turn a real order away.** A maker-or-cancel order that would have
  crossed our quote is not filled, which is right, but in the recording it still rests in the
  real book, where the venue would have refused it. What its owner and later traders would
  have done instead is unknown. In the synthetic test this is where L3 goes wrong (6 of the
  23 small-ghost cases where the ghost changes a venue decision).
- **A killed fill-or-kill order never fills us.** With our quote added it might have filled.
  None of the 46 fill-or-kill orders in the 6-minute recording was killed, nor any of 98 in a
  reviewer's recordings. The session's refusal counters (`aggressors_refused`,
  `crossings_refused`) are almost all maker-or-cancel refusals, so they do not give the
  number of killed fill-or-kill orders.
- **Order types come from the feed's `order_subtype`.** The meanings of 4, 5 and 6 were read
  from excerpts of Bitstamp's WebSocket page and from the REST page's description of
  maker-or-cancel orders ("In case it would be, the order is cancelled"), and they match
  what every such order did in the recording. Market orders (subtypes 1 and 2, and some of 20
  and 24; 36 in the first 2.1 recorded hours, D-13) are handled by their price and size, not
  their subtype: a sell at 0 with its size, a buy at 999999999.00 with size 0. Any other order of a rare subtype (8, or 20
  and 24 at an ordinary price) is treated as a plain limit order at the price it carries.
- **Exchange-time order needs the print to arrive within 500 ms** of the order messages
  around it. The latest seen in the first 2.1 recorded hours was 168 ms; a later one is fed out of order and counted
  (`reorder.late` in the session output). Inside one timestamp the models see the prints
  first; the venue's own order inside a microsecond is not known.
- **A market buy by value has no known size.** It fills a paper ask only through its prints
  at worse prices, each counted in full. If a paper ask would have absorbed more of its value
  than the real book did at that price, the difference is not modeled.
- **Re-priced orders were never seen.** The feed allows a resting order to change price; in
  a reviewer's recordings none of 244,010 orders did (changes were executions or size
  reductions). The rules for it (it counts as an incoming order at its new price, once per
  timestamp) are tested on synthetic events only. An agent without order information counts
  such an order again if it is re-priced in a later timestamp to another price that still
  reaches the quote: that is what a level feed shows.
- **Latency is assumed**, not measured: 100 ms order entry and cancel, with 10 ms and 500 ms
  sensitivity agents.
- **Hidden or iceberg liquidity**, if Bitstamp has any, is invisible; prints on unseen orders
  and priority violations are counted to bound it.
- **Fees** come from Bitstamp's public schedule as read on 2026-12-24 (0.30% maker at the base
  tier, 0.00% at the top tier); the schedule page itself was read through excerpts and is
  flagged for a direct check.
- **Mid as fair value** for markouts and spread capture.
- **One venue, two pairs, three weeks.** The forward test covers Bitstamp BTC/USD and ETH/USD
  for 21 days; nothing here says how the L3-against-L2 gap behaves on another venue, another
  instrument or another market regime.
- **Forward-test coverage depends on GitHub's scheduler.** Sessions are scheduled every
  6 hours, but GitHub starts them up to 6 hours late and skips some: 10 sessions started in
  the window's first 84 hours, in which 14 slots fell. The frozen prediction
  sets no minimum: the result is scored as it is and reports coverage as session hours over
  the 504-hour window.
