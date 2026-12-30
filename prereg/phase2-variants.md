# Phase 2, variants 1: six one-change agents replayed on the held-out recording

Written 30 December 2026, before any held-out data exists. This file, its bands
(`prereg/phase2-variants-bands.json`), its void rule (`prereg/phase2-variants-void.json`), the
scorer and the agents are frozen by the tag `phase2-variants-1`. The tag must be pushed before
`T` = `1798675200000000` µs (31 December 2026 00:00 UTC), when the held-out window of
`prereg/phase2-1.md` opens. A variant that is not in the tagged commit by then is post hoc and
is labelled post hoc wherever it is reported.

`prereg/phase2-1.md` stays the primary result of phase 2: it scores the forecasts. This file
adds a family of six secondary questions, asked of the same held-out recording, so that phase 2
does not rest on one number. **All six are reported on both pairs, whatever they show.** None
is picked afterwards, none is dropped, and the README lists the verdict of each of the twelve
comparisons, the void ones included.

## What is run

Each variant is a paper agent under the exact queue model (L3) at the default latency with one
thing changed from a base agent (DECISIONS D-22; every value is proposed there for Savi to
sign). Base and variant run in the same replay, on the same events.

| variant | agent | base | the one change |
| --- | --- | --- | --- |
| wide | `as:wide/l3` | `as/l3` | k = 0.75 instead of 1.5: the fixed part of the spread is 2.58 bps instead of 1.31 |
| skew | `as:skew/l3` | `as/l3` | three times the inventory skew of the reservation price, same spread |
| inv2 | `as:inv2/l3` | `as/l3` | inventory cap of 2 lots instead of 5 |
| calm | `as:calm/l3` | `as/l3` | while the EWMA volatility is above 0.7 bps per sqrt second, quote only the side that brings the inventory back toward zero (its usual full lot, so a fill can carry the inventory through zero), and neither side when flat |
| linear | `as:linear/l3` | `as/l3` | reservation price centred on the ridge's 10 s forecast (`models/phase2/linear-10s-<pair>.json`, the files `phase2-1` froze) |
| front | `naive:front/l3` | `naive/l3` | join the touch only if at most 150 lots rest at that price when the agent decides; an order already resting is kept |

The two thresholds (0.7 bps per sqrt second, 150 lots) were chosen on development data, as D-22
records. A replay is not a forward test: it runs a recording, after the fact, through the same
sequencer, reorder buffer and engine a live session uses, and it shares every limit of the
paper fills (README, Limits). Forward-1 is not touched: its sessions run the tag `forward-1`,
which has none of these agents, and nothing here reads a forward-1 session. The forward test of
the learned fair value (D-21) is still to come; `as:linear/l3` here is that agent on recorded
data, not that test.

## Data

- **Development data**: the development spans of `prereg/phase2-1.md` (the store's spans that
  started before `1798566282339575` µs). Each of the 12 spans with closed files was replayed on
  its own at commit `5d4120c3b3b88d64e664144e2245f0b42d5449bb` of this branch; the replays are in
  `results/phase2-variants-pilot/replay/` (aggregate session files, gzipped: no prices, ids
  or levels).
  Together they are 47.0 hours in 54 blocks. Everything in this file was chosen and
  measured on them.
- **Held-out data**: every record that arrived in `[T, E)`, `E` = `1801180800000000` µs
  (29 January 2027 00:00 UTC), from any span. A span that is open at `T` is replayed from its
  start, so that the book and the estimators are in step, and no agent places an order before
  `T` (exchange time); a replay stops at the first record that arrived at or after `E`. None
  of it exists when this file is written.
- **Neither**: anything recorded from the development cut until `T`.

## Measure

- **Unit.** A block: six consecutive rounds of a replay (one hour at the 600 s round); the
  final line of a replay closes its last block, so the last block of a span is shorter, or up
  to one round longer. A block's sums are the difference of two cumulative round lines. Blocks,
  not spans, are the unit because the recorder may write one span for the whole window.
- **Primary statistic**, per variant and pair: `pnl_prefee_bps_delta`, the variant's pre-fee
  P&L in bps of its own traded notional minus the base's in bps of its own, pooled over the
  blocks that have both (ratios of sums). Positive: the variant kept more, or lost less, per
  dollar traded.
- **Secondary statistic**: `fill_ratio`, the variant's filled notional over the base's.
- **Also reported, without bands**: the difference of every P&L component (spread, adverse
  selection at 1 s, 10 s and 60 s, inventory) in bps, the P&L gap in bps of the base's
  notional, the pre-fee P&L difference in USD per hour, and each base agent's own numbers.
- **Interval and p-value.** A block bootstrap: 10,000 replicates, each a draw of as many
  blocks as there are, with replacement, seed 20261230; a percentile 95% interval for every
  statistic. The p-value of "the primary statistic is zero" is two-sided: twice the smaller
  share of replicates on one side of zero, with one added to both counts.
- **Family and correction.** The family is the twelve comparisons: six variants on two
  pairs. Holm's step-down adjustment is applied to the twelve p-values at a familywise level
  of 0.05. The family size is twelve whatever happens: a comparison that is void or has no
  p-value still counts and is never rejected. "Rejected" means only that the variant's
  difference from its base is distinguishable from zero on the held-out data, in either
  direction; the sign and the interval say which.

## Development numbers

The base agents on the development data (pre-fee, bps of traded notional):

| agent | pair | hours | fills | fills per hour | P&L | spread | adverse 60 s | inventory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `as/l3` | BTC/USD | 47.0 | 3237 | 68.8 | -2.34 | -0.30 | -1.95 | -0.09 |
| `as/l3` | ETH/USD | 47.0 | 2025 | 43.1 | -3.11 | -0.43 | -2.56 | -0.12 |
| `naive/l3` | BTC/USD | 47.0 | 19063 | 405.4 | -1.77 | -0.36 | -1.30 | -0.11 |
| `naive/l3` | ETH/USD | 47.0 | 10731 | 228.2 | -1.86 | -0.47 | -1.37 | -0.02 |

The same test on the development data, for scale only (these twelve p-values are not results:
the variants' values were chosen on these data):

| agent | pair | fills | base fills | p | Holm-adjusted p | rejected |
| --- | --- | --- | --- | --- | --- | --- |
| `as:wide/l3` | BTC/USD | 1918 | 3237 | 0.1928 | 1.0000 | no |
| `as:wide/l3` | ETH/USD | 1366 | 2025 | 0.1234 | 0.8637 | no |
| `as:skew/l3` | BTC/USD | 4975 | 3237 | 0.0052 | 0.0520 | no |
| `as:skew/l3` | ETH/USD | 3023 | 2025 | 0.0002 | 0.0024 | yes |
| `as:inv2/l3` | BTC/USD | 3018 | 3237 | 0.2338 | 1.0000 | no |
| `as:inv2/l3` | ETH/USD | 1895 | 2025 | 0.9053 | 1.0000 | no |
| `as:calm/l3` | BTC/USD | 2419 | 3237 | 0.0046 | 0.0506 | no |
| `as:calm/l3` | ETH/USD | 1501 | 2025 | 0.0074 | 0.0666 | no |
| `as:linear/l3` | BTC/USD | 2979 | 3237 | 0.0852 | 0.6815 | no |
| `as:linear/l3` | ETH/USD | 1885 | 2025 | 0.5085 | 1.0000 | no |
| `naive:front/l3` | BTC/USD | 11666 | 19063 | 0.4234 | 1.0000 | no |
| `naive:front/l3` | ETH/USD | 4837 | 10731 | 0.3400 | 1.0000 | no |

## How the bands were set

The development blocks in time order were cut into three consecutive parts of
18, 18, 18 blocks (14.6, 15.2, 17.2 hours; `score-variants --part K 3`, outputs in
`results/phase2-variants-pilot/`). Each band comes from one statistic's three part values by
one of two rules, rounded outward to 0.01:

- **Rule A (one sign, one size).** If the three values share a sign and the smallest magnitude
  is at least a quarter of the largest: from half the smallest magnitude to twice the
  largest, with that sign.
- **Rule B (anything else).** From the smallest value minus the range of the three to the
  largest plus that range.

For the fill ratio the two rules run on its logarithm and the bounds are taken back, so
"one sign" means one side of 1, and the range is a factor.

Then one floor: **no band is narrower than the statistic's 95% bootstrap interval on all the
development blocks**. A band that does not contain that interval is widened to contain it
(marked "widened" below). Three parts that happen to agree would otherwise give a band finer
than 47 hours of data can measure.

`scripts/variant_bands.py` writes both JSON files from the three part outputs and the output
for all the blocks, and a test holds the committed files equal to what it writes. A part is
about 15 hours and the held-out window may be many times that, so the bands test sign and
order of magnitude, not the second digit. 13 of the 24 bands are rule A, and 4
of the 24 were widened. The statistics are differences and ratios of pooled sums, so a value
on all the blocks need not lie between the three part values.

## Claims

Every claim reads the `score-variants` output (`variants/<variant>/<pair>/<statistic>`).
Bounds are inclusive. "whole" is the statistic on all the development blocks, with its
bootstrap interval.

Primary, `pnl_prefee_bps_delta` (bps):

| agent | pair | part 1 | part 2 | part 3 | whole | 95% interval | band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `as:wide/l3` | BTC/USD | -0.17 | -0.33 | 0.18 | -0.19 | -0.45 to 0.09 | [-0.85, 0.70] (B) |
| `as:wide/l3` | ETH/USD | -0.17 | -0.21 | -0.14 | -0.27 | -0.56 to 0.07 | [-0.57, 0.08] (A, widened) |
| `as:skew/l3` | BTC/USD | 0.74 | 0.22 | 0.10 | 0.31 | 0.10 to 0.56 | [-0.54, 1.38] (B) |
| `as:skew/l3` | ETH/USD | 0.83 | 0.68 | 0.39 | 0.63 | 0.33 to 1.02 | [0.19, 1.67] (A) |
| `as:inv2/l3` | BTC/USD | 0.53 | 0.10 | -0.09 | 0.14 | -0.08 to 0.42 | [-0.72, 1.15] (B) |
| `as:inv2/l3` | ETH/USD | 0.07 | -0.01 | 0.00 | 0.03 | -0.28 to 0.42 | [-0.29, 0.43] (B, widened) |
| `as:calm/l3` | BTC/USD | 0.70 | 0.15 | -0.01 | 0.31 | 0.08 to 0.58 | [-0.72, 1.41] (B) |
| `as:calm/l3` | ETH/USD | 0.49 | 0.26 | 0.37 | 0.44 | 0.11 to 0.76 | [0.11, 0.99] (A, widened) |
| `as:linear/l3` | BTC/USD | 0.27 | 0.11 | 0.08 | 0.13 | -0.02 to 0.29 | [-0.03, 0.54] (A, widened) |
| `as:linear/l3` | ETH/USD | 0.14 | -0.23 | 0.40 | 0.08 | -0.16 to 0.32 | [-0.86, 1.03] (B) |
| `naive:front/l3` | BTC/USD | -0.19 | 0.02 | 0.04 | -0.06 | -0.23 to 0.08 | [-0.43, 0.28] (B) |
| `naive:front/l3` | ETH/USD | -0.53 | -0.00 | 0.10 | -0.20 | -0.61 to 0.21 | [-1.16, 0.74] (B) |

Secondary, `fill_ratio`:

| agent | pair | part 1 | part 2 | part 3 | whole | 95% interval | band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `as:wide/l3` | BTC/USD | 0.74 | 0.56 | 0.55 | 0.61 | 0.55 to 0.69 | [0.30, 0.86] (A) |
| `as:wide/l3` | ETH/USD | 0.76 | 0.70 | 0.54 | 0.66 | 0.58 to 0.75 | [0.29, 0.88] (A) |
| `as:skew/l3` | BTC/USD | 1.60 | 1.25 | 1.40 | 1.42 | 1.26 to 1.58 | [1.11, 2.58] (A) |
| `as:skew/l3` | ETH/USD | 1.41 | 1.58 | 1.50 | 1.49 | 1.34 to 1.66 | [1.18, 2.50] (A) |
| `as:inv2/l3` | BTC/USD | 1.00 | 0.85 | 0.92 | 0.92 | 0.85 to 0.99 | [0.71, 1.19] (B) |
| `as:inv2/l3` | ETH/USD | 0.91 | 0.93 | 0.94 | 0.93 | 0.90 to 0.96 | [0.83, 0.98] (A) |
| `as:calm/l3` | BTC/USD | 0.63 | 0.69 | 0.87 | 0.74 | 0.64 to 0.84 | [0.39, 0.94] (A) |
| `as:calm/l3` | ETH/USD | 0.62 | 0.80 | 0.83 | 0.75 | 0.66 to 0.83 | [0.38, 0.91] (A) |
| `as:linear/l3` | BTC/USD | 0.97 | 0.88 | 0.94 | 0.93 | 0.87 to 0.99 | [0.78, 1.08] (B) |
| `as:linear/l3` | ETH/USD | 0.96 | 1.01 | 0.87 | 0.94 | 0.89 to 1.01 | [0.75, 1.17] (B) |
| `naive:front/l3` | BTC/USD | 0.62 | 0.62 | 0.61 | 0.62 | 0.60 to 0.64 | [0.36, 0.79] (A) |
| `naive:front/l3` | ETH/USD | 0.43 | 0.51 | 0.41 | 0.45 | 0.41 to 0.48 | [0.17, 0.72] (A) |

**Reading.** Each of the twelve comparisons gets two verdicts, and both are published for all
twelve. The band verdict (pass, fail or no data) says whether the development difference kept
its sign and size on new data. The Holm verdict (rejected or not) says whether the held-out
difference is distinguishable from zero after correcting for the twelve. A rule B band that
spans zero passes on "no clear difference", which is what the development data showed for it;
that is a pass of the prediction, not a finding that the variant helps. A variant "helps" only
if its primary statistic is positive and its comparison is rejected. The twelve comparisons
share data and base agents and are not independent; Holm's adjustment does not need them to be.

## Void rule

A comparison is void, with no band verdict and no Holm verdict (it still counts in the
twelve), if either of two things holds:

- the held-out blocks that have the variant and its base add up to fewer than 24 hours
  (claims `V-<variant>-<pair>`: `variants/<variant>/<pair>/hours` at least 24);
- it has no p-value, which happens only when the variant or its base did not trade in at
  least half the bootstrap replicates (claims `D-<variant>-<pair>`:
  `variants/<variant>/<pair>/p` exists).

Both are graded mechanically by `prereg/phase2-variants-void.json`: a fail or `no_data` on
either claim makes that comparison void. The hours are replayed hours of the blocks. They
include any time in which a pair had no book (after a feed gap, until the next snapshot), so
24 hours here can be somewhat less than 24 hours of quoting; the second claim is what stops a
comparison with no trading at all from counting. The rule does not depend on phase2-1's void
rule, and phase2-1 does not depend on it. A void comparison is listed as void, not left out.

## Scored once

On or after 29 January 2027 03:00 UTC, once the recorder has stopped, at the tagged commit:

1. `sha256sum models/phase2/linear-10s-*.json` equals the table in `prereg/phase2-1.md`.
2. For every span in the coverage log of `~/Projects/.mm-data` that has a closed file and
   whose records can fall in `[T, E)` (it started before `E`, and it ended at or after `T` or
   has no end line), with `S` its `start_us`:
   `market-maker snapshot ~/Projects/.mm-data --out HS/S --range-us S S+1`, then
   `market-maker replay HS/S --variants --linear-model
   btcusd=models/phase2/linear-10s-btcusd.json --linear-model
   ethusd=models/phase2/linear-10s-ethusd.json --from-us 1798675200000000 --until-us
   1801180800000000 --out R/S.jsonl`.
3. `market-maker score-variants R/*.jsonl --commit "$(git rev-parse
   'phase2-variants-1^{commit}')" --window 1798675200000000 1801180800000000 --out
   variants.json` (blocks, replicates and seed at their defaults). The scorer refuses a
   replay that was not run at the tagged commit, does not carry exactly that window, was run
   with other model files or another configuration than the rest, is not a whole session,
   overlaps another, or whose six rounds are not one hour.
4. `market-maker grade-offline --bands prereg/phase2-variants-void.json
   variants=variants.json`, then the same with `--bands prereg/phase2-variants-bands.json`.

`variants.json`, both grades and the list of replayed spans with their hours are published
together, and the README gets one table with all twelve comparisons: the primary statistic
with its interval, the fill ratio, the band verdicts, the Holm-adjusted p-value and verdict,
or "void". **No extension, no rerun, no thirteenth comparison.** Anything else looked at on
the held-out recording afterwards is exploratory and is labelled post hoc.
