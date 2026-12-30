"""The frozen text of ``prereg/phase2-variants.md``, written from the development outputs so that no
number in it is typed by hand.

Usage: ``uv run python scripts/variant_prereg.py`` (prints the text and its addenda). A test
holds the pushed file to this text as its first bytes; a later addendum is a new function here
or is appended to the file by hand, never an edit of what is above it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from market_maker.variants import FAMILY, PAIRS, PRIMARY

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/phase2-variants-pilot"
BANDS = ROOT / "prereg/phase2-variants-bands.json"
WRITTEN = "30 December 2026"
NAME = {"btcusd": "BTC/USD", "ethusd": "ETH/USD"}


def f(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def text() -> str:
    parts = [json.loads((PILOT / f"part-{k}.json").read_text()) for k in range(3)]
    allj: dict[str, Any] = json.loads((PILOT / "all.json").read_text())
    bands = {c["id"]: c for c in json.loads(BANDS.read_text())["claims"]}

    def rule_of(c: dict[str, Any]) -> str:
        rule = str(c["note"]).split("rule ")[1].replace(" (on the logarithm)", "")
        return rule.replace(", widened to the development interval", ", widened")

    def claim_rows(prefix: str, key: str, nd: int) -> str:
        rows = []
        for v in FAMILY:
            for p in PAIRS:
                vals = [q["variants"][v][p][key] for q in parts]
                c = bands.get(f"{prefix}-{v}-{p}")
                whole = allj["variants"][v][p]
                ci = whole["ci95"][key]
                b = "no band" if c is None else f"[{c['lo']:.2f}, {c['hi']:.2f}] ({rule_of(c)})"
                rows.append(
                    f"| `{FAMILY[v]}` | {NAME[p]} | {f(vals[0], nd)} | {f(vals[1], nd)} | {f(vals[2], nd)} | {f(whole[key], nd)} | {f(ci[0], nd)} to {f(ci[1], nd)} | {b} |"
                )
        return "\n".join(rows)

    def base_rows() -> str:
        rows = []
        for d in allj["bases"].values():
            for p in PAIRS:
                m = d[p]
                rows.append(
                    f"| `{m['agent']}` | {NAME[p]} | {m['hours']:.1f} | {m['fills']:.0f} | {f(m['fills_per_hour'], 1)} | {f(m['pnl_prefee_bps'])} | {f(m['spread_bps'])} | {f(m['adverse_60s_bps'])} | {f(m['inventory_bps'])} |"
                )
        return "\n".join(rows)

    def p_rows() -> str:
        rows = []
        for v in FAMILY:
            for p in PAIRS:
                m = allj["variants"][v][p]
                rows.append(
                    f"| `{FAMILY[v]}` | {NAME[p]} | {m['fills']:.0f} | {m['base_fills']:.0f} | {f(m['p'], 4)} | {f(m['p_holm'], 4)} | {'yes' if m['reject'] else 'no'} |"
                )
        return "\n".join(rows)

    part_hours = ", ".join(f"{q['hours']:.1f}" for q in parts)
    part_blocks = ", ".join(str(q["blocks"]) for q in parts)
    commit = allj["inputs"][0]["commit"]
    n_rule_a = sum("rule A" in c["note"] for c in bands.values())
    n_widened = sum("widened" in c["note"] for c in bands.values())
    text = f"""# Phase 2, variants 1: six one-change agents replayed on the held-out recording

Written {WRITTEN}, before any held-out data exists. This file, its bands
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
  started before `1798566282339575` µs). Each of the {allj["sessions"]} spans with closed files was replayed on
  its own at commit `{commit}` of this branch; the replays are in
  `results/phase2-variants-pilot/replay/` (aggregate session files, gzipped: no prices, ids
  or levels).
  Together they are {allj["hours"]:.1f} hours in {allj["blocks"]} blocks. Everything in this file was chosen and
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
{base_rows()}

The same test on the development data, for scale only (these twelve p-values are not results:
the variants' values were chosen on these data):

| agent | pair | fills | base fills | p | Holm-adjusted p | rejected |
| --- | --- | --- | --- | --- | --- | --- |
{p_rows()}

## How the bands were set

The development blocks in time order were cut into three consecutive parts of
{part_blocks} blocks ({part_hours} hours; `score-variants --part K 3`, outputs in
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
than {allj["hours"]:.0f} hours of data can measure.

`scripts/variant_bands.py` writes both JSON files from the three part outputs and the output
for all the blocks, and a test holds the committed files equal to what it writes. A part is
about 15 hours and the held-out window may be many times that, so the bands test sign and
order of magnitude, not the second digit. {n_rule_a} of the {len(bands)} bands are rule A, and {n_widened}
of the {len(bands)} were widened. The statistics are differences and ratios of pooled sums, so a value
on all the blocks need not lie between the three part values.

## Claims

Every claim reads the `score-variants` output (`variants/<variant>/<pair>/<statistic>`).
Bounds are inclusive. "whole" is the statistic on all the development blocks, with its
bootstrap interval.

Primary, `pnl_prefee_bps_delta` (bps):

| agent | pair | part 1 | part 2 | part 3 | whole | 95% interval | band |
| --- | --- | --- | --- | --- | --- | --- | --- |
{claim_rows("P", PRIMARY, 2)}

Secondary, `fill_ratio`:

| agent | pair | part 1 | part 2 | part 3 | whole | 95% interval | band |
| --- | --- | --- | --- | --- | --- | --- | --- |
{claim_rows("F", "fill_ratio", 2)}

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
   'phase2-variants-1^{{commit}}')" --window 1798675200000000 1801180800000000 --out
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
"""
    return text


ADDENDUM_1_WRITTEN = "30 December 2026, 15:11 UTC"


def addendum_1() -> str:
    """Appended after the verifier's design read; numbers from the same development outputs."""
    allj: dict[str, Any] = json.loads((PILOT / "all.json").read_text())
    sens = allj["sensitivity"]

    def yes(x: bool) -> str:
        return "yes" if x else "no"

    def g(x: float | None, nd: int = 2) -> str:
        return f(x, nd).replace("-0.00", "0.00") if x is not None and round(x, nd) == 0 else f(x, nd)

    def dollar_rows() -> str:
        rows = []
        for v in FAMILY:
            for p in PAIRS:
                m = allj["variants"][v][p]
                ci = m["ci95"]["pnl_usd_per_hour_delta"]
                clear = ci[0] > 0 or ci[1] < 0
                rows.append(
                    f"| `{FAMILY[v]}` | {NAME[p]} | {f(m[PRIMARY])} | {f(m['fill_ratio'])} | {f(m['pnl_usd_per_hour_delta'])} | {f(ci[0])} to {f(ci[1])} | {yes(clear)} |"
                )
        return "\n".join(rows)

    def block_rows() -> str:
        rows = []
        for v in FAMILY:
            for p in PAIRS:
                m, s4 = allj["variants"][v][p], sens["variants"][v][p]
                rows.append(
                    f"| `{FAMILY[v]}` | {NAME[p]} | {g(m['block_autocorr_lag1'])} | {f(m['p'], 4)} | {f(m['p_holm'], 4)} | {yes(m['reject'])} | {f(s4['p'], 4)} | {f(s4['p_holm'], 4)} | {yes(s4['reject'])} |"
                )
        return "\n".join(rows)

    acs = [allj["variants"][v][p]["block_autocorr_lag1"] for v in FAMILY for p in PAIRS]
    rej1 = sum(allj["variants"][v][p]["reject"] for v in FAMILY for p in PAIRS)
    rej4 = sum(sens["variants"][v][p]["reject"] for v in FAMILY for p in PAIRS)
    both = sum(
        allj["variants"][v][p]["reject"] and sens["variants"][v][p]["reject"] for v in FAMILY for p in PAIRS
    )
    records = sum(i["records"] for i in allj["inputs"])
    return f"""
## Addendum 1 ({ADDENDUM_1_WRITTEN}): before the tag, before any held-out data

Written after the verifier's read of the design. Nothing above is edited. The bands and the
void file are as above. Where this addendum and the text above differ, the addendum holds.

### 1. What each outcome may be called

The primary statistic is per dollar traded. Four variants trade less than their base by
design (wide, inv2, calm, front) and one trades more (skew). On the development data both
base agents lose money before fees, so an agent that trades less loses fewer dollars and one
that trades more loses more, whatever it does per dollar. The development numbers show both
cases (USD per hour is the variant's pre-fee P&L minus the base's):

| agent | pair | primary (bps) | fill ratio | USD per hour | 95% interval | clear of zero |
| --- | --- | --- | --- | --- | --- | --- |
{dollar_rows()}

So, frozen now:

- A Holm rejection with a positive primary statistic licenses "better per dollar traded than
  its base", and with a negative one "worse per dollar traded". Nothing more.
- "Earns more" or "loses less" in dollars may be said only if the 95% interval of
  `pnl_usd_per_hour_delta` is clear of zero, and only with the fill ratio beside it. That
  interval is reported for all twelve comparisons and is not corrected for the twelve.
- No outcome here is called profitable. The statistic is before fees and is a difference
  from a base that loses money on the development data.

### 2. The scored command, and a graded check of it

Step 3 of "Scored once" is replaced by:

`market-maker score-variants R/*.jsonl --held-out --out variants.json`

`--held-out` takes the commit from the tag `phase2-variants-1` of the checkout and the window
`[T, E)` from the code, and refuses a part, any other number of replicates, seed or block
length, and `--commit` or `--window` given by hand. Its output carries `held_out` 1; any
other run carries 0. Step 4 gains a third grade, `--bands
prereg/phase2-variants-protocol.json` (claims `H-`: `held_out` at least 1, 10,000 replicates,
the seed, 3,600 s blocks, 12 comparisons). An output that fails a protocol claim is not the
scored run and is not published as the result; the frozen command is then run, which changes
no choice.

### 3. When a step refuses on held-out data

Nothing is repaired or re-chosen to get a score.

- **A span that will not replay.** A span whose replay does not exit 0 with a whole session
  file, or whose file the scorer refuses on its own (`score-variants <file> --held-out` exits
  2), is left out. The outcome lists it with the message, and with its records and hours by
  the coverage log. The other spans are scored, and the void rule applies to what is left.
- **Too much left out.** If the spans left out hold more than a quarter of the hours recorded
  in `[T, E)` by the coverage log, all twelve comparisons are void.
- **The set refuses.** If `score-variants --held-out` refuses the remaining files together
  (overlap; different commit, configuration, model files or window; round length), all twelve
  are void.
- **A fix afterwards** to the code or the store, and a score made with it, is post hoc and is
  labelled so, beside the void.
- **A span still open at `E`** (the recorder runs until 02:13:38 UTC on 29 January): its
  replay stops at the first record that arrived at or after `E` and writes a whole session
  file; what it holds before `E` counts like any other span. A span with no end line in the
  coverage log (the recorder was killed) is replayed from its closed files, which is how
  `replay` reads a store.

### 4. Clocks

A round line carries arrival time on the recorder's clock; the gate at `T` compares exchange
time. If the recorder's clock ran behind the exchange's by more than the reorder hold
(500 ms), a fill made just after `T` could sit on a round line stamped before `T`, and the
scorer would refuse that file ("an agent traded before from_us"). No tolerance is added: the
case falls under point 3, and that span is left out and listed. Hours next to `T` are
measured on the recorder's clock and can be off by the clock difference, far below a block.

### 5. Blocks are not independent draws

The bootstrap resamples one-hour blocks as if they were independent. Inventory and
volatility carry across hours; if a comparison's per-block differences are positively
correlated, its p-value is too small. On the development blocks the lag-1 autocorrelation of
the per-block primary difference (consecutive blocks of one span, both agents trading) runs
from {f(min(acs))} to {f(max(acs))}:

| agent | pair | lag-1 autocorrelation | p (1 h) | Holm (1 h) | rejected (1 h) | p (4 h) | Holm (4 h) | rejected (4 h) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
{block_rows()}

- **Sensitivity, reported and never deciding.** The scorer's output has a `sensitivity`
  section: the same bootstrap and Holm adjustment on blocks of four hours (24 rounds), for all
  twelve comparisons. The verdicts above (bands, Holm on one-hour blocks, void) are unchanged
  by it. It is published beside them, with the lag-1 autocorrelation on the held-out blocks,
  and a rejection that does not hold on four-hour blocks is reported as "not robust to the
  block length".
- On the {allj["hours"]:.0f} development hours ({allj["blocks"]} one-hour blocks, {sens["blocks"]} four-hour blocks) the
  rejections are {rej1} of 12 on one-hour blocks, {rej4} of 12 on four-hour blocks and {both} on both: with
  this little data a verdict near the line moves with the block length.
- **Partial blocks.** Block boundaries follow each span's first record, not `T` or the clock
  hour. The last block of every span is partial (shorter, or up to one round longer), and a
  span that crosses `T` starts its first block at `T`.

### 6. How each value was chosen

- **0.7 bps per sqrt second and 150 lots** are development medians of the quantity they
  threshold (the volatility estimate at `as/l3`'s requotes, the size at the touch when
  `naive/l3` joined), not of any P&L. Each rule is therefore active about half the time on
  the development data by construction, and may not be on the held-out data; the fill-ratio
  bands of calm and front lean on that.
- **k = 0.75, three times the skew, 2 lots** are round values (half the base's k, three
  times its skew, under half its cap) set without replaying any alternative.
- Each variant was replayed with exactly one value. No value was changed after its P&L was
  seen. Before the pilot the only replay was a smoke run of one span of about an hour, to
  check that the code ran.
- Two design changes were made on development data before the pilot, neither by P&L: the
  queue filter was moved from `as/l3` to `naive/l3` because the queue at `as/l3`'s price is
  usually empty (D-22), and the calm rule was changed from pulling both sides to pulling one,
  so that it does not hold an inventory with no quote to reduce it.
- The bands were set on the same {allj["hours"]:.0f} hours the pilot ran on, and the "whole" numbers are
  not out of sample. The bands are optimistic to that extent, which is why none is narrower
  than the development interval.

### 7. Tying a replay file to its span

The verifier scores from the replay files and cannot rerun them. Each entry of the scorer's
`inputs` carries the file's `source` (the span's `start_us`, the name of its one-span store),
the `records` the replay read and the file's `sha256`. The outcome lists, for every span, its
records in the coverage log beside the records its replay read: equal for a span read to its
end, fewer for one cut at `E`. On the development data the 12 replays read {records:,} records,
equal span by span to the coverage log. A replay file also holds run times, so two replays of
one span differ in bytes: the `sha256` names the file that was scored, not the span.
"""


ADDENDUM_2_WRITTEN = "30 December 2026, 15:19 UTC"


def addendum_2() -> str:
    """Appended after the verifier's interim read of the first pushed head; words only."""
    return f"""
## Addendum 2 ({ADDENDUM_2_WRITTEN}): before the tag, before any held-out data

Written after the verifier's interim read. It makes five things in addendum 1 exact and adds
no number. Nothing above is edited; where this addendum and the text above differ, this
addendum holds.

1. **The word "helps" is withdrawn.** The Reading paragraph says a variant "helps" if its
   primary statistic is positive and its comparison is rejected. That sentence is replaced
   by: a rejected comparison with a positive primary statistic is reported as "lost less (or
   kept more) per dollar traded than its base", and one with a negative primary statistic as
   "lost more (or kept less) per dollar traded". No wider word is used. The README row of
   every comparison prints the USD-per-hour difference with its 95% interval beside the
   primary statistic, and a claim in dollars needs that interval clear of zero. While a base
   loses money, trading less raises the USD-per-hour difference by itself, and the row says so
   through the fill ratio beside it.
2. **Repeats and code changes.** A span is left out (addendum 1, point 3) only for a reason
   in the data or the store. A replay or a scoring run that was interrupted, or was typed
   otherwise than as frozen, is repeated unchanged at the tagged commit, and every repeat is
   recorded in the outcome with its reason. Any change to the code after the tag makes the
   whole result post hoc: the outcome then says so in its first line, for all twelve
   comparisons.
3. **Block length.** The one-hour verdicts are the verdicts. Every comparison whose
   Holm verdict differs between one-hour and four-hour blocks, in either direction, is marked
   "sensitive to block length" in the outcome and in the README row.
4. **Holm and the void rule.** The Holm adjustment is taken over the p-values of all twelve
   comparisons. Every replay runs every agent on both pairs, so the hours are the same for all
   twelve and the 24-hour claim is all or none: if it fails, all twelve are void and no Holm
   verdict is published. A comparison void by the second claim has no p-value, counts in the
   twelve and is never rejected.
5. **Settings in the published check.** The replicates (10,000), the seed (20261230) and the
   block (six rounds of 600 s, 3,600 s) are read from `variants.json` and graded by
   `prereg/phase2-variants-protocol.json`; they are part of the published check.
"""


ADDENDUM_3_WRITTEN = "30 December 2026, 15:27 UTC"


def addendum_3() -> str:
    """Appended after the verifier's read of addendum 1; words only."""
    return f"""
## Addendum 3 ({ADDENDUM_3_WRITTEN}): before the tag, before any held-out data

Two sentences of addenda 1 and 2 could be read two ways; this fixes the reading. Nothing above
is edited, and no number changes.

1. **A replay stopped from outside is not a refusal.** "Interrupted" (addendum 2, point 2)
   means the replay or the scoring run was ended by something outside it: killed by a person
   or a lock, the machine slept, lost power or restarted, or its disk filled. Such a run is
   run again unchanged at the tagged commit, as often as needed, and each restart is listed in
   the outcome with its reason and time. A span is "left out" (addendum 1, point 3) only when
   its replay, on a machine that stayed up with free disk, stops on its own error or writes a
   file the scorer refuses; that replay is not run again to get a different answer. A replay
   ended from outside three times at the same record count (the operating system killing it
   for memory, say) is treated as stopping on its own error, and its span is left out.
2. **Where the tag goes.** The tag `phase2-variants-1` is pushed before `T` on the commit the
   verifier cleared, or on the merge commit of that head if the two have the same tree. The
   held-out replays are run from a checkout of the tagged commit, so their header commit is
   the one `--held-out` reads from the tag.
"""


if __name__ == "__main__":
    print(text() + addendum_1() + addendum_2() + addendum_3(), end="")
