# Forward test 1: prediction (frozen when pushed)

Written before any scored session exists. Once this file is pushed it is never edited:
corrections go in a dated addendum at the end, and `prereg/frozen-manifest.tsv` pins every
pushed length. The bands the grader reads are in `prereg/forward-1-bands.json`, pinned the
same way; this file says why each band is where it is.

## What is scored

- **Code**: the commit tagged `forward-1`. The tag is pushed after this file and its bands are
  on `main`, and after a verifier has read the scorer (`src/market_maker/score.py`) at that
  commit. The session workflow runs that tag (`CODE_REF`).
- **Sessions**: live sessions (`mode: live`) whose header commit is the tagged commit, that
  started in the window `[S, S + 21 days)`, where `S` is the start time of the first such
  session. Each session is 330 minutes, one every 6 hours (DECISIONS D-3, D-16). Pilot
  sessions at any other commit, manual sessions at other refs, and anything that started
  outside the window are not scored. A session counts only if it started after this file
  was pushed (the push time of the commit that adds it, from GitHub).
- **Excluded by name**: the sessions used to set the bands below are never scored, whatever
  their commit: offload run 51670126748 (pilot 3, code 3a5817c), session run 51693259824
  (pilot 4, code 2efaeb8), and scheduled session run 51734725721 (pilot 5, code e328893,
  run created 25 December 2026 05:49 UTC). They are listed so that a later reader can check
  none of them is among the scored inputs.
- **Scored once**, with `market-maker score <files> --commit <sha> --since-unix S
  --until-unix S+1814400 --bands prereg/forward-1-bands.json`, after the last session in the
  window has ended and been committed to `forward-results`. The output, and the coverage
  (session hours inside the window as a share of the window), are published with the result.
- **No extension, no rerun.** A window with poor coverage is scored as it is and the coverage
  is reported beside every number. If the scheduler or the venue fails for a whole day, that
  day is a gap in the coverage table, not a reason to move the window.

## The question

The project's measured question is how far the usual L2 queue approximations move a passive
market maker's P&L away from what order-level (L3) truth gives, component by component, on
the same live feed at the same time. The two strategies (naive touch-joining and
Avellaneda-Stoikov, DECISIONS D-7 and D-8) are baselines, not strategies expected to make
money: at Bitstamp's base-tier maker fee (30 bps, D-15) every baseline is expected to lose.

## Claims

Every claim bounds one number in the scorer's output, inclusive at both ends. A claim whose
number is missing is graded `no_data`, never a pass. Every number is a ratio of sums pooled
over the scored sessions; each comes with a session bootstrap interval in the output, which is
reported beside it but is not what is graded.

Agents are `strategy/model` with the default order latency (D-11). L2 models: `l2_back`
(join the back of the visible level), `l2_prop` (proportional queue depletion), `touch`
(filled when the price trades at the quote), `through` (filled only when the price trades
through the quote), `pro_rata` (D-14). Pairs: `btcusd`, `ethusd`.

### How the bands were set

Three unscored 5.5-hour pilot sessions set every band in A and B: offload run 51670126748
(pilot 3, started 24 December 2026 21:28 UTC), session run 51693259824 (pilot 4, 25 December
00:27 UTC) and scheduled session run 51734725721 (pilot 5, 25 December 05:57 UTC). Pilots 3
and 4 ran on different runners and overlap by about 2.5 hours. The pilots were scored one at a
time with the scorer at commit 4ff05a3; "pilot range" below is the smallest and largest of
those single-session values over every agent and pair a claim covers. One rule sets each
band, so that no bound was placed by looking at where a value happened to fall:

- **Rule 1 (one sign).** Where every pilot value of a claim has the same sign, the band keeps
  that sign and spans from half the smallest magnitude to twice the largest, rounded outward
  to 0.1. Three sessions in one holiday week say little about the spread between sessions,
  so the band is wide; what it does assert is the sign and the order of magnitude.
- **Rule 2 (inventory).** `inventory_bps` follows the price drift over the window, which has
  no sign the pilots can predict, so its band is the pilot range widened by 1 bps each way,
  rounded outward to 0.1.
- **Rule 3 (fills per hour).** Fill rates follow trading activity, which changes more from
  week to week than the per-notional numbers do, so the factor is 4 instead of 2: a quarter
  of the smallest pilot value to four times the largest, rounded outward to 5 fills per hour.
- **Rule 4 (fees).** The base-tier fee is 30 bps of notional (D-15), so the after-fee band is
  the pre-fee band moved down by exactly 30.
- Rules 2 to 4 replace rule 1 for the numbers they name. The feed bands in C come from
  operating limits, not from the pilots.

All three pilots, and the three pooled, pass every band (101 of 101 each).

### A. L2 approximations against L3 truth (primary)

For each strategy (2), pair (2) and L2 model (5), 20 agents, on `vs_l3`:

- **A1** `fill_ratio` in [1.3, 23.2]: every L2 model fills more notional than L3 truth does
  (pilot range 2.67 to 11.57; rule 1).
- **A2** `adverse_60s_bps_delta` in [+0.2, +4.4]: every L2 model shows at least 0.2 bps less
  loss to 60 s adverse selection, per unit of its own notional, than L3 truth does (pilot
  range +0.43 to +2.19; rule 1).
- **A3** `pnl_prefee_bps_delta` in [+0.4, +4.9]: every L2 model shows at least 0.4 bps better
  pre-fee P&L per unit of notional than L3 truth does (pilot range +0.86 to +2.44; rule 1).

Primary: A2 and A3 for `l2_back` (8 claims), the approximation most backtests use. The other
52 are secondary.

Why: an L2 model fills a resting order whenever the visible queue ahead is used up, while L3
truth shows that most of those fills would have gone to orders that were ahead and stayed, or
arrived only as the price moved away; the fills L3 does give come more often just before the
price moves against the quote. In every pilot, every one of the 20 agents showed a fill ratio
above 2 and positive A2 and A3 deltas.

### B. The baselines' P&L components under L3 truth

For `naive/l3` and `as/l3` on each pair (4 agents):

- **B1** `adverse_60s_bps` in [-6.3, -0.5] (pilot range -3.12 to -1.15), **B1a**
  `adverse_1s_bps` in [-5.7, -0.5] (-2.84 to -1.19) and **B1b** `adverse_10s_bps` in
  [-6.5, -0.6] (-3.21 to -1.21): both baselines lose to adverse selection at every horizon
  (rule 1).
- **B2** `spread_bps` in [-1.2, -0.1] (pilot range -0.57 to -0.33; rule 1): the spread term
  is negative. On a one-tick book the half spread is about 0.05 bps (BTC) to 0.2 bps (ETH),
  and quotes that are stale by the order latency are filled at prices the mid has already
  passed.
- **B3** `inventory_bps` in [-1.6, +1.0] (pilot range -0.57 to -0.02; rule 2).
- **B4** `pnl_prefee_bps` in [-7.1, -0.9]: both lose before fees (pilot range -3.54 to
  -1.81; rule 1).
- **B5** `pnl_net_base_bps` in [-37.1, -30.9]: both lose after base-tier fees (rule 4).
- **B6** `fills_per_hour`: `naive/l3` in [35, 2125] (pilot range 160 to 531), `as/l3` in
  [5, 330] (37 to 81) (rule 3).

### C. Feed and accounting (each pair)

- **C1** `chain_breaks_per_million` in [0, 5]: missed messages on the order channel are rare
  (pilots: 0 in 24.6 million chain-checked messages).
- **C2** `all_levels_match_mean` in [0.95, 1]: the rebuilt book matches the venue's REST book
  at every level in at least 95% of checks (pilots: 126 of 126).
- **C3** `out_of_order_per_million` in [0, 100]: after the 500 ms hold (D-14), events that
  still arrive after a later one are rare (pilots: 0).
- **C4** `parse_errors` in [0, 50] over the window (pilots: 0).
- **C5** identity: for every agent, spread + adverse selection + inventory equals the pre-fee
  P&L exactly, every round (`kind: identity`).

## Reported without a band

- The latency agents (`*/l3@10ms`, `*/l3@500ms`) and the L3 variants that take fills from the
  queue only or from aggressive orders only (`*/l3:queue-only`, `*/l3:aggr-only`), and the
  level-feed variant (`*/l2_back:prints-only`): their gaps to `*/l3`, as sensitivity.
- `as:micro/l3` against `as/l3` (`vs_base`): the microprice as fair value. This is phase 2's
  question and gets its own prediction (DECISIONS D-21); here it is only reported.
- Fees at the top tier (0 bps), markouts per fill in USD, weekly values of A2 and A3.

## What would change the reading

- If A2 or A3 fails low for `l2_back` on either pair, L2 approximations are closer to L3 truth
  than the pilots suggested, and the project's headline is that gap's size, whatever it is.
- If C1 or C2 fails, every other number is reported with that failure beside it: the book the
  agents saw was not the venue's book.
- A pass or a failure of B4 or B5 says nothing about a good strategy: these are baselines.

## Addendum, 25 December 2026 11:41 UTC (before the merge and before the tag)

Written after the verifier's read of this file at commit 3b1ecc9 and before any session at the
tagged commit exists. Nothing above is changed; where this addendum and the text above differ,
this addendum holds.

1. **Start of the window.** A session counts only if it started after the tag `forward-1` was
   pushed (the push time GitHub records for the tag), not merely after this file was pushed,
   and `S` is the start time of the first session at the tagged commit that started after the
   tag was pushed. Reason: the tag goes on the merge commit, which is also `main` until `main`
   moves, so a session started from `main` between the merge and the tag would carry the
   tagged commit in its header without the scorer read and the tag having come first.
2. **Two quoted pilot ranges** were rounded wrongly by 0.01. B1b's pilot range is -3.21 to
   -1.20 (the largest value is -1.205), and B2's is -0.57 to -0.32 (largest -0.3248). The
   bands are unchanged: rule 1 was applied to the unrounded values.
3. **Incomplete sessions.** A session that was killed or cut short (`complete: false` in the
   output) is pooled like a complete one, through its last written round; its hours count in
   the coverage. The scored output lists every input with its `complete` flag and hours.
4. **Also excluded:** dispatch run 51689959000 (20 minutes, code 2efaeb8), a plumbing check
   that its commit already excludes; named here so the list of pre-registration sessions is
   complete.

## Addendum 2, 25 December 2026 11:49 UTC (before the merge and before the tag)

Written after the verifier's read of commit c0419cc. Nothing above is changed.

1. **What the 101 bands test.** They test sign and order of magnitude, not precision: each edge
   is a factor of 2 (fills per hour: 4) beyond the most extreme single pilot value, so the
   pooled pilot values sit about 2 to 5 times inside the nearer edge (inventory, two-sided, has
   about 1 bps of room). And not all 101 are separate tests. The four B5 bands restate the four
   B4 bands: the base-tier fee is exactly 30 bps of notional, so B5 fails exactly when B4 does,
   unless the fee accounting itself is wrong. C5 is an accounting check that holds by
   construction unless the ledger has a bug. That leaves 96 bands on numbers measured from the
   feed, and those are correlated too: the five L2 models in A share each strategy's L3
   reference, and B1, B1a and B1b are one markout at three horizons. A result is read claim
   group by claim group (A1 to C5), with the primary eight first, not as a count of passes.
2. **The grader checks the pin.** From the tagged commit on, `market-maker score --bands`
   refuses to grade unless the bands file's length and sha256 equal its longest line in
   `prereg/frozen-manifest.tsv` (the manifest beside the file) and every line for it hashes
   the file's first <bytes> bytes, so a band edited after this push cannot be graded by the
   scored command, even with a new manifest line added for the edited file.
