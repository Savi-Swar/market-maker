# Phase 2, prediction 1: a learned short-horizon fair value, offline

Written 29 December 2026, before any held-out data exists. This file, its bands
(`prereg/phase2-1-bands.json`) and the four model files under `models/phase2/` are frozen by
the tag `phase2-1`. The tag must be pushed before `T` (below); if it is not, this prediction
is void and is frozen again with a later `T`.

The question: on data recorded after the models were fixed, how much of the mid-price move over
1 s, 10 s and 60 s does a ridge on the D-18 features explain, and does the small sequence model
(D-19) explain more than that ridge? The economic test, the model as a quoting strategy's fair
value (D-21), is not part of this file: it runs in a second forward test after forward-1's
window ends, with its own prediction frozen before its tag.

## Data

- **Development data**: the spans of the local store `~/Projects/.mm-data` that started before
  `1798566282339575` µs (29 Dec 2026 17:44:42.339575 UTC), the moment the recorder reopened
  after the last development span. `market-maker snapshot ~/Projects/.mm-data --out D
  --range-us 0 1798566282339575` gives 13 spans; a store read takes the 55 closed files of 12
  of them (the first span, the 2.1-hour smoke recording of 24 December, predates the per-file
  log lines and is not read), and the feature builder at its defaults (200 ms clock, windows
  and horizons 1 s, 10 s, 60 s, depth 5) makes 842,868 BTC/USD rows and 842,869 ETH/USD rows,
  46.8 hours each. Everything in this file was fitted and measured on those rows.
- **Held-out data**: the spans that start at or after `T` = `1798675200000000` µs (31 Dec 2026
  00:00 UTC) and before `E` = `1801180800000000` µs (29 Jan 2027 00:00 UTC), each with every
  file the store's log has as closed when the snapshot below is taken. None of it exists when
  this file is written. The recorder runs on the Mac only on AC power, so the held-out hours are
  not known in advance; they are published with the result.
- **Neither**: anything recorded from the development cut until `T` is not used.

## Models (fixed by the tag)

Trained on every development row with the signed defaults of D-19 (sequence model) and D-21
(the ridge sessions will load), `--until-unix 1798566282.339575`, gap 130 s:

| file | sha256 |
| --- | --- |
| `models/phase2/seq-btcusd.json` | `7e1f9240a53335ac20361ef540ec5dadf26dfb33a07c0c546716e89511e0443a` |
| `models/phase2/seq-ethusd.json` | `9a76958a8f7f103eea6f8f4c3c54e6c6eadb4f258f42fbd48bc5bbed3908862e` |
| `models/phase2/linear-10s-btcusd.json` | `14c4cd65bb9c59983980d8ac9693c58270bfe5e34f0b9d5302eab9cfa49be3cf` |
| `models/phase2/linear-10s-ethusd.json` | `c478b17e55ab9b06cfd2d94f8bc321bd65d014a062a119818a16f70d7a71adcf` |

The sequence models kept their first epoch (validation loss rose after it) and record a
validation skill of 0.018 (BTC/USD) and 0.014 (ETH/USD): the share of a zero forecast's loss on
the last 20% of the development rows that they remove. Both are above 0, so by D-19's rule both
may be given to sessions. The two ridge files are for the forward test, not scored here: the
ridge scored here is the one `eval-seq` fits itself on the rows before the split.

## Scored once

On or after 29 January 2027 03:00 UTC, once the recorder has stopped (its 35 days end on
29 January about 02:14 UTC), at the tagged commit:

1. `sha256sum models/phase2/*.json` equals the table above.
2. `market-maker snapshot ~/Projects/.mm-data --out H --range-us 0 1798566282339575 --range-us
   1798675200000000 1801180800000000`
3. `market-maker coverage --dir H` and `market-maker features H --out-dir F`
4. For each pair `p` in `btcusd`, `ethusd`: `market-maker eval-seq F/p.npz --model
   models/phase2/seq-p.json --split-unix 1798675200 > seq-p.json` (gap, block and bootstrap at
   their defaults). The rows before the split are the development rows, so the ridge it fits
   is fitted on them; the rows after it are the held-out rows.
5. `market-maker grade-offline --bands prereg/phase2-1-bands.json seq-btcusd=seq-btcusd.json
   seq-ethusd=seq-ethusd.json`

The grade, both `eval-seq` outputs and the held-out coverage (hours and spans) are published
together. **No extension, no rerun.** Few held-out hours are scored as they are, with the hours
beside every number; no held-out rows at all grades every claim `no_data`.

## How the bands were set

Three development folds per pair, each split at a UTC midnight: the sequence model trained on
the rows before the split (`fit-seq --until-unix split - 70`, the latest `eval-seq` accepts) and
`eval-seq` scored it and its ridge on every row after it. Out-of-sample R² (test windows):

| pair | split | train rows | test windows | ridge 1 s | seq 1 s | ridge 10 s | seq 10 s | ridge 60 s | seq 60 s | val. skill |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTC/USD | 26 Dec | 429,106 | 412,966 | 0.0393 | 0.0189 | 0.0254 | -0.0207 | -0.0002 | -0.1738 | -0.005 |
| BTC/USD | 27 Dec | 480,431 | 362,339 | 0.0391 | 0.0240 | 0.0240 | -0.0402 | 0.0016 | -0.1912 | -0.097 |
| BTC/USD | 29 Dec | 640,195 | 202,624 | 0.0475 | 0.0341 | 0.0293 | -0.0049 | 0.0002 | -0.0914 | -0.029 |
| ETH/USD | 26 Dec | 429,108 | 412,965 | 0.0235 | 0.0241 | 0.0132 | 0.0031 | 0.0001 | -0.0793 | -0.011 |
| ETH/USD | 27 Dec | 480,433 | 362,338 | 0.0227 | 0.0266 | 0.0126 | 0.0105 | 0.0005 | -0.0365 | 0.014 |
| ETH/USD | 29 Dec | 640,196 | 202,624 | 0.0227 | 0.0295 | 0.0095 | 0.0113 | 0.0000 | -0.0241 | 0.007 |

On development data the ridge explains 2 to 5% of the 1 s move and 1 to 3% of the 10 s move,
and nothing at 60 s; the sequence model is worse than the ridge on BTC/USD at every horizon and
about level with it on ETH/USD at 1 s and 10 s, and it loses at 60 s on both. Each band comes
from the three fold values `v` of one quantity by one of two rules, rounded outward to 0.001:

- **Rule A (one sign).** If all three values are at least 0.005 from zero and share a sign: from
  half the smallest magnitude to twice the largest, with that sign.
- **Rule B (near zero or mixed).** Otherwise: from the smallest value minus 0.02 to the largest
  plus 0.02.

The final models are trained on all 46.8 development hours and scored on data at least 30 hours
after it, so the bands test sign and order of magnitude, not the second digit.

## Claims

Every claim reads the `eval-seq` output of one pair (`horizons/<h>/<key>`). `R` = `ridge_r2`,
`S` = `seq_r2`, `D` = `seq_minus_ridge_r2`. Bounds are inclusive.

| claim | BTC/USD | ETH/USD |
| --- | --- | --- |
| R 1 s | [0.019, 0.096] (A) | [0.011, 0.047] (A) |
| R 10 s (primary) | [0.012, 0.059] (A) | [0.004, 0.027] (A) |
| R 60 s | [-0.021, 0.022] (B) | [-0.020, 0.021] (B) |
| S 1 s | [0.009, 0.069] (A) | [0.012, 0.060] (A) |
| S 10 s | [-0.061, 0.016] (B) | [-0.017, 0.032] (B) |
| S 60 s | [-0.383, -0.045] (A) | [-0.159, -0.012] (A) |
| D 1 s | [-0.041, -0.006] (A) | [-0.020, 0.027] (B) |
| D 10 s (primary) | [-0.129, -0.017] (A) | [-0.031, 0.022] (B) |
| D 60 s | [-0.386, -0.045] (A) | [-0.159, -0.012] (A) |

**Primary (4 claims):** R 10 s and D 10 s for each pair: the ridge's 10 s forecast keeps a
positive R² on new data, and the sequence model does not beat it (BTC/USD: it loses by 0.017
or more; ETH/USD: within 0.03 below to 0.02 above). 10 s is the horizon the fair-value agents
use (D-21). The other 14 are secondary.

**What would miss.** R 10 s misses if the features' 10 s signal fades below half its weakest
development fold or more than doubles. D 10 s on BTC/USD misses if the sequence model comes
within 0.017 of the ridge or beats it, which would mean the final model (trained on all the
development data, with positive validation skill, unlike any BTC/USD fold model) generalizes
better than the folds suggested. S 60 s and D 60 s miss if the final models no longer lose at
60 s by at least 0.045 (BTC/USD) or 0.012 (ETH/USD); the fold models that set those bands had
negative validation skill on BTC/USD, so this is the most likely miss.

**Reading.** The 18 claims share data and models and are strongly correlated (S and D move
together where R is near zero, as at 60 s), so they are read by group (R, S, D) and the four
primary claims carry the result; a count of passes is not a score.

## Addendum (29 December 2026, 18:44 UTC, before the tag)

Written after the verifier's first read, before the tag `phase2-1` and before `T`. No band,
claim, model file or scoring step changes.

1. **What the sequence models were trained on.** "Trained on every development row", "trained
   on all 46.8 development hours" and "trained on all the development data" above are true of
   the two ridge files (842,868 and 842,869 rows) and of the ridge `eval-seq` fits itself, not
   of the sequence models. `fit-seq` holds out the last 20% of the development windows for
   choosing the epoch and for the validation skill: it trained on 639,754 BTC/USD and 639,755
   ETH/USD windows before 28 December 2026 15:43:25.96 UTC (15:43:25.80 for ETH/USD), less a
   purge gap, with a seeded sample of 400,000 of them per epoch (`max_train`), and validated
   on the 202,624 windows after. The fold models that set the bands were trained the same way.
2. **A span open at `T`.** Held-out spans are those that start in `[T, E)`, and the recorder
   starts a span only when it starts or resumes, so the span running at `T` would be left out
   whole, with all its hours after `T`. To start a span at `T`, the recorder is stopped
   (SIGTERM, a clean end of its span) about 30 seconds after `T` and started again at once with
   the same options and the same end (29 January 2027 02:13:38 UTC), under the same guard. The
   held-out data are still exactly the spans that start in `[T, E)`; the result reports the
   restart time, and the minutes recorded between `T` and the restart are lost to both windows.
   If the Mac is on battery at `T`, the recorder is paused and the next span starts after `T`
   anyway. If the restart fails, nothing else changes: the held-out data are whatever spans
   start in `[T, E)`, and the result says so.

## Addendum 2 (29 December 2026, 18:52 UTC, before the tag)

Control's ruling after the verifier's first read: the held-out data are counted by each
event's own time, not by the start of its span, so the result does not depend on a span
starting at `T`; and the prediction freezes a minimum amount of held-out data. This replaces
"Held-out data" under Data, steps 2 to 5 of "Scored once", and the two sentences of the first
addendum's point 2 that begin "The held-out data are still exactly" and "If the restart
fails". Bands, claims and model files do not change.

1. **Held-out data**: every feature row whose sample time is in `[T, E)`, from any span. A span
   that runs across `T` is split at `T`: its rows before `T` are used by neither window (the
   last 10 s of them only fill the sequence model's window for the first test rows; `eval-seq`
   trains on no row less than its 130 s gap before the split), its rows from `T` on are
   held-out. Rows from the development cut to `T - 10 s` are dropped before scoring, so the
   ridge `eval-seq` fits is fitted on development rows only.
2. **The restart** in the first addendum's point 2 stays, as a backup only: it changes which
   span a row belongs to, not which rows are held-out. The result reports when it fired and
   when the recorder started again, from its log (`~/Projects/.mm-forward/restart-at-T.log`).
3. **Minimum (void rule)**: phase 2 is void, with no verdict on any claim, if either pair has
   fewer than 432,000 held-out test windows (24 hours of 200 ms samples), or no `eval-seq`
   output. This is graded mechanically by `prereg/phase2-1-void.json` (claims `V-btcusd`,
   `V-ethusd`, `test_windows` at least 432,000); a fail or `no_data` on either makes the
   result void. A test window is a held-out row with a whole 10 s window and its labels, so
   the recorded hours in `[T, E)` are at least the windows times 0.2 s.
4. **Scored once** (replaces steps 2 to 5; step 1, the model checksums, stays), at the tagged
   commit, on or after 29 January 2027 03:00 UTC once the recorder has stopped:
   1. `market-maker snapshot ~/Projects/.mm-data --out D --range-us 0 1798566282339575` (the
      development spans) and `market-maker snapshot ~/Projects/.mm-data --out H --range-us
      S_T 1801180800000000`, where `S_T` is the `start_us` of the last span that started
      before `T` in the store's coverage log (the span open at `T`, if one was; it started
      at or after the development cut, so `H` holds no development row).
   2. `market-maker coverage --dir D`, `market-maker coverage --dir H`, then for each pair `p`
      in `btcusd`, `ethusd`, one pair at a time: `market-maker features D --out-dir FD --pairs
      p` and `market-maker features H --out-dir FH --pairs p`. If memory needs it, `H` may be
      made as several snapshots by span start, each turned into features and passed to the
      next step in time order: each span is its own segment, so the rows are the same.
   3. `market-maker select-rows G/p.npz FD/p.npz FH/p.npz --keep-us 0 1798566282339575
      --keep-us 1798675190000000 1801180800000000`
   4. `market-maker eval-seq G/p.npz --model models/phase2/seq-p.json --split-unix 1798675200
      > seq-p.json` (gap, block and bootstrap at their defaults).
   5. `market-maker grade-offline --bands prereg/phase2-1-void.json seq-btcusd=seq-btcusd.json
      seq-ethusd=seq-ethusd.json`, then the same with `--bands prereg/phase2-1-bands.json`.
   The two grades, both `eval-seq` outputs, both coverage reports, the held-out hours and the
   restart log are published together.
