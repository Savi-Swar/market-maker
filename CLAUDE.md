# market-maker

Paper market maker on Bitstamp's public order-level feed: exact queue simulation (L3) beside
L2 approximations, and exact P&L attribution. Paper only: no real orders, ever.

## Commands

- Install: `uv sync --group train` (PyTorch for the sequence model's tests; plain `uv sync` removes it and those tests skip)
- All checks (run before every push; the pre-push hook runs it): `make check`
- Lint / format: `uv run ruff check . && uv run ruff format --check .` (fix: `make fmt`)
- Types: `uv run mypy` · Tests: `uv run pytest` · Frozen predictions: `uv run python scripts/check_frozen.py`
- Mutant sweep (all must be killed; it mutates a copy of HEAD, so commit first): `uv run python -B scripts/mutants.py` (one module while working on it: `... scripts/mutants.py store.py`)
- Hooks: `uv run pre-commit install && uv run pre-commit install --hook-type pre-push`
- Live session: `uv run market-maker live --minutes 30 --out results/local/x.jsonl`
- Local recording (never committed): `--record scratch/raw.jsonl.zst`; replay: `uv run market-maker replay <file> --out <out>`
- Local steps go through `~/Projects/bin/guarded <cmd>` (BENCH-PROTOCOL.md).
- Deploy: none. Sessions run in `.github/workflows/session.yml` (every 6 h, one at a time, 330 min; DECISIONS D-3) and commit aggregate JSON to the `forward-results` branch. Manual run: `gh workflow run session -f minutes=20`.

## Architecture

- `bitstamp.py` wire format -> `events.py` (integer prices/sizes, exchange microtimestamps); `live.py` WebSocket + REST client; `recorder.py` zstd JSONL.
- `stream.py` Sequencer: buffers until a REST snapshot that reaches back to the first buffered event, then replays; drops an event older than its snapshot that arrives after it. `Reorder` (run by the session after the sequencer) holds events `Config.reorder_ms` (500) and releases them by exchange timestamp, prints first inside a timestamp (DECISIONS D-14).
- `book.py` L3 book (FIFO levels, lazy heaps; aggressive orders held aside until their timestamp settles).
- `queue.py` fill models + shared rules; `engine.py` runs many agents (strategy x model x latency) on one book; `ledger.py` exact attribution.
- `score.py` pools session files (ratio of sums, bps of notional, gaps vs L3, session bootstrap CIs); CLI `market-maker score` (scores `live` sessions only unless `--mode replay|any`; rc 2 if no session is selected; a failed band is rc 0 and in the output). The output lists its `inputs` (file, sha256, commit, start), the `selection` arguments and, when graded, the bands file's sha256. `check_bands` refuses a malformed bands file (unknown key or kind, no bound, repeated id); the same file twice counts once; two files for one session, or two sessions in one file, raise. `complete` = final line written and end reason `end`.
- Raw recording for phase 2 (Mac only, AC power only, 15 GB cap, 20 GiB free floor; store is `~/Projects/.mm-data/`, outside git): `scripts/record-supervisor.sh --days 35` (runs it under `GUARDED_SERVER=1 guarded` + `caffeinate -s`: as a live data recorder it is exempt from HARD bench locks since 2026-12-24, BENCH-PROTOCOL.md; stop with `kill -TERM "$(cat ~/Projects/.mm-data/recorder.pid)"`; the running copy lives in the pinned worktree `~/Projects/.mm-recorder`, so branch switches here don't touch it) · coverage: `uv run market-maker coverage`. `compact.py` is the lossless `.mmz` container (write-once files; keys, key order, values and number types kept, whitespace not; a message that does not decode back is stored verbatim); `store.py` holds the guards and `coverage.jsonl` (an `open` line per span start, a `file` line per closed file, a `span` line at a clean end; a span with no `span` line shows in `coverage` as `unterminated`, counted to its last closed file, which is also how a running recorder looks). `replay` and `features` accept a `.mmz` file or a store directory (the root, `raw/` or a day under it): a store read takes only the files with a `file` line, in the order written, so the file a recorder is still writing is left out; any other directory is read whole in name order.
- Phase 2: `features.py` causal rows (200 ms clock, labels from the book at t+h; `rows_from_records` reads a recording through `stream.exchange_order`, the same sequencer + reorder path a session uses, and a test holds the two streams equal), `ml.py` purged split + ridge/logistic; CLI `features` (local .npz, never committed), `baseline`, `fit-linear` (writes model parameters as JSON; no market data). Both refuse `--gap-s` under the longest horizon + longest window of the features file; `fit-linear --until-unix` keeps a row only if `ts + horizon <= cut`. A row whose label comes due with no mid in the book is dropped (`dropped_no_mid`). `fairvalue.py`: `Microprice` and `LinearModel` sources shared per pair, fed by `PairEngine`; `config.make_fair` adds the agents `as:micro/l3`, `as:linear/l3` and `as:seq/l3` (the last two only with a model file for the pair). `seqmodel.py`: conv + GRU over the last 50 samples; `fit-seq` trains with PyTorch (`uv sync --group train`; CI installs it, session runners do not), `SeqSpec.predict` is numpy only; `eval-seq` refuses a model trained past the split; `fit-seq` keeps a row only if its longest label is read by the cut, and both commands refuse a small `--gap-s` like the linear ones.
- `session.py` rounds of aggregate JSON (no prices, ids or levels) + lagged shadow book for REST checks; `config.py` defaults = DECISIONS.md.

## Rules not visible in the code

- **Never commit raw market data or put it in an artifact or public log.** Outputs are aggregates only; a test scans for leaks. Offload logs are public.
- **No accounts, keys or spending.** If an endpoint starts needing auth, stop and tell Control.
- **Strategy choices are Savi's** (DECISIONS.md, marked S): propose, leave the `Savi:` line blank.
- **Predictions in `prereg/` are frozen once pushed**: append a dated addendum, add a manifest line (path, bytes, sha256). No scored run before the prediction is pushed, the verifier has read the scorer, and the pin tag exists.
- Feed facts learned live (2026-12-24): the REST book is ~0.6-1 s old when it arrives (sync waits 3 s); prints usually arrive before the aggressor's `order_created`; an aggressor's `order_changed` shows the execution price, not its limit; IOC remainders come as `order_deleted` with the remaining amount. Each `live_orders` message carries `event_id` and `pre_event_id`; on one channel `pre_event_id` is the previous message's `event_id` (156,121 of 156,121 in the smoke recording), so `ChainCheck` turns a mismatch into a gap + resync.
- Prints and order messages come on two channels and in either order: 23-29% of prints arrive after order messages with a later exchange timestamp (median 8 ms, max 168 ms in the first two recorded hours). Never feed an engine in arrival order: level models then count executions twice.
- Market orders (subtypes 1, 2, some 20 and 24) live inside one microsecond. A sell is created at price 0 with its size; a buy by value at 999999999.00 with amount 0, and its `order_deleted` line carries the average execution price with up to 8 decimals. `parse_ws` rounds and flags a deleted order's price and refuses an off-grid price anywhere else; a refused message resets its pair (session) and triggers a resync (live client) instead of ending the session.
- Order types (`order_subtype`): 0 limit, 4 immediate-or-cancel, 5 maker-or-cancel, 6 fill-or-kill. 99% of resting orders are maker-or-cancel; a refused order and an immediate-or-cancel order that finds nothing both show as created + deleted whole in one microsecond with no print. `queue.may_take` and the engine's `Agent.full` hold the rules (DECISIONS D-13).
- `tests/synth.py` is a price-time exchange in Bitstamp's wire format with those order types; `test_truth.py` compares fill sequences and pins README numbers.
