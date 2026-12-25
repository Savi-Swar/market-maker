"""Hand-mutant sweep over the fill rules: break each rule in a scratch copy of HEAD and check
that the test suite fails. Usage: ``uv run python -B scripts/mutants.py [--keep]``.

Each mutant replaces one exact snippet (it must occur once). The copy is made with
``git archive HEAD``, so uncommitted changes are not mutated. Prints one line per mutant and
exits 1 if any mutant survives.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CL = "src/market_maker/__init__.py"
SQR = "src/market_maker/stream.py"
EV = "src/market_maker/events.py"
BK = "src/market_maker/book.py"
LV = "src/market_maker/live.py"
SR = "src/market_maker/store.py"
Q = "src/market_maker/queue.py"
E = "src/market_maker/engine.py"
SE = "src/market_maker/session.py"
C = "src/market_maker/config.py"
W = "src/market_maker/bitstamp.py"
FV = "src/market_maker/fairvalue.py"
FE = "src/market_maker/features.py"
ST = "src/market_maker/strategy.py"
ML = "src/market_maker/ml.py"
SC = "src/market_maker/score.py"
SQ = "src/market_maker/seqmodel.py"
CP = "src/market_maker/compact.py"
RC = "src/market_maker/recorder.py"
MUTANTS: list[tuple[str, str, str, str]] = [
    ("post-only reject", Q, "if would_cross(order, book.best(order.side.other)):", "if False:"),
    (
        "per-aggressor credit cap",
        Q,
        "room = qty if cap is None else min(qty, cap - order.credit.get(aggr, 0))",
        "room = qty",
    ),
    ("touch fills all", Q, "if self.fills_all:", "if False:"),
    (
        "remainder needs empty queue",
        Q,
        'if self.ahead_qty(order) > 0:\n            self.stats["remainder_with_ahead"]',
        'if False:\n            self.stats["remainder_with_ahead"]',
    ),
    ("was_ahead set (delete before print)", Q, "if oid in st.was_ahead:", "if oid in st.ahead:"),
    (
        "amend-up loses priority",
        Q,
        "or ev.side is not order.side or ev.qty > a.book:",
        "or ev.side is not order.side:",
    ),
    ("requeued leaves was_ahead", Q, "st.was_ahead.discard(ev.oid)", "pass"),
    (
        "priority violation blocks fill",
        Q,
        'if st.ahead_qty > 0:\n            self.stats["priority_violations"]',
        'if False:\n            self.stats["priority_violations"]',
    ),
    (
        "behind prints deferred to ts end",
        Q,
        "st.behind_printed += tr.qty\n        return 0",
        "return min(order.rem, tr.qty) if st.ahead_qty == 0 else 0",
    ),
    (
        "change/print dedup",
        Q,
        "return max(0, min(self.book, self.start - self.traded))",
        "return max(0, self.book - self.traded)",
    ),
    ("l2_back ahead capped to level", Q, "st.ahead = min(st.ahead, float(level_now))", "pass"),
    ("l2_prop proportional cancels", Q, "st.ahead -= st.ahead * min(1.0, cancels / st.level_start)", "pass"),
    ("pro-rata share", Q, "tr.qty * order.rem // (level + order.rem)", "tr.qty"),
    (
        "l2_back excess-only fill",
        Q,
        "return min(order.rem, int(tr.qty - take))",
        "return min(order.rem, tr.qty)",
    ),
    (
        "trade-through rule",
        E,
        "if is_through(o, ev.px):\n                        q = m.shared_through(o, ev, size)",
        "if False:\n                        q = 0",
    ),
    (
        "crossing strictly better",
        E,
        "elif (aggressive or a.cross_passive) and strictly_better(o, self.book.best(o.side)):",
        "elif aggressive or a.cross_passive:",
    ),
    (
        "crossing at the create needs order information",
        E,
        "if not a.full:\n                            if a.cross_passive:",
        "if False:\n                            if a.cross_passive:",
    ),
    (
        "cross_passive switch (order information)",
        E,
        "elif (aggressive or a.cross_passive) and strictly_better(o, self.book.best(o.side)):",
        "elif strictly_better(o, self.book.best(o.side)):",
    ),
    (
        "cross_passive switch (level feed)",
        E,
        "if a.cross_passive:\n                                # decided",
        "if True:\n                                # decided",
    ),
    ("maker-or-cancel never takes", Q, "return sub not in (SUB_MOC, SUB_FOK)", "return sub != SUB_FOK"),
    ("fill-or-kill only through prints", Q, "return sub not in (SUB_MOC, SUB_FOK)", "return sub != SUB_MOC"),
    ("refused order type is not filled", E, "if taker:\n", "if True:\n"),
    (
        "remainder needs an execution",
        E,
        "if not (ag.rem < ag.size or oid in self._printed):",
        "if False:",
    ),
    (
        "a print is evidence of execution",
        E,
        "if not (ag.rem < ag.size or oid in self._printed):",
        "if not (ag.rem < ag.size):",
    ),
    (
        "a smaller size is evidence of execution",
        E,
        "if not (ag.rem < ag.size or oid in self._printed):",
        "if not (oid in self._printed):",
    ),
    (
        "a level feed shows only orders that rest",
        E,
        "self._pending[(id(a), id(o), ev.oid)] = (a, o, ev.oid)",
        "self._record(a, o, m.shared_rest(o, ev.qty), ts)",
    ),
    (
        "queue-only has no order information",
        E,
        "return self.model.uses_ids and self.order_info",
        "return self.model.uses_ids",
    ),
    (
        "order information is L3 only",
        E,
        "return self.model.uses_ids and self.order_info",
        "return self.order_info",
    ),
    ("gap withdraws paper orders", E, "                a.drop_all()\n", "                pass\n"),
    (
        "book check waits for the stream",
        SE,
        "self._run_checks(p, now - lag.lag_us)",
        "self._run_checks(p, None)",
    ),
    (
        "latency on submit",
        E,
        "PaperOrder(self._lid, side, q.px, q.qty, ts, ts + self.latency_us)",
        "PaperOrder(self._lid, side, q.px, q.qty, ts, ts)",
    ),
    ("latency on cancel", E, "o.cancel_ts = ts + self.latency_us", "o.cancel_ts = ts"),
    (
        "aggressor remainder rule",
        E,
        "self._record(a, o, a.model.shared_remainder(o, oid, ag.rem, ag.size), self.ts)",
        "pass",
    ),
    (
        "fill priced at ts-start mid",
        E,
        "a.ledger.fill(Fill(ts, o.side, o.px, qty, self.mid2_ts, a.model.name))",
        "a.ledger.fill(Fill(ts, o.side, o.px, qty, self._mid2(), a.model.name))",
    ),
    # ---- second review (2026-12-24): agent flags, check counts, re-priced orders ----
    ("queue-only agent reads order types", C, "order_info=False,", "order_info=True,"),
    (
        "prints-only agent fills on crossings",
        C,
        'MODELS["l2_back"](),\n                    ledger(),\n                    latency_us=int(cfg.latency_ms * 1000),\n                    cross_passive=False,',
        'MODELS["l2_back"](),\n                    ledger(),\n                    latency_us=int(cfg.latency_ms * 1000),\n                    cross_passive=True,',
    ),
    (
        "aggr-only agent fills on passive crossings",
        C,
        'f"{s}/l3:aggr-only",\n                    make_strategy(cfg, s, pair),\n                    MODELS["l3"](),\n                    ledger(),\n                    latency_us=int(cfg.latency_ms * 1000),\n                    cross_passive=False,',
        'f"{s}/l3:aggr-only",\n                    make_strategy(cfg, s, pair),\n                    MODELS["l3"](),\n                    ledger(),\n                    latency_us=int(cfg.latency_ms * 1000),\n                    cross_passive=True,',
    ),
    ("an exact check matches on every measure", SE, "sum(all(v == 1.0", "sum(any(v == 1.0"),
    ("skipped checks are counted", SE, "self.checks_skipped[pair] += 1", "pass"),
    (
        "re-priced order is one crossing",
        E,
        "self._pending[(id(a), id(o), ev.oid)] = (a, o, ev.oid)",
        "self._pending[(id(a), id(o), len(self._pending))] = (a, o, ev.oid)",
    ),
    (
        "resting order must still reach us",
        E,
        "if r is not None and o.state is OrderState.ACTIVE and reaches(o, r.side, r.px):",
        "if r is not None and o.state is OrderState.ACTIVE:",
    ),
    (
        "change message carries the order type",
        W,
        '_qty(data),\n            int(data.get("order_subtype", 0)),\n        )\n    if ev == "order_deleted":',
        '_qty(data),\n            0,\n        )\n    if ev == "order_deleted":',
    ),
    (
        "re-priced resting order is incoming",
        E,
        "incoming = isinstance(ev, Add) or (\n                isinstance(ev, Change) and old is not None and (old.px != ev.px or old.side != ev.side)\n            )",
        "incoming = isinstance(ev, Add)",
    ),
    # ---- phase 2: fair value and its scorer comparison ----
    (
        "microprice leans the wrong way",
        FV,
        "micro = (b * qa + a * qb) / (qa + qb)",
        "micro = (b * qb + a * qa) / (qa + qb)",
    ),
    ("strategy ignores the fair value", ST, "r_off += self.fair.offset_bps(ts, book)", "pass"),
    ("stale forecast still used", FV, "if lat is None or ts - lat[0] > self.max_age_us:", "if lat is None:"),
    (
        "forecast not clipped",
        FV,
        "raw = self.spec.predict(lat[1])\n            self._pred = max(-self.clip_bps, min(self.clip_bps, raw))",
        "raw = self.spec.predict(lat[1])\n            self._pred = raw",
    ),
    (
        "sequence forecast not clipped",
        FV,
        "[0, self.col])\n            self._pred = max(-self.clip_bps, min(self.clip_bps, raw))",
        "[0, self.col])\n            self._pred = raw",
    ),
    ("forecast skips standardizing", FV, "w * (v - m) / s for w, v, m, s", "w * v for w, v, m, s"),
    (
        "gap keeps the last feature sample",
        FE,
        "        self._live = False\n        self.latest = None",
        "        self._live = False",
    ),
    (
        "feature name check dropped",
        FV,
        "cfg = spec.feature_config()\n        if tuple(feature_names(cfg)) != spec.names:",
        "cfg = spec.feature_config()\n        if False:",
    ),
    (
        "sequence feature name check dropped",
        FV,
        "cfg = feature_config(spec.features)\n        if tuple(feature_names(cfg)) != spec.names:",
        "cfg = feature_config(spec.features)\n        if False:",
    ),
    ("fit reads rows after the cut", ML, "tr = ts + horizon_us <= until_ts", "tr = ts < until_ts + 10**18"),
    ("fit trains on labels read after the cut", ML, "tr = ts + horizon_us <= until_ts", "tr = ts < until_ts"),
    (
        "a label read at the cut is left out",
        ML,
        "tr = ts + horizon_us <= until_ts",
        "tr = ts + horizon_us < until_ts",
    ),
    (
        "split shares a row when the gap is 0",
        ML,
        "return (ts + gap_us <= split_ts) & (ts < split_ts), (ts >= split_ts)",
        "return (ts + gap_us <= split_ts), (ts >= split_ts)",
    ),
    ("negative gap accepted", ML, "if gap_us < 0:", "if False:"),
    ("gap under the horizon plus window accepted", ML, "if gap_us < need:", "if False:"),
    ("gap equal to the horizon plus window refused", ML, "if gap_us < need:", "if gap_us <= need:"),
    (
        "gap check forgets the feature window",
        ML,
        'return max(int(h) for h in cfg["horizons_us"]) + max(windows)',
        'return max(int(h) for h in cfg["horizons_us"])',
    ),
    (
        "gap check forgets the volatility window",
        ML,
        'windows = [int(w) for w in cfg["windows_us"]] + [int(cfg["vol_window_us"])]',
        'windows = [int(w) for w in cfg["windows_us"]]',
    ),
    ("baseline does not check the gap", CL, '    require_gap(gap, json.loads(str(d["cfg"])))\n', ""),
    ("fit-linear does not check the gap", CL, "    require_gap(gap, cfg)\n", ""),
    ("penalty chosen on no fold looks chosen", ML, "return best, len(splits)", "return best, folds"),
    (
        "label waits for a later mid",
        FE,
        "            while q and q[0].due[i] <= new_ts:",
        "            while mid2 is not None and q and q[0].due[i] <= new_ts:",
    ),
    (
        "row dropped for a missing mid is not counted",
        FE,
        '                    self.stats["dropped_no_mid"] += 1\n',
        "",
    ),
    (
        "dropped row comes back with its later labels",
        FE,
        "                if p.dead:\n                    continue\n",
        "",
    ),
    (
        "dropped row counted again at a gap",
        FE,
        "sum(1 for p in self._queues[-1] if not p.dead)",
        "len(self._queues[-1])",
    ),
    (
        "comparison counts sessions that traded, not sessions that ran both",
        SC,
        'out: dict[str, Any] = {"sessions": both}',
        'out: dict[str, Any] = {"sessions": sum(1 for r in rows if r[0] > 0 or r[_TWIN_SUMS] > 0)}',
    ),
    (
        "engine does not feed the sources",
        E,
        "for f in self.fair:\n            f.on_event(ev)",
        "for f in ():\n            f.on_event(ev)",
    ),
    ("linear agent without a model", C, "if pair in cfg.linear_models:", "if cfg.linear_models:"),
    (
        "twin comparison pools unpaired sessions",
        SC,
        "if a is None or b is None:\n            rows.append((0.0,) * (2 * _TWIN_SUMS))",
        "if a is None and b is None:\n            rows.append((0.0,) * (2 * _TWIN_SUMS))",
    ),
    (
        "per-fill delta divides by notional",
        SC,
        '"adverse_60s_usd_per_fill_delta": a60 / f - ba60 / bf if f > 0 and bf > 0 else None',
        '"adverse_60s_usd_per_fill_delta": a60 / n - ba60 / bn if f > 0 and bf > 0 else None',
    ),
    (
        "twin is the agent itself",
        SC,
        'return f"{strat.split(\':\', 1)[0]}/{model}" if ":" in strat else None',
        'return name if ":" in strat else None',
    ),
    # ---- phase 2: sequence model ----
    (
        "window crosses a segment change",
        SQ,
        "step_ok = (np.diff(ts) == sample_us) & (np.diff(seg) == 0)",
        "step_ok = np.diff(ts) == sample_us",
    ),
    (
        "window crosses a missing sample",
        SQ,
        "step_ok = (np.diff(ts) == sample_us) & (np.diff(seg) == 0)",
        "step_ok = np.diff(seg) == 0",
    ),
    (
        "window one sample short",
        SQ,
        "return np.flatnonzero(run >= window - 1)",
        "return np.flatnonzero(run >= window - 2)",
    ),
    (
        "window gathered newest first",
        SQ,
        "np.arange(-window + 1, 1)[None, :]",
        "np.arange(0, -window, -1)[None, :]",
    ),
    ("GRU update gate swapped", SQ, "h = (1.0 - u) * n + u * h", "h = u * n + (1.0 - u) * h"),
    (
        "GRU reset gate dropped",
        SQ,
        "n = np.tanh(gi[:, 2 * hid :] + r * gh[:, 2 * hid :])",
        "n = np.tanh(gi[:, 2 * hid :] + gh[:, 2 * hid :])",
    ),
    ("output not rescaled to bps", SQ, '* a["y_scale"], dtype=np.float64)', ", dtype=np.float64)"),
    ("training windows past the cut", SQ, "    ends = ends[dev[ends]]\n", ""),
    (
        "sequence model trains on labels read after the cut",
        SQ,
        "    dev = ts + horizon <= until_ts\n",
        "    dev = ts < until_ts\n",
    ),
    (
        "sequence model leaves out a label read at the cut",
        SQ,
        "    dev = ts + horizon <= until_ts\n",
        "    dev = ts + horizon < until_ts\n",
    ),
    (
        "fit-seq reads --until-unix in ms",
        CL,
        "        int(args.until_unix * 1e6),\n        int(args.gap_s * 1e6),\n        tuple(",
        "        int(args.until_unix * 1e3),\n        int(args.gap_s * 1e6),\n        tuple(",
    ),
    (
        "fit-seq ignores --gap-s",
        CL,
        "        int(args.until_unix * 1e6),\n        int(args.gap_s * 1e6),\n        tuple(",
        "        int(args.until_unix * 1e6),\n        int(120 * 1e6),\n        tuple(",
    ),
    (
        "fit-seq ignores --window",
        CL,
        "SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train, threads=args.threads)",
        "SeqConfig(epochs=args.epochs, max_train=args.max_train, threads=args.threads)",
    ),
    (
        "fit-seq ignores --epochs",
        CL,
        "SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train, threads=args.threads)",
        "SeqConfig(window=args.window, max_train=args.max_train, threads=args.threads)",
    ),
    (
        "fit-seq ignores --max-train",
        CL,
        "SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train, threads=args.threads)",
        "SeqConfig(window=args.window, epochs=args.epochs, threads=args.threads)",
    ),
    (
        "fit-seq ignores --threads",
        CL,
        "SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train, threads=args.threads)",
        "SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train)",
    ),
    (
        "eval-seq ignores --block-s",
        CL,
        "        int(args.block_s * 1e6),\n        args.reps,\n    )\n    print(json.dumps(out, indent=1))\n    return 0\n\n\ndef cmd_record",
        "        3_600_000_000,\n        args.reps,\n    )\n    print(json.dumps(out, indent=1))\n    return 0\n\n\ndef cmd_record",
    ),
    (
        "eval-seq ignores --reps",
        CL,
        "        int(args.block_s * 1e6),\n        args.reps,\n    )\n    print(json.dumps(out, indent=1))\n    return 0\n\n\ndef cmd_record",
        "        int(args.block_s * 1e6),\n        1000,\n    )\n    print(json.dumps(out, indent=1))\n    return 0\n\n\ndef cmd_record",
    ),
    (
        "scaler fitted on rows past the cut",
        SQ,
        "    dev = ts + horizon <= until_ts\n",
        "    dev = ts < until_ts + 10**18\n",
    ),
    (
        "validation window not purged",
        SQ,
        "fit_ends = ends[ts[ends] < val_start - gap_us]",
        "fit_ends = ends[ts[ends] < until_ts]",
    ),
    ("evaluation accepts a model trained past the split", SQ, "    if until > split_ts:", "    if False:"),
    (
        "online window stitches over a hole",
        FV,
        "if last - first != (self.spec.window - 1) * self.sample_us:",
        "if False:",
    ),
    (
        "online window not cleared on a gap",
        FE,
        "        if self.history is not None:\n            self.history.clear()",
        "        if self.history is not None:\n            pass",
    ),
    ("sequence model without a model file", C, "if pair in cfg.seq_models:", "if cfg.seq_models:"),
    (
        "sequence model reads the wrong output",
        FV,
        "self.col = spec.horizons_us.index(horizon_us)",
        "self.col = 0 * spec.horizons_us.index(horizon_us)",
    ),
    # ---- third review (2026-12-24): two orders in one timestamp, the book check's measures ----
    (
        "two incoming orders are two crossings",
        E,
        "self._pending[(id(a), id(o), ev.oid)] = (a, o, ev.oid)",
        "self._pending.setdefault((id(a), id(o), 0), (a, o, ev.oid))",
    ),
    (
        "book check: top-10 sizes",
        SE,
        'out[f"top{top}_{name}_qty_match"] = same / max(1, len(theirs))',
        'out[f"top{top}_{name}_qty_match"] = 1.0',
    ),
    (
        "book check: order ids",
        SE,
        'out["order_id_jaccard"] = len(ids_mine & ids_ref) / max(1, len(union))',
        'out["order_id_jaccard"] = 1.0',
    ),
    (
        "book check: best ask",
        SE,
        'out["best_match"] = float(book.best_bid() == ref.best_bid() and book.best_ask() == ref.best_ask())',
        'out["best_match"] = float(book.best_bid() == ref.best_bid())',
    ),
    (
        "book check: best bid",
        SE,
        'out["best_match"] = float(book.best_bid() == ref.best_bid() and book.best_ask() == ref.best_ask())',
        'out["best_match"] = float(book.best_ask() == ref.best_ask())',
    ),
    (
        "book check: every level on both sides",
        SE,
        "for side in (Side.BID, Side.ASK):\n        for px, lvl in ref.levels[side].items():",
        "for side in (Side.BID,):\n        for px, lvl in ref.levels[side].items():",
    ),
    (
        "validation skill is the loss ratio",
        SQ,
        '"val_skill": 1.0 - best / zero if zero > 0 else 0.0,',
        '"val_skill": best / zero if zero > 0 else 0.0,',
    ),
    # ---- forward test: live client, missed-message chain, scorer, grader ----
    (
        "missed message writes a gap line",
        LV,
        'why = "chain_break" if chain.broke(msg) else None',
        "why = None if chain.broke(msg) else None",
    ),
    (
        "missed message fetches a new snapshot",
        LV,
        "if cp is not None and cp in confirmed:\n                                request_sync(cp)\n                        on_record(",
        "if False:\n                                request_sync(cp)\n                        on_record(",
    ),
    ("a new connection starts a new chain", LV, "                chain.reset()\n", ""),
    (
        "stop hook is polled",
        LV,
        "return now_us() >= stop_at_us or (stop is not None and stop())",
        "return now_us() >= stop_at_us",
    ),
    (
        "reconnect writes a gap for every pair",
        LV,
        'on_record({"r": now_us(), "c": "gap", "pair": None, "m": "reconnect"})',
        "pass",
    ),
    ("sync snapshot after both subscriptions", LV, "if confirmed[cp] == 2:", "if confirmed[cp] == 3:"),
    ("chain: a mismatch is a break", W, "if pre != last:", "if False:"),
    ("chain: channels chain separately", W, 'ch = str(msg.get("channel", ""))', 'ch = ""'),
    (
        "chain: a null predecessor is a break",
        W,
        "if not isinstance(eid, str):\n            # if the venue",
        "if not isinstance(eid, str) or not isinstance(pre, str):\n            # if the venue",
    ),
    (
        "chain: goes on from the message received",
        W,
        "self._last[ch] = eid",
        "self._last[ch] = pre if isinstance(pre, str) else eid",
    ),
    (
        "session starts a new chain on reconnect",
        SE,
        "self.chain.reset()  # reconnect: every channel starts a new chain",
        "pass",
    ),
    ("session counts gap reasons", SE, "self.gap_reasons[p][ev.reason] += 1", "pass"),
    (
        "scorer: bps of notional",
        SC,
        "return None if den <= 0 else 1e4 * num / den",
        "return None if den <= 0 else num / den",
    ),
    ("scorer: net P&L subtracts fees", SC, "_bps(pre - fee, notional)", "_bps(pre + fee, notional)"),
    (
        "scorer: fill ratio is model over L3",
        SC,
        '"fill_ratio": n / bn if bn > 0 else None,',
        '"fill_ratio": bn / n if n > 0 else None,',
    ),
    (
        "scorer: P&L gap sign",
        SC,
        '"pnl_gap_bps": _bps(pnl - bpnl, bn),',
        '"pnl_gap_bps": _bps(bpnl - pnl, bn),',
    ),
    (
        "scorer: each markout horizon reads its own sum",
        SC,
        '_bps(_sum(sessions, pair, name, "adverse_usd", h), notional)',
        '_bps(_sum(sessions, pair, name, "adverse_usd", "60"), notional)',
    ),
    ("scorer: select by commit", SC, "if commit is not None and s.commit != commit:", "if False:"),
    (
        "scorer: select by start time",
        SC,
        "if since_unix is not None and s.started_unix < since_unix:",
        "if False:",
    ),
    (
        "scorer: select by end time",
        SC,
        "if until_unix is not None and s.started_unix >= until_unix:",
        "if False:",
    ),
    ("scorer: select by length", SC, "if s.hours < min_hours:", "if False:"),
    (
        "scorer: a killed session is not complete",
        SC,
        'final = kind == "final"',
        "final = True",
    ),
    (
        "scorer: chain breaks per million",
        SC,
        "1e6 * chain_breaks / chain_checked if chain_checked else None",
        "1e3 * chain_breaks / chain_checked if chain_checked else None",
    ),
    (
        "scorer: book checks weighted by their count",
        SC,
        'checks += n * float(bc.get("all_levels_qty_match", 0.0) if n else 0.0)',
        'checks += float(bc.get("all_levels_qty_match", 0.0) if n else 0.0)',
    ),
    (
        "scorer: lowest id overlap",
        SC,
        'min_j = min(min_j, float(bc.get("min_order_id_jaccard", 1.0)))',
        'min_j = max(min_j, float(bc.get("min_order_id_jaccard", 1.0)))',
    ),
    ("grader: lower bound is inclusive", SC, 'val >= c["lo"]', 'val > c["lo"]'),
    ("grader: upper bound is inclusive", SC, 'val <= c["hi"]', 'val < c["hi"]'),
    (
        "grader: a missing value is no_data",
        SC,
        '"result": "no_data" if ok is None else ("pass" if ok else "fail"),',
        '"result": "pass" if ok is None or ok else "fail",',
    ),
    (
        "grader: identity with no agent is not a pass",
        SC,
        'val = all(a.get("identity_ok", False) for a in agents) if agents else None',
        'val = all(a.get("identity_ok", False) for a in agents) if agents else True',
    ),
    (
        "grader: identity reads every agent",
        SC,
        'val = all(a.get("identity_ok", False) for a in agents)',
        'val = any(a.get("identity_ok", False) for a in agents)',
    ),
    # ---- coverage of a span that never ended ----
    ("span open is put on record", SR, 'store.log({"kind": "open", "start_us": start})', "pass"),
    (
        "each closed file is put on record",
        SR,
        '"kind": "file",\n                "span_start_us": self.start,',
        '"kind": "filed",\n                "span_start_us": self.start,',
    ),
    ("file line counts its own records", SR, '"records": self.file_records,', '"records": self.records,'),
    ("file line starts at its first record", SR, "        self.file_first = t\n", ""),
    (
        "a span that ended cleanly is not counted twice",
        SR,
        'if o.get("kind") != "open" or start in ended:',
        'if o.get("kind") != "open":',
    ),
    (
        "unterminated span ends at its last closed file",
        SR,
        '"end_us": max((int(x["last_us"]) for x in fs), default=start),',
        '"end_us": max((int(x["first_us"]) for x in fs), default=start),',
    ),
    (
        "unterminated span reads only its own files",
        SR,
        'x.get("kind") == "file" and int(x["span_start_us"]) == start]',
        'x.get("kind") == "file"]',
    ),
    # ---- phase 2 rules from the verifier's second read of PR 3 ----
    (
        "sample at an event's own time sees the event",
        FE,
        "while self._next_sample <= new_ts:",
        "while self._next_sample < new_ts:",
    ),
    (
        "label at an event's own time is read after it",
        FE,
        "while q and q[0].due[i] <= new_ts:",
        "while q and q[0].due[i] < new_ts:",
    ),
    (
        "first sample taken at the snapshot's own grid point",
        FE,
        "self._next_sample = ev.ts - ev.ts % self.cfg.sample_us + self.cfg.sample_us",
        "self._next_sample = ev.ts - ev.ts % self.cfg.sample_us",
    ),
    (
        "flow windows survive a gap",
        FE,
        "        for w in self._wins:\n            w.clear()\n        self._vol.clear()",
        "        self._vol.clear()",
    ),
    (
        "volatility window survives a gap",
        FE,
        "        for w in self._wins:\n            w.clear()\n        self._vol.clear()",
        "        for w in self._wins:\n            w.clear()",
    ),
    (
        "window keeps what is exactly one window old",
        FE,
        "while self.items and self.items[0][0] <= cut:",
        "while self.items and self.items[0][0] < cut:",
    ),
    (
        "resync without a gap keeps the segment",
        FE,
        "(after a Gap we are reset already)\n                self._reset()",
        "(after a Gap we are reset already)\n                pass",
    ),
    (
        "open timestamp's flow survives a gap",
        FE,
        "        self._vol.clear()\n        self._flow = [0.0] * len(_FLOW)\n        self.book = Book()",
        "        self._vol.clear()\n        self.book = Book()",
    ),
    (
        "label in bps of the later mid",
        FE,
        "p.row.y[i] = 1e4 * (mid2 - p.mid2) / p.mid2",
        "p.row.y[i] = 1e4 * (mid2 - p.mid2) / mid2",
    ),
    ("size change counted as a price change", FE, "if bp != pbp or ap != pap:", "if True:"),
    (
        "volatility return across a snapshot",
        FE,
        "            self._last_mid2 = self.book.mid2()\n            self._last_change_ts = ev.ts",
        "            self._last_change_ts = ev.ts",
    ),
    (
        "time since change not reset at a snapshot",
        FE,
        "            self._last_mid2 = self.book.mid2()\n            self._last_change_ts = ev.ts",
        "            self._last_mid2 = self.book.mid2()",
    ),
    (
        "skipped sample not counted",
        FE,
        '                self.stats["skipped"] += 1\n                continue',
        "                continue",
    ),
    ("depth imbalance from one level", FE, "bids = heapq.nlargest(n, ", "bids = heapq.nlargest(1, "),
    ("order-flow imbalance ask sign", FE, "e -= aq if ap <= pap else 0.0", "e += aq if ap <= pap else 0.0"),
    ("depletion counted on a price move", FE, "if bp == pbp and bq < pbq:", "if bq < pbq:"),
    (
        "trade sign swapped",
        FE,
        "sign = 1.0 if ev.aggressor is Side.BID else -1.0",
        "sign = -1.0 if ev.aggressor is Side.BID else 1.0",
    ),
    (
        "previous top not set at a snapshot",
        FE,
        "            self._prev_top = self._top()\n            self._last_mid2",
        "            self._last_mid2",
    ),
    (
        "feature microprice weights swapped",
        FE,
        "micro = (bp * aq + ap * bq) / (aq + bq)",
        "micro = (bp * bq + ap * aq) / (aq + bq)",
    ),
    (
        "samples unresolved at the end not counted",
        FE,
        '        """End of input: unresolved samples are dropped."""\n        self._drop_pending()',
        '        """End of input: unresolved samples are dropped."""',
    ),
    (
        "fold validates to the end of the rows",
        ML,
        "va = at_or_after & (ts < edges[k + 1])",
        "va = at_or_after",
    ),
    (
        "fit scales on rows after the cut",
        ML,
        "    st = Standardizer.fit(x[tr])\n    w, b = ridge_fit(st(x[tr]), y[tr], lam)",
        "    st = Standardizer.fit(x)\n    w, b = ridge_fit(st(x[tr]), y[tr], lam)",
    ),
    (
        "fit chooses its penalty on rows after the cut",
        ML,
        "lam, folds = choose_lambda(x[tr], y[tr], ts[tr], gap_us)",
        "lam, folds = choose_lambda(x, y, ts, gap_us)",
    ),
    (
        "baseline chooses its penalty on test rows",
        ML,
        "lam, folds = choose_lambda(x[tr], ytr, ts[tr], gap_us)",
        "lam, folds = choose_lambda(x, y[:, j], ts, gap_us)",
    ),
    (
        "penalty folds not purged",
        ML,
        "splits = walk_forward(ts, folds, gap_us)",
        "splits = walk_forward(ts, folds, 0)",
    ),
    (
        "last label time is the last row's time",
        ML,
        '"last_label_ts": int(ts[tr].max()) + int(horizon_us),',
        '"last_label_ts": int(ts[tr].max()),',
    ),
    (
        "bootstrap resamples rows, not blocks",
        ML,
        "blocks = (ts - ts.min()) // block_us",
        "blocks = np.arange(len(ts))",
    ),
    (
        "bootstrap interval is 25 to 75",
        ML,
        "np.percentile(vals, [2.5, 97.5])",
        "np.percentile(vals, [25, 75])",
    ),
    ("R2 against the mean", ML, "den = float((y**2).sum())", "den = float(((y - y.mean()) ** 2).sum())"),
    (
        "hit rate counts zero moves",
        ML,
        'nz = y != 0\n    return float("nan") if not nz.any()',
        'nz = y == y\n    return float("nan") if not nz.any()',
    ),
    (
        "test side starts after the split",
        ML,
        "(ts < split_ts), (ts >= split_ts)",
        "(ts < split_ts), (ts > split_ts)",
    ),
    (
        "gap edge excluded from training",
        ML,
        "return (ts + gap_us <= split_ts) & (ts < split_ts)",
        "return (ts + gap_us < split_ts) & (ts < split_ts)",
    ),
    ("fit accepts too few rows", ML, "if int(tr.sum()) < 10 * x.shape[1]:", "if False:"),
    ("constant feature divides by zero", ML, "np.where(sd > 0, sd, 1.0)", "sd"),
    (
        "logistic fitted on test rows",
        ML,
        "lw, lb = logistic_fit(xtr[nz], (ytr[nz] > 0).astype(np.float64), lam)",
        "lw, lb = logistic_fit(xte, (yte > 0).astype(np.float64), lam)",
    ),
    (
        "ridge fitted on test rows",
        ML,
        "        w, b = ridge_fit(xtr, ytr, lam)\n        pred = xte @ w + b",
        "        w, b = ridge_fit(xte, yte, lam)\n        pred = xte @ w + b",
    ),
    (
        "gap check uses the shortest horizon",
        ML,
        'return max(int(h) for h in cfg["horizons_us"]) + max(windows)',
        'return min(int(h) for h in cfg["horizons_us"]) + max(windows)',
    ),
    ("fit-linear always reads the first label", CL, 'd["y"][:, j]', 'd["y"][:, 0]'),
    (
        "fit-linear cut ignores the horizon",
        CL,
        "int(args.until_unix * 1e6), gap, horizon_us)",
        "int(args.until_unix * 1e6), gap, 1)",
    ),
    (
        "model file names the first horizon",
        CL,
        '        fit["intercept"],\n        horizon_us,',
        '        fit["intercept"],\n        int(cfg["horizons_us"][0]),',
    ),
    (
        "features ignores --sample-ms",
        CL,
        "cfg = FeatureConfig(sample_us=int(args.sample_ms * 1000))",
        "cfg = FeatureConfig()",
    ),
    (
        "baseline ignores --split-unix",
        CL,
        "split = int(args.split_unix * 1e6) if args.split_unix else int(np.quantile(ts, args.split_frac))",
        "split = int(np.quantile(ts, args.split_frac))",
    ),
    (
        "fit-linear reads --until-unix in ms",
        CL,
        "int(args.until_unix * 1e6), gap, horizon_us)",
        "int(args.until_unix * 1e3), gap, horizon_us)",
    ),
    (
        "baseline ignores --gap-s",
        CL,
        "    gap = int(args.gap_s * 1e6)\n    require_gap(gap, json.loads",
        "    gap = int(120 * 1e6)\n    require_gap(gap, json.loads",
    ),
    (
        "fit-linear ignores --gap-s",
        CL,
        "    gap = int(args.gap_s * 1e6)\n    require_gap(gap, cfg)",
        "    gap = int(120 * 1e6)\n    require_gap(gap, cfg)",
    ),
    ("model horizon check dropped", FV, "if spec.horizon_us not in cfg.horizons_us:", "if False:"),
    (
        "forecast stale at exactly its age limit",
        FV,
        "ts - lat[0] > self.max_age_us:",
        "ts - lat[0] >= self.max_age_us:",
    ),
    ("forecast never refreshed", FV, "if lat[0] != self._at:", "if self._at is None:"),
    ("model intercept dropped", FV, "return self.intercept + sum(", "return 0.0 + sum("),
    (
        "raw directory is not a store path",
        RC,
        "(path in (root, raw) or raw in path.parents)",
        "(path == root or raw in path.parents)",
    ),
    (
        "relative store path is not a store",
        RC,
        "    path = path.resolve()  # a relative path has no parents to walk up to the store's root\n",
        "",
    ),
    (
        "store read takes a file line still being written",
        RC,
        '                if not line.endswith("\\n"):\n                    break\n                o = json.loads',
        "                o = json.loads",
    ),
    (
        "coverage reads a line still being written",
        SR,
        '                if not line.endswith("\\n"):\n                    break  # a recorder is in the middle of writing this line\n',
        "",
    ),
    (
        "order with a key written twice stored as a row",
        CP,
        '        if repeated:\n            return "escape"  # a key written twice would read back once\n',
        "",
    ),
    (
        "repeated key not looked for",
        CP,
        'msg = json.loads(rec["m"], object_pairs_hook=_no_repeats)',
        'msg = json.loads(rec["m"])',
    ),
    # ---- recorder guards and the compact container ----
    (
        "message with its keys in another order stored as a row",
        CP,
        'return json.dumps(msg, separators=(",", ":"))',
        'return json.dumps(msg, sort_keys=True, separators=(",", ":"))',
    ),
    ("store read takes a file that was never closed", RC, "if files is None:", "if True:"),
    (
        "store read in name order",
        RC,
        "        return out\n    return None",
        "        return sorted(out)\n    return None",
    ),
    (
        "one day's directory reads the whole store",
        RC,
        'if o.get("kind") == "file" and path in p.parents:',
        'if o.get("kind") == "file":',
    ),
    (
        "any coverage log above a directory makes it a store",
        RC,
        "if not log.is_file() or not (path in (root, raw) or raw in path.parents):",
        "if not log.is_file():",
    ),
    ("second file of one second sorts first", SR, 'f"{base}_{n}{SUFFIX}"', 'f"{base}-{n}{SUFFIX}"'),
    (
        "recorder stops on battery",
        SR,
        'if power == "battery":\n            return "battery"',
        'if False:\n            return "battery"',
    ),
    (
        "recorder stops when power is unknown",
        SR,
        'if power != "ac" and not self.limits.allow_unknown_power:',
        "if False:",
    ),
    ("recorder stops when the lid closes", SR, "if self.probes.lid_closed():", "if False:"),
    (
        "recorder stops under the free-disk floor",
        SR,
        "if self.probes.free(self.root) < self.limits.min_free_bytes:",
        "if False:",
    ),
    (
        "recorder stops at the store cap",
        SR,
        ">= self.limits.cap_bytes - MARGIN_BYTES:",
        ">= self.limits.cap_bytes * 1000:",
    ),
    ("store cap is 15 GB", SR, "cap_bytes: int = 15 * GB", "cap_bytes: int = 150 * GB"),
    ("free-disk floor is 20 GiB", SR, "min_free_bytes: int = 20 * GIB", "min_free_bytes: int = 2 * GIB"),
    ("store refuses a directory inside a git repository", SR, "if repo is not None:", "if False:"),
    ("a sleep ends the span", SR, 'self.reason = "sleep"  # the process was frozen: the Mac slept', "pass"),
    (
        "a sleep span ends at its last line",
        SR,
        'end = max(span.last_r, span.start) if span.reason == "sleep" else clock()',
        "end = clock()",
    ),
    (
        "guards are checked while recording",
        SR,
        "self.reason = self.store.blocked(self.base_used + self.closed_bytes + self.writer.bytes_written)",
        "self.reason = None",
    ),
    (
        "every span starts with the gap marker",
        SR,
        'self.on_record({"r": start, "c": "gap", "pair": None, "m": "recorder_start"})',
        "pass",
    ),
    ("files rotate", SR, "if r >= self.next_rotate:", "if False:"),
    # ---- market orders, exchange-time order, refused messages ----
    (
        "market buy prints are not capped by a size of 0",
        E,
        "size = None if ag is None or ag.size <= 0 else ag.size",
        "size = None if ag is None else ag.size",
    ),
    (
        "a size-0 market order is held aside",
        BK,
        "if ev.oid not in self.orders and ev.qty >= 0 and self.crosses(ev.side, ev.px):",
        "if ev.oid not in self.orders and ev.qty > 0 and self.crosses(ev.side, ev.px):",
    ),
    (
        "a size-0 market order ends only with its delete",
        BK,
        "if ag.qty <= 0:  # a market order created without a size: only its delete ends it\n                return",
        "if False:\n                return",
    ),
    (
        "a deleted order's off-grid price is rounded",
        W,
        'px, exact = spec.px_nearest(str(data["price_str"]))',
        'px, exact = spec.px(str(data["price_str"])), True',
    ),
    (
        "an off-grid delete price is flagged",
        EV,
        "return int(whole), scaled == whole",
        "return int(whole), True",
    ),
    (
        "a created order's off-grid price is refused",
        EV,
        "if scaled != scaled.to_integral_value():\n        raise ValueError",
        "if False:\n        raise ValueError",
    ),
    (
        "parse check covers our channels only",
        W,
        "if pair is None or pair not in specs:\n        return True\n    try:",
        "if pair is None:\n        return True\n    try:",
    ),
    (
        "parse check catches a refused message",
        W,
        "    except PARSE_ERRORS:\n        return False\n    return True",
        "    except PARSE_ERRORS:\n        return True\n    return True",
    ),
    (
        "reorder: exchange-time order",
        SQR,
        "heapq.heappush(self._heap, (ev.ts, 0 if isinstance(ev, Trade) else 1, self._seq, r, ev))",
        "heapq.heappush(self._heap, (self._seq, 0 if isinstance(ev, Trade) else 1, self._seq, r, ev))",
    ),
    (
        "reorder: prints first inside a timestamp",
        SQR,
        "(ev.ts, 0 if isinstance(ev, Trade) else 1, self._seq, r, ev)",
        "(ev.ts, 1, self._seq, r, ev)",
    ),
    (
        "reorder: holds for the whole window",
        SQR,
        "self._heap[0][3] + self.hold_us <= r",
        "self._heap[0][3] + self.hold_us // 2 <= r",
    ),
    (
        "reorder: counts an event that missed its place",
        SQR,
        'self.stats["late"] += 1  # its place in exchange time had already gone by',
        "pass",
    ),
    (
        "reorder: counts moved events",
        SQR,
        'self.stats["moved"] += 1  # released after an event that arrived later',
        "pass",
    ),
    ("sequencer drops an event older than its snapshot", SQR, "if ev.ts < self.snap_ts:", "if False:"),
    (
        "sequencer keeps an event at the snapshot's own time",
        SQR,
        "if ev.ts < self.snap_ts:",
        "if ev.ts <= self.snap_ts:",
    ),
    ("session holds events for reorder_ms", SE, "Reorder(round(cfg.reorder_ms * 1000))", "Reorder(0)"),
    ("reorder_ms default is 500", C, "reorder_ms: float = 500.0", "reorder_ms: float = 0.0"),
    (
        "a refused message resets its pair",
        SE,
        'ev, refused = Gap(0, "parse_error"), True',
        "ev, refused = None, True",
    ),
    ("a refused message is counted", SE, "self.parse_errors[pair] += 1", "pass"),
    (
        "a refused message is not a client gap",
        SE,
        "if isinstance(ev, Gap) and not refused:",
        "if isinstance(ev, Gap):",
    ),
    ("off-grid delete prices are counted", SE, "self.off_grid_deletes[p] += 1", "pass"),
    (
        "held events go ahead of a gap",
        SE,
        "for held, arrived in self.reorder[p].release(None):\n                    self._apply(p, held, arrived)",
        "for held, arrived in ():\n                    self._apply(p, held, arrived)",
    ),
    (
        "session end releases held events",
        SE,
        '    def close(self, reason: str = "end") -> dict[str, Any]:\n        self._release(None)',
        '    def close(self, reason: str = "end") -> dict[str, Any]:\n        pass',
    ),
    ("client: a refused message writes a gap line", LV, 'why = "parse_error"\n', "why = None\n"),
    ("client: a refused message is counted", LV, 'stats["parse_errors"] += 1', "pass"),
    ("client: one snapshot round in flight per pair", LV, "if t is not None and not t.done():", "if False:"),
    (
        "client: one more round after a running one",
        LV,
        "again.add(pair)  # one more round when the running one ends",
        "pass",
    ),
    (
        "a size-0 market order never rests",
        BK,
        "if o.qty <= 0:  # a market order still open when its timestamp ends: nothing to rest\n                self.anomalies",
        "if False:\n                self.anomalies",
    ),
    # ---- offline stream (features) = the session's stream ----
    (
        "offline stream holds events like a session",
        SQR,
        "held = {p: Reorder(hold_us) for p in specs}",
        "held = {p: Reorder(0) for p in specs}",
    ),
    (
        "offline stream: held events go ahead of a gap",
        SQR,
        "for waiting, _ in held[p].release(None):\n                        yield p, waiting",
        "for waiting, _ in ():\n                        yield p, waiting",
    ),
    (
        "offline stream: a refused message resets its pair",
        SQR,
        'ev = Gap(0, "parse_error")\n        if ev is None:',
        "ev = None\n        if ev is None:",
    ),
    (
        "offline stream releases what is due before the next record",
        SQR,
        'r = int(rec["r"])\n        yield from due(r)',
        'r = int(rec["r"])',
    ),
    (
        "offline stream ends by releasing held events",
        SQR,
        "        yield from due(r)\n    yield from due(None)",
        "        yield from due(r)",
    ),
    (
        "features read the session's event order",
        FE,
        "hold_us = round(Config().reorder_ms * 1000)",
        "hold_us = 0",
    ),
    (
        "scorer: out-of-order events pooled over sessions",
        SC,
        'late += int(ro.get("late", 0))',
        'late = int(ro.get("late", 0))',
    ),
    (
        "scorer: out-of-order rate is per held event",
        SC,
        '"out_of_order_per_million": 1e6 * late / held if held else None,',
        '"out_of_order_per_million": 1e6 * late / events if events else None,',
    ),
    (
        "scorer: reordered share counts moved events",
        SC,
        '"reordered_frac": moved / held if held else None,',
        '"reordered_frac": late / held if held else None,',
    ),
    (
        "scorer: refused messages pooled",
        SC,
        'refused += int(fp.get("parse_errors", 0))',
        'refused = int(fp.get("parse_errors", 0))',
    ),
    (
        "scorer: off-grid delete prices pooled",
        SC,
        'off_grid += int(fp.get("off_grid_delete_prices", 0))',
        'off_grid += int(fp.get("parse_errors", 0))',
    ),
    (
        "session releases what is due before the next record",
        SE,
        "self._release(r)  # the arrival clock moved: hand over the events that are now due",
        "pass",
    ),
    # ---- second review of the scorer (Verifier 2, 2026-12-24) ----
    ("select: since is inclusive", SC, "s.started_unix < since_unix", "s.started_unix <= since_unix"),
    ("select: until is exclusive", SC, "s.started_unix >= until_unix", "s.started_unix > until_unix"),
    (
        "select: a session of exactly the minimum counts",
        SC,
        "if s.hours < min_hours:",
        "if s.hours <= min_hours:",
    ),
    ("select: output by start time", SC, "return sorted(out, key=lambda s: s.started_unix)", "return out"),
    (
        "scorer: an agent's hours are its own sessions'",
        SC,
        "hours = sum(s.hours for s in sessions if name in s.agents.get(pair, {}))",
        "hours = sum(s.hours for s in sessions)",
    ),
    ("scorer: pooled identity needs every session", SC, 'm["identity_ok"] = all(', 'm["identity_ok"] = any('),
    (
        "scorer: complete sessions are counted, not all",
        SC,
        '"complete_sessions": sum(s.complete for s in sessions),',
        '"complete_sessions": len(sessions),',
    ),
    (
        "scorer: complete needs the end reason",
        SC,
        'complete = final and end_reason == "end"',
        "complete = final",
    ),
    (
        "grader: a silent agent block fails identity",
        SC,
        'val = all(a.get("identity_ok", False) for a in agents)',
        'val = all(a.get("identity_ok", True) for a in agents)',
    ),
    (
        "bootstrap: a replicate has n sessions",
        SC,
        "[rng.randrange(n) for _ in range(n)]",
        "[rng.randrange(n) for _ in range(n - 1)]",
    ),
    ("bootstrap: half the replicates are enough", SC, "if len(vals) < reps // 2:", "if len(vals) < reps:"),
    (
        "bootstrap: adverse selection is its own sum",
        SC,
        '"adverse_60s_bps": _bps(adv60, notional),',
        '"adverse_60s_bps": _bps(spread, notional),',
    ),
    (
        "bootstrap: inventory is its own sum",
        SC,
        '"inventory_bps": _bps(inv, notional),',
        '"inventory_bps": _bps(pnl, notional),',
    ),
    (
        "bootstrap: fills per hour is over hours",
        SC,
        '"fills_per_hour": fills / hours if hours > 0 else None,',
        '"fills_per_hour": fills / notional if notional > 0 else None,',
    ),
    (
        "bootstrap: spread is its own sum",
        SC,
        '"spread_bps": _bps(spread, notional),',
        '"spread_bps": _bps(pnl, notional),',
    ),
    (
        "bootstrap: every session of the replicate",
        SC,
        "        for i in sample:",
        "        for i in sample[:1]:",
    ),
    (
        "pin: no manifest is accepted",
        SC,
        "    if not manifest.is_file():\n        raise ValueError",
        "    if False:\n        raise ValueError",
    ),
    (
        "pin: a file not in the manifest is accepted",
        SC,
        "    if not pins:\n        raise ValueError",
        "    if False:\n        raise ValueError",
    ),
    (
        "pin: a wrong length is accepted",
        SC,
        "    if len(raw) != length:\n        raise ValueError",
        "    if False:\n        raise ValueError",
    ),
    (
        "pin: a wrong hash is accepted",
        SC,
        "    if hashlib.sha256(raw).hexdigest() != sha:\n        raise ValueError",
        "    if False:\n        raise ValueError",
    ),
    (
        "pin: earlier pins are not checked",
        SC,
        "        if hashlib.sha256(raw[:n]).hexdigest() != s:\n            raise ValueError",
        "        if False:\n            raise ValueError",
    ),
    (
        "pin: earlier pins hash the whole file",
        SC,
        "        if hashlib.sha256(raw[:n]).hexdigest() != s:\n",
        "        if n == len(raw) and hashlib.sha256(raw).hexdigest() != s:\n",
    ),
    ("pin: the shortest pin is used", SC, "    length, sha = max(pins)\n", "    length, sha = min(pins)\n"),
    ("pin: the first pin is used", SC, "    length, sha = max(pins)\n", "    length, sha = pins[0]\n"),
    (
        "pin: the key ignores the directory",
        SC,
        '    key = f"{p.parent.name}/{p.name}"\n',
        "    key = p.name\n",
    ),
    (
        "pin: a malformed manifest line is skipped",
        SC,
        "        if len(parts) != 3:\n            raise ValueError",
        "        if len(parts) != 3:\n            continue\n            raise ValueError",
    ),
    (
        "pin: lines for other files count",
        SC,
        "        if parts[0] == key:\n",
        "        if True:\n",
    ),
    (
        "pin: the CLI skips the check",
        CL,
        "                bands_raw, pinned = read_pinned(args.bands)\n",
        "                bands_raw, pinned = Path(args.bands).read_bytes(), str(args.bands)\n",
    ),
    (
        "pin: a refusal is not an error",
        CL,
        '            print(f"refused to grade: {e}", file=sys.stderr)\n            return 2\n',
        '            print(f"refused to grade: {e}", file=sys.stderr)\n',
    ),
    (
        "pin: the output does not name the pin",
        CL,
        '"version": bands.get("version"), "pinned": pinned}',
        '"version": bands.get("version"), "pinned": None}',
    ),
    (
        "bands: no claims is refused",
        SC,
        "if not isinstance(claims, list) or not claims:\n        raise ValueError",
        "if False:\n        raise ValueError",
    ),
    (
        "bands: a claim needs an id",
        SC,
        "if not isinstance(cid, str) or not cid:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: an id is used once",
        SC,
        "if cid in ids:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: unknown kind is refused",
        SC,
        "if kind not in _CLAIM_KEYS:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: unknown key is refused",
        SC,
        "if extra:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: a missing field is refused",
        SC,
        "if missing:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: vs_l3 is a boolean",
        SC,
        'if "vs_l3" in c and not isinstance(c["vs_l3"], bool):\n            raise ValueError',
        "if False:\n            raise ValueError",
    ),
    (
        "bands: a claim needs a bound",
        SC,
        "if not bounds:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: a bound is a number",
        SC,
        "if any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds):\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "bands: true is not a number",
        SC,
        "if any(isinstance(b, bool) or not isinstance(b, (int, float)) for b in bounds):",
        "if any(not isinstance(b, (int, float)) for b in bounds):",
    ),
    (
        "bands: lo above hi is refused",
        SC,
        "if len(bounds) == 2 and bounds[0] > bounds[1]:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "grader checks the bands before grading",
        SC,
        "    check_bands(bands)\n    results = []",
        "    results = []",
    ),
    (
        "load: two sessions in one file are refused",
        SC,
        "if header is not None:\n                raise ValueError",
        "if False:\n                raise ValueError",
    ),
    ("load: the same bytes are one session", SC, "if s.sha256 in seen:", "if False:"),
    (
        "load: two files for one session are refused",
        SC,
        "if key in starts:\n            raise ValueError",
        "if False:\n            raise ValueError",
    ),
    (
        "load: the session key includes the commit",
        SC,
        "key = (s.commit, s.started_unix)",
        'key = ("", s.started_unix)',
    ),
    (
        "scorer: inputs carry each file's hash",
        SC,
        '"sha256": s.sha256,\n                "commit": s.commit,',
        '"sha256": "",\n                "commit": s.commit,',
    ),
    (
        "scorer: unreadable order ids pooled",
        SC,
        'chain_unchecked += int(chain.get("unchecked", 0))',
        'chain_unchecked = int(chain.get("unchecked", 0))',
    ),
    ("chain: an order message without an id is counted", W, "self.unchecked[ch] += 1", "pass"),
    (
        "chain: only order messages count as unreadable",
        W,
        'if ch.startswith("live_orders_") and str(msg.get("event", "")).startswith("order_"):',
        'if ch.startswith("live_orders_"):',
    ),
    ("cli: --since-unix reaches the selection", CL, "since_unix=args.since_unix,", "since_unix=None,"),
    ("cli: --until-unix reaches the selection", CL, "until_unix=args.until_unix,", "until_unix=None,"),
    ("cli: --min-hours reaches the selection", CL, "min_hours=args.min_hours,", "min_hours=0.0,"),
    (
        "cli: --reps reaches the bootstrap",
        CL,
        "out = score(sessions, reps=args.reps)",
        "out = score(sessions)",
    ),
    (
        "cli: no session selected is an error",
        CL,
        "if not sessions:\n        print",
        "if False:\n        print",
    ),
    (
        "cli: the graded output names its bands file",
        CL,
        'g["bands"] = {**file_identity(args.bands), "version": bands.get("version"), "pinned": pinned}',
        'g["bands"] = {"version": bands.get("version"), "pinned": pinned}',
    ),
    (
        "cli: coverage is session hours over the window",
        CL,
        "coverage(sessions, args.since_unix, args.until_unix) if window else None",
        "coverage(loaded, args.since_unix, args.until_unix) if window else None",
    ),
    (
        "cli: a session whose client raised says so",
        CL,
        'reason = "error"  # what the file says',
        'reason = "end"  # what the file says',
    ),
    ("client: 60 s of silence ends the connection", LV, "if silent_s >= 60:", "if silent_s >= 65:"),
    ("client: silence does end the connection", LV, "if silent_s >= 60:", "if False:"),
    ("client: 55 s of silence does not end it", LV, "if silent_s >= 60:", "if silent_s >= 55:"),
    (
        "client: a message restarts the silence count",
        LV,
        "                        silent_s = 0.0\n                        text = raw",
        "                        text = raw",
    ),
    (
        "bands: vs_base is a boolean",
        SC,
        'if "vs_base" in c and not isinstance(c["vs_base"], bool):\n            raise ValueError',
        "if False:\n            raise ValueError",
    ),
    (
        "bands: one comparison per claim",
        SC,
        'if c.get("vs_l3") and c.get("vs_base"):\n            raise ValueError',
        "if False:\n            raise ValueError",
    ),
    # ---- third review (Verifier 2 on 66cf02c, 2026-12-24): feed rules no test held ----
    (
        "a refused message resets only its own pair",
        SE,
        "targets = list(self.engines) if (pair is None and isinstance(ev, Gap)) else [pair]",
        "targets = list(self.engines) if ((pair is None or refused) and isinstance(ev, Gap)) else [pair]",
    ),
    (
        "a refused message does not restart the chain",
        SE,
        "if isinstance(ev, Gap) and pair is None:",
        "if isinstance(ev, Gap) and (pair is None or refused):",
    ),
    (
        "a refused record that is not a pair message is raised",
        SE,
        "if pair is None or pair not in self.engines:\n                raise",
        "if pair is None or pair not in self.engines:\n                return",
    ),
    (
        "delay is measured at arrival, not at release",
        SE,
        "for ev, arrived in ro.release(r):\n                self._apply(p, ev, arrived)",
        "for ev, arrived in ro.release(r):\n                self._apply(p, ev, arrived if r is None else r)",
    ),
    (
        "snapshot reach-back is read from order messages, not prints",
        SQR,
        "first = next((e for e in self.buffer if not isinstance(e, Trade)), None)",
        "first = self.buffer[0] if self.buffer else None",
    ),
    (
        "live: a REST body that is not a book is not recorded",
        LV,
        "if not book_parses(body, specs.get(pair)):",
        "if False:",
    ),
    ("live: REST retry wait is 2 s", LV, "REST_RETRY_S = 2.0", "REST_RETRY_S = 0.2"),
    # ---- Verifier 2's notes on 4b5c898 (2026-12-24) ----
    ("scorer: select by mode", SC, "if mode is not None and s.mode != mode:", "if False:"),
    (
        "scorer: a header without a mode is not a live session",
        SC,
        "return m if isinstance(m, str) else None",
        'return m if isinstance(m, str) else "live"',
    ),
    ("scorer: inputs name the mode", SC, '"mode": s.mode,', '"mode": None,'),
    (
        "cli: --mode reaches the selection",
        CL,
        'mode=None if args.mode == "any" else args.mode,',
        "mode=None,",
    ),
    ("cli: only live sessions by default", CL, 'default="live",', 'default="any",'),
    ("cli: the output names the mode asked for", CL, '"mode": args.mode,', '"mode": None,'),
    (
        "bands: an empty id is no id",
        SC,
        "if not isinstance(cid, str) or not cid:",
        "if not isinstance(cid, str):",
    ),
    (
        "grader: a claim on a block names the claim",
        SC,
        "if isinstance(v, bool) or not isinstance(v, (int, float)):\n        raise ValueError",
        "if False:\n        raise ValueError",
    ),
    (
        "grader: a flag is not a number",
        SC,
        "if isinstance(v, bool) or not isinstance(v, (int, float)):",
        "if not isinstance(v, (int, float)):",
    ),
    (
        "grader: a feed claim on a block names the claim",
        SC,
        '_number(out.get("feed", {}).get(c["pair"], {}).get(c["metric"]), c)',
        '(lambda v: None if v is None else float(v))(out.get("feed", {}).get(c["pair"], {}).get(c["metric"]))',
    ),
    (
        "scorer: a line that is not an object is refused",
        SC,
        "if not isinstance(obj, dict):\n            raise ValueError",
        "if not isinstance(obj, dict):\n            continue  # ValueError",
    ),
    ("coverage: a session is cut at the window's end", SC, "min(b, until_unix)", "b"),
    ("coverage: a session is cut at the window's start", SC, "max(a, since_unix)", "a"),
    ("coverage: an empty window has none", SC, "if span_s <= 0:", "if span_s < 0:"),
    # ---- Verifier 2's survivors at 4b5c898 (2026-12-24) ----
    (
        "session writes the chain's unchecked count",
        SE,
        '"unchecked": self.chain.unchecked[orders_channel(p)],',
        '"unchecked": 0,',
    ),
    (
        "live: the client's stats carry the unchecked count",
        LV,
        'stats["chain_unchecked"] = sum(chain.unchecked.values())',
        'stats["chain_unchecked"] = 0',
    ),
    (
        "scorer: nothing after a bad line is read",
        SC,
        "break  # a torn line (a killed job's last): nothing after it is read",
        "continue",
    ),
    ("scorer: a line ends at a newline only", SC, '.split("\\n")', ".splitlines()"),
    (
        "bands: an empty field is a missing field",
        SC,
        "if not isinstance(c.get(k), str) or not c[k]]",
        "if not isinstance(c.get(k), str)]",
    ),
    # ---- sequence model: the verifier's read of PR 4 (its hand mutants, then the new rules) ----
    ("window one sample too long", SQ, "np.flatnonzero(run >= window - 1)", "np.flatnonzero(run >= window)"),
    (
        "forecast input shape unchecked",
        SQ,
        "if windows.ndim != 3 or windows.shape[1] != self.window or windows.shape[2] != len(self.names):",
        "if False:",
    ),
    (
        "convolution's ReLU dropped",
        SQ,
        'c = np.maximum(0.0, np.einsum("ntik,cik->ntc", cols, a["conv_w"]) + a["conv_b"])',
        'c = np.einsum("ntik,cik->ntc", cols, a["conv_w"]) + a["conv_b"]',
    ),
    ("convolution bias dropped", SQ, 'a["conv_w"]) + a["conv_b"])', 'a["conv_w"]))'),
    ("GRU hidden bias dropped", SQ, 'gh = h @ a["w_hh"].T + a["b_hh"]', 'gh = h @ a["w_hh"].T'),
    (
        "head bias dropped",
        SQ,
        '(h @ a["head_w"].T + a["head_b"]) * a["y_scale"]',
        '(h @ a["head_w"].T) * a["y_scale"]',
    ),
    ("window mean not subtracted", SQ, 'z = (windows - a["mean"]) / a["scale"]', 'z = windows / a["scale"]'),
    (
        "training cut on the shortest label",
        SQ,
        "    horizon = max(horizons)\n    need_gap(gap_us, features, c.window)",
        "    horizon = min(horizons)\n    need_gap(gap_us, features, c.window)",
    ),
    (
        "sequence scaler sees purge rows",
        SQ,
        "fit_rows = dev & (ts < val_start - gap_us)",
        "fit_rows = dev & (ts < val_start)",
    ),
    (
        "fit windows inside the purge gap",
        SQ,
        "fit_ends = ends[ts[ends] < val_start - gap_us]",
        "fit_ends = ends[ts[ends] < val_start]",
    ),
    (
        "validation starts after its first row",
        SQ,
        "val_ends = ends[ts[ends] >= val_start]",
        "val_ends = ends[ts[ends] > val_start]",
    ),
    ("label scale from all rows", SQ, "y_sd = y[fit_rows].std(axis=0)", "y_sd = y.std(axis=0)"),
    (
        "sequence scaler sees validation rows",
        SQ,
        "st = Standardizer.fit(x[fit_rows])",
        "st = Standardizer.fit(x[dev])",
    ),
    ("last epoch kept, not the best", SQ, "if v < best - 1e-9:", "if True:"),
    (
        "no shuffle before the max_train cut",
        SQ,
        "order = rng.permutation(fit_ends)[: c.max_train]",
        "order = fit_ends[: c.max_train]",
    ),
    (
        "sequence last label time is the last row's time",
        SQ,
        '"last_label_ts": t1 + horizon,',
        '"last_label_ts": t1,',
    ),
    (
        "zero-forecast loss taken on fit rows",
        SQ,
        "zero = float((ys[val_ends] ** 2).mean())",
        "zero = float((ys[fit_ends] ** 2).mean())",
    ),
    ("model trained exactly up to the split refused", SQ, "if until > split_ts:", "if until >= split_ts:"),
    (
        "test windows inside the purge gap",
        SQ,
        "    ends = ends[te[ends]]\n    out: dict",
        "    ends = ends[~tr[ends]]\n    out: dict",
    ),
    (
        "comparison ridge scaled on all rows",
        SQ,
        "    st = Standardizer.fit(x[tr])\n    tte",
        "    st = Standardizer.fit(x)\n    tte",
    ),
    (
        "comparison ridge fitted on the first label",
        SQ,
        "w, b = ridge_fit(st(x[tr]), y[tr, j], lam)",
        "w, b = ridge_fit(st(x[tr]), y[tr, 0], lam)",
    ),
    ("every horizon scored against the first label", SQ, "yte = y[ends, j]", "yte = y[ends, 0]"),
    (
        "model-minus-ridge sign swapped",
        SQ,
        '"seq_minus_ridge_r2": r2_vs_zero(yte, sp) - r2_vs_zero(yte, rp),',
        '"seq_minus_ridge_r2": r2_vs_zero(yte, rp) - r2_vs_zero(yte, sp),',
    ),
    (
        "bootstrap difference is a sum",
        SQ,
        "return r2_vs_zero(yte[i], sp[i]) - r2_vs_zero(yte[i], rp[i])",
        "return r2_vs_zero(yte[i], sp[i]) + r2_vs_zero(yte[i], rp[i])",
    ),
    (
        "sequence hit rate is the ridge's",
        SQ,
        '"seq_hit": hit_rate(yte, sp),',
        '"seq_hit": hit_rate(yte, rp),',
    ),
    (
        "ridge hit rate is the sequence model's",
        SQ,
        '"ridge_hit": hit_rate(yte, rp),',
        '"ridge_hit": hit_rate(yte, sp),',
    ),
    (
        "sequence interval from the ridge's forecasts",
        SQ,
        "lambda i, yte=yte, sp=sp: r2_vs_zero(yte[i], sp[i]), block_us, reps",
        "lambda i, yte=yte, sp=rp: r2_vs_zero(yte[i], sp[i]), block_us, reps",
    ),
    (
        "ridge R2 is the sequence model's",
        SQ,
        '"ridge_r2": r2_vs_zero(yte, rp),',
        '"ridge_r2": r2_vs_zero(yte, sp),',
    ),
    ("constant label column scaled by zero", SQ, "y_scale = np.where(y_sd > 0, y_sd, 1.0)", "y_scale = y_sd"),
    ("label columns not checked against the horizons", SQ, "if y.shape[1] != len(horizons):", "if False:"),
    (
        "comparison ridge penalty fixed at 100",
        SQ,
        "w, b = ridge_fit(st(x[tr]), y[tr, j], lam)",
        "w, b = ridge_fit(st(x[tr]), y[tr, j], 100.0)",
    ),
    ("comparison train rows count every row", SQ, '"train_rows": int(tr.sum()),', '"train_rows": len(ts),'),
    ("training seed not set", SQ, "    torch.manual_seed(c.seed)\n", "    pass\n"),
    ("default channels 8", SQ, "conv_channels: int = 16", "conv_channels: int = 8"),
    ("default kernel 3", SQ, "kernel: int = 5", "kernel: int = 3"),
    ("default hidden units 16", SQ, "hidden: int = 32", "hidden: int = 16"),
    ("default validation share 0.5", SQ, "val_frac: float = 0.2", "val_frac: float = 0.5"),
    ("default window 5", SQ, "window: int = 50  # samples", "window: int = 5  # samples"),
    ("default epochs 80", SQ, "epochs: int = 8", "epochs: int = 80"),
    (
        "sequence forecast stale at exactly its age limit",
        FV,
        "        if ts - w[0] > self.max_age_us:",
        "        if ts - w[0] >= self.max_age_us:",
    ),
    ("sequence forecast never stale", FV, "        if ts - w[0] > self.max_age_us:", "        if False:"),
    ("sequence forecast recomputed on every call", FV, "if w[0] != self._at:", "if True:"),
    ("missing window not counted", FV, 'self.stats["no_window"] += 1', 'self.stats["no_window"] += 0'),
    ("session report keeps the epoch losses", FV, 'if k != "val_mse_by_epoch"', "if True"),
    (
        "sequence default clip 50 bps",
        FV,
        "max_age_us: int = 1_000_000, clip_bps: float = 5.0\n    ) -> None:\n        cfg = feature_config(spec.features)",
        "max_age_us: int = 1_000_000, clip_bps: float = 50.0\n    ) -> None:\n        cfg = feature_config(spec.features)",
    ),
    (
        "sequence default age limit 10 s",
        FV,
        "max_age_us: int = 1_000_000, clip_bps: float = 5.0\n    ) -> None:\n        cfg = feature_config(spec.features)",
        "max_age_us: int = 10_000_000, clip_bps: float = 5.0\n    ) -> None:\n        cfg = feature_config(spec.features)",
    ),
    (
        "stale sequence forecast not counted",
        FV,
        '            self.stats["stale"] += 1\n            return 0.0\n        if w[0] != self._at:',
        "            return 0.0\n        if w[0] != self._at:",
    ),
    (
        "clipped forecast not counted",
        FV,
        'self.stats["clipped"] += raw != self._pred\n            self._at = w[0]',
        "self._at = w[0]",
    ),
    ("sequence horizon setting ignored", C, "cfg.seq_horizon_s * 1_000_000", "10 * 1_000_000"),
    ("sequence horizon default 1 s", C, "seq_horizon_s: int = 10", "seq_horizon_s: int = 1"),
    (
        "fit-seq default gap",
        CL,
        'fs.add_argument("--gap-s", type=float, default=130.0, help=GAP_HELP)',
        'fs.add_argument("--gap-s", type=float, default=240.0, help=GAP_HELP)',
    ),
    (
        "fit-seq default window",
        CL,
        'fs.add_argument("--window", type=int, default=50)',
        'fs.add_argument("--window", type=int, default=25)',
    ),
    (
        "fit-seq default epochs",
        CL,
        'fs.add_argument("--epochs", type=int, default=8)',
        'fs.add_argument("--epochs", type=int, default=1)',
    ),
    (
        "eval-seq default gap",
        CL,
        'es.add_argument("--gap-s", type=float, default=130.0, help=GAP_HELP)',
        'es.add_argument("--gap-s", type=float, default=240.0, help=GAP_HELP)',
    ),
    (
        "eval-seq default block",
        CL,
        'es.add_argument("--block-s", type=float, default=3600.0)',
        'es.add_argument("--block-s", type=float, default=60.0)',
    ),
    (
        "eval-seq default replicates",
        CL,
        'es.add_argument("--reps", type=int, default=1000)',
        'es.add_argument("--reps", type=int, default=10)',
    ),
    (
        "fit-seq names the columns in another order",
        CL,
        '        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        cfg,',
        '        tuple(str(n) for n in d["x_names"])[::-1],\n        json.loads(str(d["cfg"])),\n        cfg,',
    ),
    (
        "fit-seq does not save the model",
        CL,
        '    spec.save(args.out)\n    print(json.dumps({"out": args.out, **spec.trained}, indent=1))',
        '    print(json.dumps({"out": args.out, **spec.trained}, indent=1))',
    ),
    (
        "sequence gap leaves out the model's window",
        SQ,
        'return min_gap_us(features) + (window - 1) * int(features["sample_us"])',
        "return min_gap_us(features)",
    ),
    (
        "sequence gap leaves out the horizon and feature window",
        SQ,
        'return min_gap_us(features) + (window - 1) * int(features["sample_us"])',
        'return (window - 1) * int(features["sample_us"])',
    ),
    (
        "sequence gap counts one sample too many",
        SQ,
        '(window - 1) * int(features["sample_us"])',
        'window * int(features["sample_us"])',
    ),
    (
        "sequence gap equal to the smallest refused",
        SQ,
        "    need = seq_gap_us(features, window)\n    if gap_us < need:",
        "    need = seq_gap_us(features, window)\n    if gap_us <= need:",
    ),
    ("sequence fit does not check the gap", SQ, "    need_gap(gap_us, features, c.window)\n", ""),
    (
        "sequence evaluation does not check the gap",
        SQ,
        "    need_gap(gap_us, spec.features, spec.window)\n",
        "",
    ),
    (
        "model scored inside a gap of its last training row",
        SQ,
        "    if last + gap_us > split_ts:",
        "    if False:",
    ),
    (
        "model exactly a gap before the split refused",
        SQ,
        "    if last + gap_us > split_ts:",
        "    if last + gap_us >= split_ts:",
    ),
    (
        "model with no last training row scored",
        SQ,
        'last = int(spec.trained.get("last_ts", 2**62))',
        'last = int(spec.trained.get("last_ts", 0))',
    ),
    (
        "model with no training cut scored",
        SQ,
        'until = int(spec.trained.get("until_ts", 2**62))',
        'until = int(spec.trained.get("until_ts", 0))',
    ),
    (
        "rows with other feature names scored",
        SQ,
        "    if tuple(names) != spec.names or x.shape[1] != len(spec.names):",
        "    if x.shape[1] != len(spec.names):",
    ),
    (
        "rows with another feature count scored",
        SQ,
        "    if tuple(names) != spec.names or x.shape[1] != len(spec.names):",
        "    if tuple(names) != spec.names:",
    ),
    (
        "rows with another feature config scored",
        SQ,
        "    if not same_features(features, spec.features):",
        "    if False:",
    ),
    (
        "feature configs compared by their horizons only",
        SQ,
        "    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)",
        '    return list(a["horizons_us"]) == list(b["horizons_us"])',
    ),
    (
        "evaluation labels not checked against the model's horizons",
        SQ,
        "    if y.shape[1] != len(spec.horizons_us):",
        "    if False:",
    ),
    (
        "sequence fit takes rows out of time order",
        SQ,
        "    _in_time_order(ts)\n    horizon = max(horizons)",
        "    horizon = max(horizons)",
    ),
    (
        "sequence evaluation takes rows out of time order",
        SQ,
        "    _in_time_order(ts)\n    need_gap(gap_us, spec.features, spec.window)",
        "    need_gap(gap_us, spec.features, spec.window)",
    ),
    ("window shorter than the kernel not refused", SQ, "    if c.window < c.kernel:", "    if False:"),
    (
        "feature columns not checked against the names",
        SQ,
        "    if x.shape[1] != len(names):",
        "    if False:",
    ),
    (
        "evaluation with nothing to score returns quietly",
        SQ,
        '    if not tr.any() or len(ends) == 0:\n        raise ValueError(f"nothing to score',
        '    if False:\n        raise ValueError(f"nothing to score',
    ),
    (
        "comparison ridge penalty fixed at 1",
        SQ,
        "w, b = ridge_fit(st(x[tr]), y[tr, j], lam)",
        "w, b = ridge_fit(st(x[tr]), y[tr, j], 1.0)",
    ),
    (
        "comparison ridge penalty chosen on every row",
        SQ,
        "lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], gap_us)",
        "lam, folds = choose_lambda(x, y[:, j], ts, gap_us)",
    ),
    (
        "comparison ridge penalty chosen on the first label",
        SQ,
        "lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], gap_us)",
        "lam, folds = choose_lambda(x[tr], y[tr, 0], ts[tr], gap_us)",
    ),
    (
        "comparison ridge penalty folds not purged",
        SQ,
        "lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], gap_us)",
        "lam, folds = choose_lambda(x[tr], y[tr, j], ts[tr], 0)",
    ),
    (
        "eval-seq reads --split-unix in ms",
        CL,
        '        int(args.split_unix * 1e6),\n        int(args.gap_s * 1e6),\n        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
        '        int(args.split_unix * 1e3),\n        int(args.gap_s * 1e6),\n        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
    ),
    (
        "eval-seq ignores --gap-s",
        CL,
        '        int(args.split_unix * 1e6),\n        int(args.gap_s * 1e6),\n        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
        '        int(args.split_unix * 1e6),\n        int(130 * 1e6),\n        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
    ),
    (
        "eval-seq names the columns in another order",
        CL,
        '        tuple(str(n) for n in d["x_names"]),\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
        '        tuple(str(n) for n in d["x_names"])[::-1],\n        json.loads(str(d["cfg"])),\n        int(args.block_s * 1e6),',
    ),
    # ---- scorer: L2 models against L3 truth, component by component ----
    (
        "L3 comparison against the agent itself",
        SC,
        'return {"ref": ref, **twin_metrics(sessions, pair, name, ref, idx)}',
        'return {"ref": ref, **twin_metrics(sessions, pair, name, name, idx)}',
    ),
    (
        "L3 comparison's reference is the other strategy",
        SC,
        'ref = f"{name.split(\'/\', 1)[0]}/{L3}"\n    return {"ref"',
        'ref = ("as" if name.startswith("naive") else "naive") + f"/{L3}"\n    return {"ref"',
    ),
    (
        "spread delta reads the 1 s markout",
        SC,
        '"spread_bps_delta": d(sp, bsp),',
        '"spread_bps_delta": d(a1, ba1),',
    ),
    (
        "1 s delta reads the 10 s markout",
        SC,
        '"adverse_1s_bps_delta": d(a1, ba1),',
        '"adverse_1s_bps_delta": d(a10, ba10),',
    ),
    (
        "10 s delta reads the 60 s markout",
        SC,
        '"adverse_10s_bps_delta": d(a10, ba10),',
        '"adverse_10s_bps_delta": d(a60, ba60),',
    ),
    (
        "60 s delta reads the 10 s markout",
        SC,
        '"adverse_60s_bps_delta": d(a60, ba60),',
        '"adverse_60s_bps_delta": d(a10, ba10),',
    ),
    (
        "inventory delta reads the spread",
        SC,
        '"inventory_bps_delta": d(inv, binv),',
        '"inventory_bps_delta": d(sp, bsp),',
    ),
    (
        "P&L delta reads inventory",
        SC,
        '"pnl_prefee_bps_delta": d(pnl, bpnl),',
        '"pnl_prefee_bps_delta": d(inv, binv),',
    ),
    (
        "component delta in bps of the reference's notional",
        SC,
        "        return 1e4 * (x / n - bx / bn) if ok else None",
        "        return 1e4 * (x - bx) / bn if ok else None",
    ),
    (
        "component delta sign swapped",
        SC,
        "        return 1e4 * (x / n - bx / bn) if ok else None",
        "        return 1e4 * (bx / bn - x / n) if ok else None",
    ),
    ("component delta with no traded notional", SC, "    ok = n > 0 and bn > 0\n", "    ok = bn > 0\n"),
    (
        "twin sums read the 10 s markout as 1 s",
        SC,
        '        float(adv["1"]),\n        float(adv["10"]),',
        '        float(adv["10"]),\n        float(adv["10"]),',
    ),
    (
        "twin sums read the 60 s markout as 10 s",
        SC,
        '        float(adv["10"]),\n        float(adv["60"]),',
        '        float(adv["60"]),\n        float(adv["60"]),',
    ),
    (
        "twin intervals for the first key only",
        SC,
        '    out["ci95"] = {k: _interval(vals[k], len(idx)) if idx else (None, None) for k in DELTA_KEYS}',
        '    out["ci95"] = {k: _interval(vals[DELTA_KEYS[0]], len(idx)) if idx else (None, None) for k in DELTA_KEYS}',
    ),
    (
        "P&L gap over the model's notional",
        SC,
        '"pnl_gap_bps": _bps(pnl - bpnl, bn),',
        '"pnl_gap_bps": _bps(pnl - bpnl, n),',
    ),
    (
        "bootstrap reads a session's L3 twin as the agent",
        SC,
        "        a = s.agents.get(pair, {}).get(name)\n        if a is None:\n            rows.append((0.0,) * len(_FIELDS))",
        "        a = s.agents.get(pair, {}).get(f\"{name.split('/', 1)[0]}/l3\")\n        if a is None:\n            rows.append((0.0,) * len(_FIELDS))",
    ),
    # ---- verifier 2's hand mutants of PR 5 (the scorer's twin comparison) ----
    (
        "component delta uses the model's notional for both",
        SC,
        "return 1e4 * (x / n - bx / bn) if ok else None",
        "return 1e4 * (x / n - bx / n) if ok else None",
    ),
    ("component delta with either notional", SC, "ok = n > 0 and bn > 0\n", "ok = n > 0 or bn > 0\n"),
    (
        "twin sums swap the 1 s and 10 s markouts",
        SC,
        '        float(adv["1"]),\n        float(adv["10"]),\n',
        '        float(adv["10"]),\n        float(adv["1"]),\n',
    ),
    (
        "twin comparison keeps sessions with one agent",
        SC,
        "        if a is None or b is None:\n            rows.append((0.0,) * (2 * _TWIN_SUMS))",
        "        if a is None and b is None:\n            rows.append((0.0,) * (2 * _TWIN_SUMS))",
    ),
    (
        "twin comparison counts every session as paired",
        SC,
        "            continue\n        both += 1\n",
        "            both += 1\n            continue\n        both += 1\n",
    ),
    ("spread delta sign swapped", SC, '"spread_bps_delta": d(sp, bsp),', '"spread_bps_delta": d(bsp, sp),'),
    (
        "inventory delta reads P&L",
        SC,
        '"inventory_bps_delta": d(inv, binv),',
        '"inventory_bps_delta": d(pnl, binv),',
    ),
    (
        "L3 agents compared with themselves",
        SC,
        '            if not name.endswith(f"/{L3}"):\n                m["vs_l3"]',
        '            if True:\n                m["vs_l3"]',
    ),
    (
        "base compared with itself",
        SC,
        '    return {"base": base, **twin_metrics(sessions, pair, name, base, idx)}',
        '    return {"base": base, **twin_metrics(sessions, pair, base, base, idx)}',
    ),
    (
        "fill ratio 0 when the reference never traded",
        SC,
        '"fill_ratio": n / bn if bn > 0 else None,',
        '"fill_ratio": n / bn if bn > 0 else 0.0,',
    ),
    (
        "per-fill delta reads the 10 s markout",
        SC,
        '"adverse_60s_usd_per_fill_delta": a60 / f - ba60 / bf',
        '"adverse_60s_usd_per_fill_delta": a10 / f - ba10 / bf',
    ),
    (
        "replicate with no paired session counted as 0",
        SC,
        '            if v is not None:\n                vals[k].append(v)\n    out["ci95"] = {k: _interval(vals[k], len(idx)) if idx else (None, None) for k in DELTA_KEYS}',
        '            if v is not None or True:\n                vals[k].append(v if v is not None else 0.0)\n    out["ci95"] = {k: _interval(vals[k], len(idx)) if idx else (None, None) for k in DELTA_KEYS}',
    ),
]


def main() -> int:
    root = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    with tempfile.TemporaryDirectory(prefix="mm-mutants-") as tmp:
        work = Path(tmp) / "repo"
        work.mkdir()
        archive = Path(tmp) / "head.tar"
        subprocess.run(["git", "archive", "-o", str(archive), "HEAD"], cwd=root, check=True)
        with tarfile.open(archive) as tf:
            tf.extractall(work, filter="data")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        survivors = []
        # arguments: run only the mutants of source files whose path contains one of them
        # (for working on one module; the claim in the README is the whole list)
        # (for working on one module; the claim in the README is the whole list). An argument
        # K/N keeps every N-th of those, starting at the K-th: parts for runners with a time limit.
        args = sys.argv[1:]
        slices = [a for a in args if re.fullmatch(r"\d+/\d+", a)]
        only = [a for a in args if a not in slices]
        chosen = [m for m in MUTANTS if not only or any(o in m[1] for o in only)]
        for sl in slices:
            k, n = (int(v) for v in sl.split("/"))
            if not 1 <= k <= n:
                raise SystemExit(f"bad part {sl}")
            chosen = chosen[k - 1 :: n]
        for name, rel, old, new in chosen:
            path = work / rel
            pristine = path.read_text()
            if pristine.count(old) != 1:
                print(f"ERROR  {name}: snippet occurs {pristine.count(old)} times", flush=True)
                survivors.append(name)
                continue
            path.write_text(pristine.replace(old, new))
            try:
                p = subprocess.run(
                    [
                        "timeout",
                        "300",
                        "uv",
                        "run",
                        "--frozen",
                        "--group",
                        "train",  # without PyTorch the sequence model's tests skip and its mutants survive
                        "python",
                        "-B",
                        "-m",
                        "pytest",
                        "-x",
                        "-q",
                        "-p",
                        "no:cacheprovider",
                        "--basetemp",
                        str(Path(tmp) / "bt"),
                    ],
                    cwd=work,
                    env=env,
                    capture_output=True,
                    text=True,
                )
            finally:
                path.write_text(pristine)
            last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
            if re.search(r"\b\d+ skipped\b", last):  # a skipped test file would hide its mutants
                print(f"ERROR  {name}: tests were skipped", flush=True)
                survivors.append(name)
                continue
            # a kill by a fixture that raises shows as "ERROR tests/...", not "FAILED"
            failed = [
                ln.split(" - ")[0]
                for ln in p.stdout.splitlines()
                if ln.startswith(("FAILED", "ERROR tests/"))
            ]
            if p.returncode == 0:
                survivors.append(name)
                print(f"SURVIVED  {name}", flush=True)
            else:
                print(f"killed    {name}  ({failed[0] if failed else 'rc=' + str(p.returncode)})", flush=True)
        part = "" if len(chosen) == len(MUTANTS) else f" (subset of {len(MUTANTS)}: {' '.join(args)})"
        print(f"killed {len(chosen) - len(survivors)} of {len(chosen)}{part}")
        return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
