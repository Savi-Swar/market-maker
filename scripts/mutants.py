"""Hand-mutant sweep over the fill rules: break each rule in a scratch copy of HEAD and check
that the test suite fails. Usage: ``uv run python -B scripts/mutants.py [--keep]``.

Each mutant replaces one exact snippet (it must occur once). The copy is made with
``git archive HEAD``, so uncommitted changes are not mutated. Prints one line per mutant and
exits 1 if any mutant survives.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

Q = "src/market_maker/queue.py"
E = "src/market_maker/engine.py"
SE = "src/market_maker/session.py"
C = "src/market_maker/config.py"
W = "src/market_maker/bitstamp.py"
SQR = "src/market_maker/stream.py"
EV = "src/market_maker/events.py"
BK = "src/market_maker/book.py"
LV = "src/market_maker/live.py"
SC = "src/market_maker/score.py"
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
        "if not isinstance(eid, str):\n            return False",
        "if not isinstance(eid, str) or not isinstance(pre, str):\n            return False",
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
        "scorer: gap over the sessions that ran both",
        SC,
        "both = [s for s in sessions if name in s.agents.get(pair, {}) and ref in s.agents.get(pair, {})]",
        "both = list(sessions)",
    ),
    (
        "scorer: fill ratio is model over L3",
        SC,
        '"fill_ratio": None if n_ref <= 0 else n_m / n_ref,',
        '"fill_ratio": None if n_ref <= 0 else n_ref / max(n_m, 1e-9),',
    ),
    (
        "scorer: P&L gap sign",
        SC,
        '"pnl_gap_bps": _bps(p_m - p_ref, n_ref),',
        '"pnl_gap_bps": _bps(p_ref - p_m, n_ref),',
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
    ("scorer: a killed session is not complete", SC, 'complete = kind == "final"', "complete = True"),
    ("scorer: hours from the wall clock", SC, 'get("wall_s", 0.0)) / 3600.0', 'get("wall_s", 0.0)) / 60.0'),
    (
        "scorer: interval is the 2.5th to 97.5th percentile",
        SC,
        "return (vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))])",
        "return (vals[0], vals[-1])",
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
        "grader: identity needs at least one session",
        SC,
        'ok: bool | None = bool(val) and out.get("sessions", 0) > 0',
        "ok: bool | None = bool(val)",
    ),
    (
        "grader: identity reads every agent",
        SC,
        'val = all(a.get("identity_ok", False) for p in',
        'val = any(a.get("identity_ok", False) for p in',
    ),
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
        only = sys.argv[1:]
        chosen = [m for m in MUTANTS if not only or any(o in m[1] for o in only)]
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
            failed = [ln.split(" - ")[0] for ln in p.stdout.splitlines() if ln.startswith("FAILED")]
            if p.returncode == 0:
                survivors.append(name)
                print(f"SURVIVED  {name}", flush=True)
            else:
                print(f"killed    {name}  ({failed[0] if failed else 'rc=' + str(p.returncode)})", flush=True)
        part = "" if len(chosen) == len(MUTANTS) else f" (subset of {len(MUTANTS)}: {' '.join(only)})"
        print(f"killed {len(chosen) - len(survivors)} of {len(chosen)}{part}")
        return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
