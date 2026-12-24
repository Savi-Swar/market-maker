"""Paper market maker on Bitstamp's public order-level feed, with exact queue simulation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from market_maker.config import Config
from market_maker.recorder import RecordWriter, now_us, read_records
from market_maker.score import coverage, file_identity, grade, load_report, score, select
from market_maker.session import Session


def _summary(final: dict[str, object]) -> str:
    """One line per agent: fills and pre-fee P&L. Aggregates only (safe for public logs)."""
    lines = []
    pairs = final["pairs"]
    assert isinstance(pairs, dict)
    for pair, rep in pairs.items():
        for name, a in rep["agents"].items():
            if "fills" not in a:
                continue
            lines.append(
                f"{pair} {name:<22} fills={a['fills']:>6} notional=${a['notional_usd']:>12,.0f}"
                f" prefee=${a['pnl_prefee_usd']:>9.2f} spread=${a['spread_usd']:>9.2f}"
                f" adverse60=${a['adverse_usd']['60']:>9.2f} inv=${a['inventory_usd']:>9.2f}"
                f" identity={'ok' if a['identity_ok'] else 'FAIL'}"
            )
    return "\n".join(lines)


def cmd_live(args: argparse.Namespace) -> int:
    from market_maker.live import run_live

    cfg = Config(pairs=tuple(args.pairs), round_s=args.round_s)
    sess = Session(cfg, args.out, meta={"mode": "live", "minutes": args.minutes})
    writer = RecordWriter(args.record) if args.record else None

    def on_record(rec: dict[str, object]) -> None:
        if writer is not None:
            writer.write(rec)
        sess.feed_record(rec)

    stop = now_us() + int(args.minutes * 60e6)
    reason = "error"  # what the file says if the client raises: not a session that ran its length
    try:
        stats = asyncio.run(run_live(list(cfg.pairs), on_record, stop, check_s=args.check_s))
        print(json.dumps({"client": stats}))
        reason = "end"
    except KeyboardInterrupt:
        reason = "interrupted"
    finally:
        if writer is not None:
            writer.close()
        final = sess.close(reason)
    print(_summary(final))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    cfg = Config(pairs=tuple(args.pairs), round_s=args.round_s)
    sess = Session(cfg, args.out, meta={"mode": "replay", "source": Path(args.path).name})
    for rec in read_records(args.path):
        sess.feed_record(rec)
    final = sess.close()
    print(_summary(final))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Exit status: 0 when sessions were scored (a failed band is a result, not an error;
    it is in the output and on stderr), 2 when no session was selected."""
    loaded, counts = load_report(args.paths)
    sessions = select(
        loaded,
        commit=args.commit,
        since_unix=args.since_unix,
        until_unix=args.until_unix,
        min_hours=args.min_hours,
        mode=None if args.mode == "any" else args.mode,
    )
    if not sessions:
        print(f"no session selected ({counts['files']} files given)", file=sys.stderr)
        return 2
    out = score(sessions, reps=args.reps)
    window = args.since_unix is not None and args.until_unix is not None
    out["selection"] = {
        "commit": args.commit,
        "since_unix": args.since_unix,
        "until_unix": args.until_unix,
        "min_hours": args.min_hours,
        "mode": args.mode,
        "reps": args.reps,
        **counts,
        "not_selected": len(loaded) - len(sessions),
        "coverage_frac": coverage(sessions, args.since_unix, args.until_unix) if window else None,
    }
    if args.bands:
        bands = json.loads(Path(args.bands).read_text())
        g = grade(out, bands)
        g["bands"] = {**file_identity(args.bands), "version": bands.get("version")}
        out["grade"] = g
        print(f"graded: {g['passed']} pass, {g['failed']} fail, {g['no_data']} no data", file=sys.stderr)
    text = json.dumps(out, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    print(f"scored {out['sessions']} sessions, {out['hours']:.1f} h", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="market-maker", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    live = sub.add_parser("live", help="run paper agents on the live public feed")
    live.add_argument("--minutes", type=float, default=60.0)
    live.add_argument("--out", required=True, help="aggregate JSONL output")
    live.add_argument("--record", default=None, help="also record raw lines (local only, .zst)")
    live.add_argument("--pairs", nargs="+", default=list(Config().pairs))
    live.add_argument("--check-s", type=float, default=900.0)
    live.add_argument("--round-s", type=int, default=Config().round_s)
    live.set_defaults(fn=cmd_live)
    rep = sub.add_parser("replay", help="run paper agents over a local recording")
    rep.add_argument("path")
    rep.add_argument("--out", default=None)
    rep.add_argument("--pairs", nargs="+", default=list(Config().pairs))
    rep.add_argument("--round-s", type=int, default=Config().round_s)
    rep.set_defaults(fn=cmd_replay)
    sc = sub.add_parser("score", help="pool session aggregate files into metrics with bootstrap CIs")
    sc.add_argument("paths", nargs="+")
    sc.add_argument("--commit", default=None, help="only sessions run at this commit")
    sc.add_argument("--since-unix", type=float, default=None)
    sc.add_argument("--until-unix", type=float, default=None)
    sc.add_argument("--min-hours", type=float, default=0.0)
    sc.add_argument(
        "--mode",
        choices=("live", "replay", "any"),
        default="live",
        help="score sessions of this kind only (default: live; a replay is not a session of the test)",
    )
    sc.add_argument("--reps", type=int, default=2000)
    sc.add_argument("--out", default=None)
    sc.add_argument("--bands", default=None, help="frozen bands JSON to grade against")
    sc.set_defaults(fn=cmd_score)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
