"""Paper market maker on Bitstamp's public order-level feed, with exact queue simulation."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from market_maker.config import Config, variants_config
from market_maker.recorder import RecordWriter, now_us, read_records
from market_maker.score import coverage, file_identity, grade, load_report, read_pinned, score, select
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
    """``--variants``: the phase 2 variants' agents only (``variants_config``). ``--from-us``:
    no agent places an order before that exchange time (the book and the estimators run from
    the start of the recording). ``--until-us``: stop at the first record that arrived at or
    after it. Both are written to the header."""
    meta: dict[str, object] = {"mode": "replay", "source": Path(args.path).name}
    if args.linear_model and not args.variants:
        print("refused: --linear-model is read only with --variants", file=sys.stderr)
        return 2
    if args.variants:
        try:
            models = dict(kv.split("=", 1) for kv in args.linear_model)
            cfg = variants_config(tuple(args.pairs), args.round_s, models)
        except ValueError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        meta["linear_models_sha256"] = {
            p: hashlib.sha256(Path(f).read_bytes()).hexdigest() for p, f in sorted(cfg.linear_models.items())
        }
    else:
        cfg = Config(pairs=tuple(args.pairs), round_s=args.round_s)
    if args.from_us is not None:
        meta["from_us"] = args.from_us
    if args.until_us is not None:
        meta["until_us"] = args.until_us
    sess = Session(cfg, args.out, meta=meta)
    for eng in sess.engines.values():
        eng.quote_from = args.from_us or 0
    for rec in read_records(args.path):
        if args.until_us is not None and int(rec["r"]) >= args.until_us:
            break
        sess.feed_record(rec)
    final = sess.close()
    print(_summary(final))
    return 0


def tag_commit(tag: str) -> str:
    """The commit a tag of this checkout points at; refused if there is no such tag."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        raise ValueError(f"no tag {tag} in this checkout") from None


def cmd_score_variants(args: argparse.Namespace) -> int:
    """Phase 2 variants: block bootstrap and Holm over replay files (aggregates only)."""
    from market_maker.variants import BLOCK_ROUNDS, HELD_OUT, TAG, score_variants

    commit, window = args.commit, tuple(args.window) if args.window else None
    try:
        if args.held_out:
            # the one scored run: nothing is the caller's to choose
            if args.part or commit is not None or window is not None:
                raise ValueError("--held-out takes no --part, --commit or --window")
            commit, window = tag_commit(TAG), HELD_OUT
        out = score_variants(
            args.paths,
            reps=args.reps,
            block_rounds=BLOCK_ROUNDS,
            part_of=tuple(args.part) if args.part else None,
            commit=commit,
            window=window,
            block_s=args.block_s,
            held_out=args.held_out,
        )
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Exit status: 0 when sessions were scored (a failed band is a result, not an error;
    it is in the output and on stderr), 2 when no session was selected or the bands file is not
    its pinned version (``--draft-bands`` grades an unpinned file and says so in the output)."""
    bands_raw, pinned = None, None
    if args.bands:
        try:
            if args.draft_bands:
                bands_raw = Path(args.bands).read_bytes()
            else:
                bands_raw, pinned = read_pinned(args.bands)
        except ValueError as e:
            print(f"refused to grade: {e}", file=sys.stderr)
            return 2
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
    if args.bands and bands_raw is not None:
        bands = json.loads(bands_raw)
        g = grade(out, bands)
        g["bands"] = {**file_identity(args.bands), "version": bands.get("version"), "pinned": pinned}
        out["grade"] = g
        print(f"graded: {g['passed']} pass, {g['failed']} fail, {g['no_data']} no data", file=sys.stderr)
    text = json.dumps(out, indent=1, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    else:
        print(text)
    print(f"scored {out['sessions']} sessions, {out['hours']:.1f} h", file=sys.stderr)
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    """Phase 2 rows from a local recording; the output is market data and stays local."""
    import numpy as np

    from market_maker.features import FeatureConfig, feature_names, label_names, rows_from_records
    from market_maker.ml import to_arrays

    cfg = FeatureConfig(sample_us=int(args.sample_ms * 1000))
    rows, stats = rows_from_records(read_records(args.path), args.pairs, cfg)
    for p in args.pairs:
        x, y, ts, seg = to_arrays(rows[p])
        out = Path(args.out_dir) / f"{p}.npz"
        np.savez_compressed(
            out,
            x=x,
            y=y,
            ts=ts,
            seg=seg,
            x_names=feature_names(cfg),
            y_names=label_names(cfg),
            cfg=json.dumps(dataclasses.asdict(cfg)),
        )
        print(f"{p}: {len(ts)} rows, {x.shape[1]} features, stats {stats[p]} -> {out.name}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    import numpy as np

    from market_maker.ml import evaluate, require_gap

    d = np.load(args.path)
    ts = d["ts"]
    split = int(args.split_unix * 1e6) if args.split_unix else int(np.quantile(ts, args.split_frac))
    gap = int(args.gap_s * 1e6)
    require_gap(gap, json.loads(str(d["cfg"])))
    out = evaluate(
        d["x"], d["y"], ts, split, gap, [str(n) for n in d["y_names"]], int(args.block_s * 1e6), args.reps
    )
    print(json.dumps(out, indent=1))
    return 0


def cmd_fit_linear(args: argparse.Namespace) -> int:
    """Fit the linear fair-value model on the development window and save its parameters."""
    import numpy as np

    from market_maker.fairvalue import LinearSpec
    from market_maker.ml import fit_linear, require_gap

    d = np.load(args.path)
    cfg = json.loads(str(d["cfg"]))
    horizon_us = int(args.horizon_s * 1e6)
    j = [int(h) for h in cfg["horizons_us"]].index(horizon_us)
    gap = int(args.gap_s * 1e6)
    require_gap(gap, cfg)
    fit = fit_linear(d["x"], d["y"][:, j], d["ts"], int(args.until_unix * 1e6), gap, horizon_us)
    spec = LinearSpec(
        tuple(str(n) for n in d["x_names"]),
        tuple(fit["mean"]),
        tuple(fit["scale"]),
        tuple(fit["weights"]),
        fit["intercept"],
        horizon_us,
        cfg,
        fit["trained"],
    )
    spec.save(args.out)
    print(json.dumps({"out": args.out, "horizon_s": args.horizon_s, **fit["trained"]}, indent=1))
    return 0


GAP_HELP = "purge gap: at least the longest horizon + the longest feature window + the model's own window"


def cmd_fit_seq(args: argparse.Namespace) -> int:
    """Train the sequence model on the development window (needs the `train` group)."""
    import numpy as np

    from market_maker.seqmodel import SeqConfig, fit_seq

    d = np.load(args.path)
    cfg = SeqConfig(window=args.window, epochs=args.epochs, max_train=args.max_train, threads=args.threads)
    spec = fit_seq(
        d["x"],
        d["y"],
        d["ts"],
        d["seg"],
        int(args.until_unix * 1e6),
        int(args.gap_s * 1e6),
        tuple(str(n) for n in d["x_names"]),
        json.loads(str(d["cfg"])),
        cfg,
    )
    spec.save(args.out)
    print(json.dumps({"out": args.out, **spec.trained}, indent=1))
    return 0


def cmd_eval_seq(args: argparse.Namespace) -> int:
    """Score a trained sequence model after a time split, beside a ridge on the same rows."""
    import numpy as np

    from market_maker.seqmodel import SeqSpec, evaluate_seq

    d = np.load(args.path)
    out = evaluate_seq(
        SeqSpec.load(args.model),
        d["x"],
        d["y"],
        d["ts"],
        d["seg"],
        int(args.split_unix * 1e6),
        int(args.gap_s * 1e6),
        tuple(str(n) for n in d["x_names"]),
        json.loads(str(d["cfg"])),
        int(args.block_s * 1e6),
        args.reps,
    )
    print(json.dumps(out, indent=1))
    return 0


def cmd_record(args: argparse.Namespace) -> int:
    """Phase 2 raw recording into the local store, under the AC / lid / disk guards."""
    import signal

    from market_maker.live import run_live
    from market_maker.store import GB, GIB, Limits, Store, record

    store = Store(
        Path(args.dir),
        Limits(int(args.cap_gb * GB), int(args.min_free_gib * GIB), args.allow_unknown_power),
    )
    quit_flag = {"set": False}

    async def go() -> dict[str, int]:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda: quit_flag.update(set=True))
        return await record(
            store,
            list(args.pairs),
            now_us() + int(args.days * 86400e6),
            run_live,
            check_s=args.check_s,
            rotate_s=args.rotate_min * 60,
            should_quit=lambda: quit_flag["set"],
        )

    pid_path = store.root / "recorder.pid"
    if pid_path.exists():
        try:
            os.kill(int(pid_path.read_text().strip()), 0)
        except (OSError, ValueError):
            pass  # stale file from a recorder that is gone
        else:
            print(f"a recorder is already running on this store (pid file {pid_path})", file=sys.stderr)
            return 2
    pid_path.write_text(f"{os.getpid()}\n")
    print(
        f"store {store.root}: {store.used_bytes() / GB:.2f} GB used, blocked now: {store.blocked()}",
        flush=True,
    )
    try:
        totals = asyncio.run(go())
    finally:
        pid_path.unlink(missing_ok=True)
    print(json.dumps({"totals": totals}), flush=True)
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    from market_maker.store import Store, coverage_summary

    store = Store(Path(args.dir))
    out = coverage_summary(list(store.coverage_lines()))
    out["store_bytes"] = store.used_bytes()
    print(json.dumps(out, indent=1))
    return 0


def cmd_grade_offline(args: argparse.Namespace) -> int:
    """Grade phase 2's offline outputs (NAME=FILE) against a bands file. Exit 0 when graded (a
    failed band is in the output), 2 when the bands file is not its pinned version or an input
    is missing or named twice (``--draft-bands`` grades an unpinned file and says so)."""
    from market_maker.offline import grade_offline
    from market_maker.score import file_identity, read_pinned

    try:
        bands_raw, pinned = (
            (Path(args.bands).read_bytes(), None) if args.draft_bands else read_pinned(args.bands)
        )
        sources: dict[str, object] = {}
        inputs = []
        for item in args.outputs:
            name, sep, path = item.partition("=")
            if not sep or not name or not path:
                raise ValueError(f"{item!r} is not NAME=FILE")
            if name in sources:
                raise ValueError(f"{name!r} is named twice")
            sources[name] = json.loads(Path(path).read_bytes())
            inputs.append({"name": name, **file_identity(path)})
    except (ValueError, OSError) as e:
        print(f"refused to grade: {e}", file=sys.stderr)
        return 2
    bands = json.loads(bands_raw)
    g = grade_offline(sources, bands)
    g["bands"] = {**file_identity(args.bands), "version": bands.get("version"), "pinned": pinned}
    out = {"inputs": inputs, "grade": g}
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


def cmd_select_rows(args: argparse.Namespace) -> int:
    """Keep the rows of feature files whose time is in the given ranges (output stays local)."""
    import numpy as np

    from market_maker.offline import select_rows

    files = [dict(np.load(p)) for p in args.inputs]
    out = select_rows(files, [(int(a), int(b)) for a, b in args.keep_us])
    np.savez_compressed(args.out, **out)
    print(
        json.dumps({"out": args.out, "keep_us": args.keep_us, "inputs": args.inputs, "rows": len(out["ts"])})
    )
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    """Hard-link the spans of a store that started in the given ranges into a new store."""
    from market_maker.store import snapshot

    out = snapshot(Path(args.src), Path(args.out), [(int(a), int(b)) for a, b in args.range_us])
    print(json.dumps({"out": args.out, "ranges_us": args.range_us, **out}, indent=1))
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
    rep.add_argument("--variants", action="store_true", help="phase 2 variants: as/l3 and its variants only")
    rep.add_argument("--linear-model", action="append", default=[], metavar="PAIR=FILE")
    rep.add_argument("--from-us", type=int, default=None, help="no orders before this exchange time")
    rep.add_argument("--until-us", type=int, default=None, help="stop at the first record at or after it")
    rep.set_defaults(fn=cmd_replay)

    sv = sub.add_parser("score-variants", help="phase 2 variants: block bootstrap + Holm over replay files")
    sv.add_argument("paths", nargs="+")
    sv.add_argument("--reps", type=int, default=10_000)
    sv.add_argument("--part", type=int, nargs=2, default=None, metavar=("K", "N"), help="K-th of N parts")
    sv.add_argument(
        "--held-out",
        action="store_true",
        help="the scored run: the pin tag's commit, the held-out window, every setting as frozen",
    )
    sv.add_argument("--commit", default=None, help="refuse a file that was not run at this commit")
    sv.add_argument(
        "--window",
        type=int,
        nargs=2,
        default=None,
        metavar=("FROM_US", "UNTIL_US"),
        help="refuse a file not replayed with exactly this window",
    )
    sv.add_argument(
        "--block-s", type=int, default=3600, help="refuse replays whose six rounds are not this long"
    )
    sv.add_argument("--out", default=None)
    sv.set_defaults(fn=cmd_score_variants)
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
    sc.add_argument(
        "--bands",
        default=None,
        help="frozen bands JSON to grade against; refused unless it is its pinned version in the manifest beside it",
    )
    sc.add_argument(
        "--draft-bands",
        action="store_true",
        help="grade an unpinned bands file (drafting only; the output says pinned: null)",
    )
    sc.set_defaults(fn=cmd_score)
    fe = sub.add_parser("features", help="phase 2: feature/label rows from a local recording (local only)")
    fe.add_argument("path")
    fe.add_argument("--out-dir", required=True)
    fe.add_argument("--pairs", nargs="+", default=list(Config().pairs))
    fe.add_argument("--sample-ms", type=float, default=200.0)
    fe.set_defaults(fn=cmd_features)
    bl = sub.add_parser("baseline", help="phase 2: ridge + logistic baselines on a time split")
    bl.add_argument("path", help=".npz from `features`")
    bl.add_argument("--split-unix", type=float, default=None, help="test starts here (default: --split-frac)")
    bl.add_argument("--split-frac", type=float, default=0.7)
    bl.add_argument("--gap-s", type=float, default=120.0, help="longest horizon + longest window")
    bl.add_argument("--block-s", type=float, default=3600.0)
    bl.add_argument("--reps", type=int, default=1000)
    bl.set_defaults(fn=cmd_baseline)
    fl = sub.add_parser("fit-linear", help="phase 2: fit the linear fair value on the development window")
    fl.add_argument("path", help=".npz from `features`")
    fl.add_argument("--out", required=True, help="model parameters (JSON; no market data)")
    fl.add_argument(
        "--until-unix",
        type=float,
        required=True,
        help="development window ends here: rows whose label is read by then",
    )
    fl.add_argument("--horizon-s", type=float, default=10.0)
    fl.add_argument("--gap-s", type=float, default=120.0)
    fl.set_defaults(fn=cmd_fit_linear)
    fs = sub.add_parser("fit-seq", help="phase 2: train the sequence model (uv sync --group train)")
    fs.add_argument("path", help=".npz from `features`")
    fs.add_argument("--out", required=True, help="model weights (JSON; no market data)")
    fs.add_argument(
        "--until-unix",
        type=float,
        required=True,
        help="development window ends here: rows whose labels are read by then",
    )
    fs.add_argument("--gap-s", type=float, default=130.0, help=GAP_HELP)
    fs.add_argument("--window", type=int, default=50)
    fs.add_argument("--epochs", type=int, default=8)
    fs.add_argument("--max-train", type=int, default=400_000)
    fs.add_argument("--threads", type=int, default=0)
    fs.set_defaults(fn=cmd_fit_seq)
    es = sub.add_parser("eval-seq", help="phase 2: score a sequence model after a time split")
    es.add_argument("path", help=".npz from `features`")
    es.add_argument("--model", required=True)
    es.add_argument("--split-unix", type=float, required=True)
    es.add_argument("--gap-s", type=float, default=130.0, help=GAP_HELP)
    es.add_argument("--block-s", type=float, default=3600.0)
    es.add_argument("--reps", type=int, default=1000)
    es.set_defaults(fn=cmd_eval_seq)
    rc = sub.add_parser("record", help="phase 2: record raw lines into the local store (guarded)")
    rc.add_argument("--dir", default="~/Projects/.mm-data", help="outside every git repository")
    rc.add_argument("--days", type=float, default=35.0)
    rc.add_argument("--pairs", nargs="+", default=list(Config().pairs))
    rc.add_argument("--cap-gb", type=float, default=15.0)
    rc.add_argument("--min-free-gib", type=float, default=20.0)
    rc.add_argument("--check-s", type=float, default=900.0)
    rc.add_argument("--rotate-min", type=float, default=60.0)
    rc.add_argument("--allow-unknown-power", action="store_true", help="hosts without pmset")
    rc.set_defaults(fn=cmd_record)
    cv = sub.add_parser("coverage", help="phase 2: hours recorded per day, gaps, spans (no market data)")
    cv.add_argument("--dir", default="~/Projects/.mm-data")
    cv.set_defaults(fn=cmd_coverage)
    sn = sub.add_parser("snapshot", help="phase 2: a new store of the spans that started in the ranges")
    sn.add_argument("src", help="store root")
    sn.add_argument("--out", required=True, help="new or empty directory outside git")
    sn.add_argument(
        "--range-us",
        nargs=2,
        type=int,
        action="append",
        required=True,
        metavar=("FROM", "UNTIL"),
        help="span start in [FROM, UNTIL), unix microseconds; repeat for several",
    )
    sn.set_defaults(fn=cmd_snapshot)
    sr = sub.add_parser("select-rows", help="phase 2: keep feature rows whose time is in the ranges")
    sr.add_argument("out", help=".npz to write (market data: keep it local)")
    sr.add_argument("inputs", nargs="+", help=".npz files from `features`, in time order")
    sr.add_argument(
        "--keep-us",
        nargs=2,
        type=int,
        action="append",
        required=True,
        metavar=("FROM", "UNTIL"),
        help="row time in [FROM, UNTIL), unix microseconds; repeat for several",
    )
    sr.set_defaults(fn=cmd_select_rows)
    go = sub.add_parser("grade-offline", help="phase 2: grade eval-seq/baseline outputs against bands")
    go.add_argument("outputs", nargs="+", help="NAME=FILE, the names the bands file's claims use")
    go.add_argument("--bands", required=True)
    go.add_argument("--draft-bands", action="store_true", help="grade a bands file that is not pinned")
    go.add_argument("--out")
    go.set_defaults(fn=cmd_grade_offline)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
