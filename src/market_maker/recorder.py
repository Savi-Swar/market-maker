"""Raw feed recorder and reader (local disk only; raw data never goes in git or artifacts).

One JSON object per line, zstd-compressed, one zstd frame per flush so a file cut off by a
crash still reads up to its last flush:

    {"r": <local receive time, us>, "c": "ws",   "m": "<raw websocket text>"}
    {"r": ..., "c": "rest",  "pair": "btcusd", "m": "<raw REST order_book body>"}  # sync snapshot
    {"r": ..., "c": "check", "pair": "btcusd", "m": "<raw REST order_book body>"}  # book check
    {"r": ..., "c": "gap",   "pair": null,     "m": "<reason>"}
"""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

import zstandard as zstd


def now_us() -> int:
    return time.time_ns() // 1000


class RecordWriter:
    def __init__(self, path: str | Path, flush_every: int = 5000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f: IO[bytes] = open(self.path, "ab")  # noqa: SIM115
        self._z = zstd.ZstdCompressor(level=3).stream_writer(self._f, closefd=False)
        self._n = 0
        self.flush_every = flush_every
        self.count = 0

    def write(self, rec: dict[str, Any]) -> None:
        self._z.write((json.dumps(rec, separators=(",", ":")) + "\n").encode())
        self._n += 1
        self.count += 1
        if self._n >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        self._z.flush(zstd.FLUSH_FRAME)
        self._f.flush()
        self._n = 0

    def close(self) -> None:
        self.flush()
        self._z.close()  # type: ignore[no-untyped-call]
        self._f.close()


def store_closed_files(path: Path) -> list[Path] | None:
    """If ``path`` is a recording store (store.py: ``coverage.jsonl`` beside ``raw/``), its
    ``raw/`` directory or a directory under it: the files under ``path`` that the coverage log
    has on record as closed, in the order they were written. None for any other directory.

    A file with no ``file`` line was never closed (the recorder is still writing it, or was
    killed): a store read leaves it out, as the coverage report does. So is a last line of the
    log with no newline yet: a recorder is in the middle of writing it."""
    path = path.resolve()  # a relative path has no parents to walk up to the store's root
    for root in (path, *path.parents):
        log = root / "coverage.jsonl"
        raw = root / "raw"
        if not log.is_file() or not (path in (root, raw) or raw in path.parents):
            continue
        out = []
        with open(log) as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                o = json.loads(line) if line.strip() else {}
                p = root / str(o.get("path", ""))
                if o.get("kind") == "file" and path in p.parents:
                    out.append(p)
        return out
    return None


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Lines of a recording: plain JSONL, ``.zst`` JSONL, a compact ``.mmz`` file, or a
    directory of them. A store directory (see ``store_closed_files``) reads its closed files
    in the order written; any other directory reads every file in name order. A file named
    directly is read as far as it goes."""
    path = Path(path)
    if path.is_dir():
        files = store_closed_files(path)
        if files is None:
            files = sorted(
                x for x in path.rglob("*") if x.is_file() and x.suffix in (".mmz", ".zst", ".jsonl")
            )
        for p in files:
            yield from read_records(p)
        return
    if path.suffix == ".mmz":
        from market_maker.compact import read_compact

        yield from read_compact(path)
        return
    with open(path, "rb") as f:
        if path.suffix == ".zst":
            reader = zstd.ZstdDecompressor().stream_reader(f, read_across_frames=True)
            text: IO[str] = io.TextIOWrapper(reader, encoding="utf-8")
        else:
            text = io.TextIOWrapper(f, encoding="utf-8")
        for line in text:
            line = line.strip()
            if line:
                yield json.loads(line)
