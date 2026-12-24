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


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    """Lines of a recording: plain JSONL, ``.zst`` JSONL, a compact ``.mmz`` file, or a
    directory of them (read in name order, which is time order for the store's layout)."""
    path = Path(path)
    if path.is_dir():
        for p in sorted(x for x in path.rglob("*") if x.is_file() and x.suffix in (".mmz", ".zst", ".jsonl")):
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
