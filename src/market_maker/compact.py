"""Compact, lossless container for recorder lines (local disk only, never in git).

The plain recorder (recorder.py) writes each line as JSON; a day of BTC + ETH is about 24 GB
of JSON and 1.65 GB after zstd. This container stores the same lines in a tenth of that or
less, and reads back as the same records.

**Lossless by check, not by hope.** Order and trade messages are turned into integer rows
(deltas against the previous message on the same channel, decimal strings as mantissa +
number of decimals, event ids as differences). Before a row is accepted it is decoded again
and compared with the original message as JSON text without whitespace: same keys in the
same order, same values, ints and floats kept apart. A message that does not survive that
round trip, for any reason (a key in another place or written twice included), is stored verbatim instead
(``escapes`` counts them). Every other line (subscription replies, REST snapshots,
book checks, gap markers) is stored verbatim.

Layout: ``MMZ1`` then blocks. Each block is ``u32 length`` + one zstd frame holding up to
``block_records`` records by column. A file cut off mid-block reads up to its last whole
block. Decoding needs the blocks in order from the start of the file (deltas carry over).

What is not kept: the byte-for-byte text of order and trade messages that became rows. Their
keys, key order, values and number types (``1`` vs ``1.0``) are kept; whitespace between
tokens and the spelling of a string or number that JSON can write two ways (``\u00e9`` vs
``é``, ``1.50`` vs ``1.5`` or ``0.00001`` vs ``1e-05`` as a bare number) are not. The number
case is common: about 1% of live messages carry a small bare ``amount`` that reads back in
exponent form (same value; ``amount_str`` is kept as text).
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import zstandard as zstd

MAGIC = b"MMZ1"
SUFFIX = ".mmz"
RAW, ORDER, TRADE = 0, 1, 2
_KINDS = ("ws", "rest", "check", "gap")
_EVENTS = ("order_created", "order_changed", "order_deleted")
N_ORDER, N_TRADE, N_RAW = 18, 11, 3


# ---- integers --------------------------------------------------------------------------------
def _zz(v: int) -> int:
    return v << 1 if v >= 0 else ((-v) << 1) - 1


def _unzz(u: int) -> int:
    return -((u + 1) >> 1) if u & 1 else u >> 1


def _put(buf: bytearray, v: int) -> None:
    while v >= 0x80:
        buf.append((v & 0x7F) | 0x80)
        v >>= 7
    buf.append(v)


def _get(buf: bytes, pos: int) -> tuple[int, int]:
    v = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << shift
        if b < 0x80:
            return v, pos
        shift += 7


# ---- decimal strings and ids -----------------------------------------------------------------
def _dec(s: str) -> tuple[int, int]:
    """ "12.3400" -> (5, 123400): code = decimals + 1 (0 means no decimal point), mantissa.
    Raises ValueError for anything that is not plain digits with at most one point."""
    a, dot, b = s.partition(".")
    if not (a.isascii() and a.isdigit()) or (dot and not (b.isascii() and b.isdigit())):
        raise ValueError(s)
    return (len(b) + 1 if dot else 0), int(a + b)


def _undec(code: int, m: int) -> str:
    if code == 0:
        return str(m)
    nd = code - 1
    digits = str(m).zfill(nd + 1)
    return f"{digits[: len(digits) - nd]}.{digits[len(digits) - nd :]}"


def _uuid(s: str) -> int:
    if len(s) != 36 or s[8] != "-" or s[13] != "-" or s[18] != "-" or s[23] != "-":
        raise ValueError(s)
    return int(s.replace("-", ""), 16)


def _ununiq(v: int) -> str:
    h = f"{v:032x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _num(s: str, as_int: bool) -> int | float:
    return int(float(s)) if as_int else float(s)


class _RepeatedKey(ValueError):
    pass


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object with a key written twice cannot be rebuilt from a dict: say so."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise _RepeatedKey
    return out


def canon(msg: Any) -> str:
    """The message as compact JSON text, keys in the order the message has them."""
    return json.dumps(msg, separators=(",", ":"))


# ---- state shared by writer and reader -------------------------------------------------------
@dataclass(slots=True)
class _Chan:
    mts: int = 0
    oid: int = 0
    px: int = 0
    ev: int = -1  # last event id (orders); -1 = none yet
    buy: int = 0
    sell: int = 0


@dataclass
class _State:
    r: int = 0
    strings: list[str] = field(default_factory=list)
    index: dict[str, int] = field(default_factory=dict)
    chans: dict[int, _Chan] = field(default_factory=dict)

    def intern(self, s: str, new: list[str] | None = None) -> int:
        i = self.index.get(s)
        if i is None:
            i = len(self.strings)
            self.strings.append(s)
            self.index[s] = i
            if new is not None:
                new.append(s)
        return i

    def chan(self, i: int) -> _Chan:
        c = self.chans.get(i)
        if c is None:
            c = self.chans[i] = _Chan()
        return c


_M64 = (1 << 64) - 1


def _predict_lo(prev_ev: int, hi: int) -> int:
    """Low 64 bits expected for the event after ``prev_ev``. Observed layout of an event id
    (2026-12-24, 156,123 messages): microtimestamp (64 bits) | counter within that microsecond
    (16) | a per-market code (16) | 32 bits of which 8 vary. The prediction is the counter
    (previous + 1 in the same microsecond, else 0) over the previous low 48 bits; the writer
    stores the XOR, so a wrong guess costs bytes and never correctness."""
    plo = prev_ev & _M64
    seq = ((plo >> 48) + 1) & 0xFFFF if hi == prev_ev >> 64 else 0
    return (seq << 48) | (plo & ((1 << 48) - 1))


def _order_row(msg: dict[str, Any], r: int, st: _State, new: list[str]) -> list[int]:
    d = msg["data"]
    ci = st.intern(msg["channel"], new)
    ch = st.chan(ci)
    mts = int(d["microtimestamp"])
    px_c, px_m = _dec(d["price_str"])
    am_c, am_m = _dec(d["amount_str"])
    tr_c, tr_m = _dec(d["amount_traded"])
    at_c, at_m = _dec(d["amount_at_create"])
    ev = _uuid(msg["event_id"])
    pre = _uuid(msg["pre_event_id"])
    absolute = ch.ev < 0 or pre != ch.ev
    flags = (
        _EVENTS.index(msg["event"])
        | (int(d["order_type"]) & 1) << 2
        | (1 if d["is_liquidation"] else 0) << 3
        | (1 if isinstance(d["amount"], int) else 0) << 4
        | (1 if isinstance(d["price"], int) else 0) << 5
        | (1 if absolute else 0) << 6
    )
    if absolute:
        ev_a, ev_b = ev, pre
    else:
        ev_a = _zz((ev >> 64) - mts)
        ev_b = (ev & _M64) ^ _predict_lo(ch.ev, ev >> 64)
    return [
        flags,
        ci,
        st.intern(msg["order_source"], new),
        _zz(r - st.r),
        _zz(mts - ch.mts),
        _zz(mts // 1_000_000 - int(d["datetime"])),
        _zz(int(d["id"]) - ch.oid),
        int(d["order_subtype"]),
        px_c,
        _zz(px_m - ch.px),
        am_c,
        am_m,
        tr_c,
        tr_m,
        at_c,
        _zz(at_m - am_m),
        ev_a,
        ev_b,
    ]


def _order_msg(row: list[int], st: _State, commit: bool) -> tuple[int, dict[str, Any]]:
    flags, ci, src = row[0], row[1], row[2]
    ch = st.chan(ci)
    r = st.r + _unzz(row[3])
    mts = ch.mts + _unzz(row[4])
    oid = ch.oid + _unzz(row[6])
    px_m = ch.px + _unzz(row[9])
    am_m = row[11]
    if flags & 64:
        ev, pre = row[16], row[17]
    else:
        pre = ch.ev
        hi = mts + _unzz(row[16])
        ev = (hi << 64) | (row[17] ^ _predict_lo(ch.ev, hi))
    price_str = _undec(row[8], px_m)
    amount_str = _undec(row[10], am_m)
    msg = {
        "data": {
            "id": oid,
            "id_str": str(oid),
            "order_type": (flags >> 2) & 1,
            "order_subtype": row[7],
            "datetime": str(mts // 1_000_000 - _unzz(row[5])),
            "microtimestamp": str(mts),
            "amount": _num(amount_str, bool(flags & 16)),
            "amount_str": amount_str,
            "amount_traded": _undec(row[12], row[13]),
            "amount_at_create": _undec(row[14], am_m + _unzz(row[15])),
            "price": _num(price_str, bool(flags & 32)),
            "price_str": price_str,
            "is_liquidation": bool(flags & 8),
        },
        "channel": st.strings[ci],
        "event": _EVENTS[flags & 3],
        "event_id": _ununiq(ev),
        "pre_event_id": _ununiq(pre),
        "order_source": st.strings[src],
    }
    if commit:
        st.r, ch.mts, ch.oid, ch.px, ch.ev = r, mts, oid, px_m, ev
    return r, msg


def _trade_row(msg: dict[str, Any], r: int, st: _State, new: list[str]) -> list[int]:
    d = msg["data"]
    ci = st.intern(msg["channel"], new)
    ch = st.chan(ci)
    mts = int(d["microtimestamp"])
    px_c, px_m = _dec(d["price_str"])
    am_c, am_m = _dec(d["amount_str"])
    flags = (
        (int(d["type"]) & 1)
        | (1 if isinstance(d["amount"], int) else 0) << 1
        | (1 if isinstance(d["price"], int) else 0) << 2
    )
    return [
        flags,
        ci,
        _zz(r - st.r),
        _zz(mts - ch.mts),
        _zz(int(d["id"]) - ch.oid),
        px_c,
        _zz(px_m - ch.px),
        am_c,
        am_m,
        _zz(int(d["buy_order_id"]) - ch.buy),
        _zz(int(d["sell_order_id"]) - ch.sell),
    ]


def _trade_msg(row: list[int], st: _State, commit: bool) -> tuple[int, dict[str, Any]]:
    flags, ci = row[0], row[1]
    ch = st.chan(ci)
    r = st.r + _unzz(row[2])
    mts = ch.mts + _unzz(row[3])
    tid = ch.oid + _unzz(row[4])
    px_m = ch.px + _unzz(row[6])
    buy = ch.buy + _unzz(row[9])
    sell = ch.sell + _unzz(row[10])
    price_str = _undec(row[5], px_m)
    amount_str = _undec(row[7], row[8])
    msg = {
        "data": {
            "id": tid,
            "timestamp": str(mts // 1_000_000),
            "amount": _num(amount_str, bool(flags & 2)),
            "amount_str": amount_str,
            "price": _num(price_str, bool(flags & 4)),
            "price_str": price_str,
            "type": flags & 1,
            "microtimestamp": str(mts),
            "buy_order_id": buy,
            "sell_order_id": sell,
        },
        "channel": st.strings[ci],
        "event": "trade",
    }
    if commit:
        st.r, ch.mts, ch.oid, ch.px, ch.buy, ch.sell = r, mts, tid, px_m, buy, sell
    return r, msg


# ---- writer ----------------------------------------------------------------------------------
class CompactWriter:
    """Same interface as ``recorder.RecordWriter``: ``write(rec)``, ``flush()``, ``close()``."""

    def __init__(self, path: str | Path, block_records: int = 50_000, level: int = 19) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fresh = not self.path.exists() or self.path.stat().st_size == 0
        if not fresh:
            raise FileExistsError(f"{self.path}: compact files are written once (deltas carry over)")
        self._f: IO[bytes] = open(self.path, "wb")  # noqa: SIM115
        self._f.write(MAGIC)
        self._z = zstd.ZstdCompressor(level=level)
        self._st = _State()
        self.block_records = block_records
        self.count = 0
        self.bytes_written = len(MAGIC)
        self.stats: Counter[str] = Counter()
        self._reset_block()

    def _reset_block(self) -> None:
        self._tags = bytearray()
        self._new: list[str] = []
        self._orders: list[list[int]] = []
        self._trades: list[list[int]] = []
        self._raws: list[tuple[int, int, int]] = []
        self._payloads: list[bytes] = []

    def _try_row(self, rec: dict[str, Any], r: int) -> str:
        """ "row" if the line was stored as an order or trade row, "escape" if it is an order
        or trade that did not survive the round trip, "other" for any other line."""
        st = self._st
        if rec["c"] != "ws" or set(rec) != {"r", "c", "m"}:
            return "other"
        repeated = False
        try:
            msg = json.loads(rec["m"], object_pairs_hook=_no_repeats)
        except _RepeatedKey:
            msg, repeated = json.loads(rec["m"]), True
        except (ValueError, TypeError):
            return "other"
        ev = msg.get("event") if isinstance(msg, dict) else None
        if ev not in _EVENTS and ev != "trade":
            return "other"
        if repeated:
            return "escape"  # a key written twice would read back once
        is_order = ev != "trade"
        try:
            row = _order_row(msg, r, st, self._new) if is_order else _trade_row(msg, r, st, self._new)
            if min(row) < 0:
                return "escape"
            r2, back = (_order_msg if is_order else _trade_msg)(row, st, commit=False)
            if r2 != r or canon(back) != canon(msg):
                return "escape"
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            return "escape"
        (_order_msg if is_order else _trade_msg)(row, st, commit=True)
        (self._orders if is_order else self._trades).append(row)
        self._tags.append(ORDER if is_order else TRADE)
        self.stats["orders" if is_order else "trades"] += 1
        return "row"

    def write(self, rec: dict[str, Any]) -> None:
        st = self._st
        r = int(rec["r"])
        how = self._try_row(rec, r)
        if how != "row":
            extra = set(rec) - {"r", "c", "m", "pair"}
            if extra or not isinstance(rec["m"], str):
                raise ValueError(f"record has fields the container does not keep: {sorted(extra)}")
            if "pair" not in rec:
                pf = 0
            elif rec["pair"] is None:
                pf = 1
            else:
                pf = st.intern(str(rec["pair"]), self._new) + 2
            self._raws.append((_zz(r - st.r), _KINDS.index(rec["c"]), pf))
            self._payloads.append(rec["m"].encode())
            self._tags.append(RAW)
            self.stats["escapes" if how == "escape" else "verbatim"] += 1
            st.r = r
        self.count += 1
        if len(self._tags) >= self.block_records:
            self.flush()

    def flush(self) -> None:
        if not self._tags:
            return
        b = bytearray()
        _put(b, len(self._tags))
        _put(b, len(self._new))
        for s in self._new:
            e = s.encode()
            _put(b, len(e))
            b += e
        b += self._tags
        for rows, width in ((self._orders, N_ORDER), (self._trades, N_TRADE), (self._raws, N_RAW)):
            _put(b, len(rows))
            for j in range(width):
                col = bytearray()
                for row in rows:
                    _put(col, row[j])
                _put(b, len(col))
                b += col
        lens = bytearray()
        for p in self._payloads:
            _put(lens, len(p))
        _put(b, len(lens))
        b += lens
        b += b"".join(self._payloads)
        frame = self._z.compress(bytes(b))
        self._f.write(struct.pack("<I", len(frame)))
        self._f.write(frame)
        self._f.flush()
        self.bytes_written += 4 + len(frame)
        self._reset_block()

    def close(self) -> None:
        self.flush()
        self._f.close()


# ---- reader ----------------------------------------------------------------------------------
def read_compact(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yields recorder lines (``{"r", "c", "m"[, "pair"]}``); stops at a cut-off block."""
    st = _State()
    dz = zstd.ZstdDecompressor()
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError(f"{path}: not a compact recording")
        while True:
            head = f.read(4)
            if len(head) < 4:
                return
            (n,) = struct.unpack("<I", head)
            frame = f.read(n)
            if len(frame) < n:
                return
            b = dz.decompress(frame)
            pos = 0
            n_rec, pos = _get(b, pos)
            n_new, pos = _get(b, pos)
            for _ in range(n_new):
                ln, pos = _get(b, pos)
                st.intern(b[pos : pos + ln].decode())
                pos += ln
            tags = b[pos : pos + n_rec]
            pos += n_rec
            tables: list[list[list[int]]] = []
            for width in (N_ORDER, N_TRADE, N_RAW):
                n_rows, pos = _get(b, pos)
                cols: list[list[int]] = []
                for _ in range(width):
                    ln, pos = _get(b, pos)
                    end = pos + ln
                    col: list[int] = []
                    while pos < end:
                        v, pos = _get(b, pos)
                        col.append(v)
                    if len(col) != n_rows:
                        raise ValueError(f"{path}: column length {len(col)} != {n_rows}")
                    cols.append(col)
                tables.append(cols)
            ln, pos = _get(b, pos)
            lens: list[int] = []
            end = pos + ln
            while pos < end:
                v, pos = _get(b, pos)
                lens.append(v)
            io_, it_, ir_ = 0, 0, 0
            orders, trades, raws = tables
            for tag in tags:
                if tag == ORDER:
                    r, msg = _order_msg([c[io_] for c in orders], st, commit=True)
                    io_ += 1
                    yield {"r": r, "c": "ws", "m": canon(msg)}
                elif tag == TRADE:
                    r, msg = _trade_msg([c[it_] for c in trades], st, commit=True)
                    it_ += 1
                    yield {"r": r, "c": "ws", "m": canon(msg)}
                else:
                    st.r += _unzz(raws[0][ir_])
                    rec: dict[str, Any] = {"r": st.r, "c": _KINDS[raws[1][ir_]]}
                    pf = raws[2][ir_]
                    if pf == 1:
                        rec["pair"] = None
                    elif pf >= 2:
                        rec["pair"] = st.strings[pf - 2]
                    rec["m"] = b[pos : pos + lens[ir_]].decode()
                    pos += lens[ir_]
                    ir_ += 1
                    yield rec
