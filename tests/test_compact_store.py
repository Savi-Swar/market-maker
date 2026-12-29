"""Compact container (lossless by round-trip check) and the guarded local store."""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path
from typing import Any

import pytest

from market_maker.compact import CompactWriter, canon, read_compact
from market_maker.recorder import read_records, store_closed_files
from market_maker.store import GB, GIB, MARGIN_BYTES, Limits, Probes, Store, coverage_summary, record

SEC = 1_000_000
T0 = 1_798_000_000 * SEC


def uuid_of(mts: int, seq: int, market: int, digit: int) -> str:
    v = (mts << 64) | (seq << 48) | (market << 32) | (digit << 24) | 0xABCDEF
    h = f"{v:032x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def make_feed(seed: int, n: int = 600) -> list[dict[str, Any]]:
    """Recorder lines shaped like Bitstamp's: chained order events on two channels, trades,
    a subscription reply, REST snapshots, gap markers."""
    rng = random.Random(seed)
    recs: list[dict[str, Any]] = [
        {
            "r": T0,
            "c": "ws",
            "m": json.dumps(
                {"event": "bts:subscription_succeeded", "channel": "live_orders_btcusd", "data": {}}
            ),
        },
        {
            "r": T0 + 5,
            "c": "rest",
            "pair": "btcusd",
            "m": json.dumps({"microtimestamp": str(T0), "bids": [["1.00", "2.0", "7"]], "asks": []}),
        },
    ]
    last: dict[str, tuple[int, str]] = {}
    seqs: dict[tuple[str, int], int] = {}
    mts, oid, tid = T0, 10_000, 500
    for _ in range(n):
        mts += rng.choice([0, 0, 1, 250, 40_000])
        r = mts + rng.randrange(90_000, 200_000)
        pair, market, dec = rng.choice([("btcusd", 1, 8), ("ethusd", 18, 6)])
        ch = f"live_orders_{pair}"
        if rng.random() < 0.05:
            tid += rng.randrange(1, 4)
            amount = rng.randrange(1, 10**9)
            price = rng.randrange(9_000_000, 9_900_000)
            recs.append(
                {
                    "r": r,
                    "c": "ws",
                    "m": json.dumps(
                        {
                            "data": {
                                "id": tid,
                                "timestamp": str(mts // SEC),
                                "amount": amount / 10**dec,
                                "amount_str": f"{amount / 10**dec:.{dec}f}",
                                "price": price // 100 if price % 100 == 0 else price / 100,
                                "price_str": f"{price / 100:.2f}",
                                "type": rng.randrange(2),
                                "microtimestamp": str(mts),
                                "buy_order_id": oid - rng.randrange(50),
                                "sell_order_id": oid - rng.randrange(50),
                            },
                            "channel": f"live_trades_{pair}",
                            "event": "trade",
                        }
                    ),
                }
            )
            continue
        oid += rng.randrange(1, 5)
        this = oid if rng.random() < 0.5 else oid - rng.randrange(1, 3000)
        amount = rng.choice([0, 10**dec, rng.randrange(1, 10**9)])
        traded = rng.choice([0, 0, 0, rng.randrange(1, 10**6)])
        price = rng.randrange(9_000_000, 9_900_000)
        seq = seqs.get((ch, mts), -1) + 1
        seqs[(ch, mts)] = seq
        eid = uuid_of(mts, seq, market, rng.randrange(10))
        pre = last.get(ch, (0, uuid_of(mts - 9, 0, market, 3)))[1]
        if rng.random() < 0.01:
            pre = uuid_of(mts - 5, 7, market, 1)  # a chain break: stored absolute, still lossless
        last[ch] = (mts, eid)
        amount_str = "0" if amount == 0 else f"{amount / 10**dec:.{dec}f}"
        recs.append(
            {
                "r": r,
                "c": "ws",
                "m": json.dumps(
                    {
                        "data": {
                            "id": this,
                            "id_str": str(this),
                            "order_type": rng.randrange(2),
                            "order_subtype": rng.choice([0, 4, 5, 5, 5, 6]),
                            "datetime": str(mts // SEC - rng.choice([0, 0, 1])),
                            "microtimestamp": str(mts),
                            "amount": int(float(amount_str))
                            if float(amount_str).is_integer()
                            else float(amount_str),
                            "amount_str": amount_str,
                            "amount_traded": "0" if traded == 0 else f"{traded / 10**dec:.{dec}f}",
                            "amount_at_create": f"{(amount + traded) / 10**dec:.{dec}f}",
                            "price": price // 100 if price % 100 == 0 else price / 100,
                            "price_str": f"{price / 100:.2f}",
                            "is_liquidation": False,
                        },
                        "channel": ch,
                        "event": rng.choice(["order_created", "order_deleted", "order_changed"]),
                        "event_id": eid,
                        "pre_event_id": pre,
                        "order_source": "orderbook",
                    }
                ),
            }
        )
    recs.append({"r": mts + 300_000, "c": "gap", "pair": None, "m": "reconnect"})
    recs.append(
        {
            "r": mts + 400_000,
            "c": "check",
            "pair": "ethusd",
            "m": json.dumps({"microtimestamp": str(mts), "bids": [], "asks": []}),
        }
    )
    recs.append({"r": mts + 500_000, "c": "gap", "pair": "btcusd", "m": "chain_break"})
    return recs


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["c"] != "ws":
        return a == b and list(a) == list(b)
    return (
        a["r"] == b["r"]
        and b["c"] == "ws"
        and set(a) == set(b)
        and canon(json.loads(a["m"])) == canon(json.loads(b["m"]))
    )


def write_all(path: Path, recs: list[dict[str, Any]], **kw: int) -> CompactWriter:
    w = CompactWriter(path, **kw)
    for r in recs:
        w.write(r)
    w.close()
    return w


def test_round_trip_is_lossless_across_blocks(tmp_path: Path) -> None:
    for seed in range(4):
        recs = make_feed(seed)
        w = write_all(tmp_path / f"a{seed}.mmz", recs, block_records=97)
        back = list(read_records(tmp_path / f"a{seed}.mmz"))
        assert len(back) == len(recs) and all(same(a, b) for a, b in zip(recs, back, strict=True))
        assert w.stats["escapes"] == 0 and w.stats["orders"] > 400 and w.stats["trades"] > 5
        raw = sum(len(json.dumps(r)) for r in recs)
        assert w.bytes_written < raw / 8, (w.bytes_written, raw)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m["data"].update(price_str="098.10"),  # leading zero: not canonical
        lambda m: m["data"].update(amount=123.0),  # number disagrees with amount_str
        lambda m: m["data"].update(id_str="x"),
        lambda m: m.update(event_id=m["event_id"].upper()),
        lambda m: m["data"].update(new_field=1),
        lambda m: m["data"].pop("is_liquidation"),
        lambda m: m["data"].update(order_subtype=-1),
        lambda m: m["data"].update(order_type=2),
        lambda m: m["data"].update(price_str="1e5"),
        lambda m: m.update(data=m.pop("data")),  # same message, "data" moved to the end
        lambda m: m["data"].update(id=m["data"].pop("id")),  # same message, "id" moved inside data
    ],
)
def test_a_message_that_does_not_round_trip_is_kept_verbatim(tmp_path: Path, mutate: Any) -> None:
    recs = make_feed(7, 40)
    orders = [i for i, r in enumerate(recs) if r["c"] == "ws" and '"event": "order_' in r["m"]]
    i = orders[len(orders) // 2]
    msg = json.loads(recs[i]["m"])
    mutate(msg)
    recs[i] = {"r": recs[i]["r"], "c": "ws", "m": json.dumps(msg)}
    w = write_all(tmp_path / "e.mmz", recs)
    back = list(read_compact(tmp_path / "e.mmz"))
    assert w.stats["escapes"] == 1
    assert back[i] == recs[i]  # byte for byte
    assert all(same(a, b) for a, b in zip(recs, back, strict=True))  # and the stream goes on


def test_a_message_with_a_key_written_twice_is_kept_verbatim(tmp_path: Path) -> None:
    """As a dict the message is the usual one, so only the text shows the repeat."""
    recs = make_feed(7, 40)
    picks = [
        next(i for i, r in enumerate(recs) if r["c"] == "ws" and '"event": "order_created"' in r["m"]),
        next(i for i, r in enumerate(recs) if r["c"] == "ws" and '"event": "trade"' in r["m"]),
    ]
    for n, i in enumerate(picks):
        m = recs[i]["m"]
        if n == 0:  # the repeat at the top level
            twice = m[:-1] + ', "channel": ' + json.dumps(json.loads(m)["channel"]) + "}"
        else:  # the repeat inside "data"
            twice = m.replace('"data": {', '"data": {"id": ' + str(json.loads(m)["data"]["id"]) + ", ", 1)
        assert twice != m and json.loads(twice) == json.loads(m)
        recs[i] = {"r": recs[i]["r"], "c": "ws", "m": twice}
    w = write_all(tmp_path / "k.mmz", recs)
    back = list(read_compact(tmp_path / "k.mmz"))
    assert w.stats["escapes"] == 2 and [back[i] for i in picks] == [recs[i] for i in picks]
    assert all(same(a, b) for a, b in zip(recs, back, strict=True))
    # a line that is not an order or a trade stays "verbatim", repeat or not
    other = [{"r": 1, "c": "ws", "m": '{"event": "bts:heartbeat", "event": "bts:heartbeat"}'}]
    w2 = write_all(tmp_path / "o.mmz", other)
    assert (w2.stats["escapes"], w2.stats["verbatim"]) == (0, 1) and list(
        read_compact(tmp_path / "o.mmz")
    ) == other


def test_a_trade_with_its_keys_in_another_order_is_kept_verbatim(tmp_path: Path) -> None:
    recs = make_feed(7, 40)
    trades = [i for i, r in enumerate(recs) if r["c"] == "ws" and '"event": "trade"' in r["m"]]
    i = trades[len(trades) // 2]
    msg = json.loads(recs[i]["m"])
    msg["data"]["price"] = msg["data"].pop("price")
    assert json.loads(recs[i]["m"]) == msg  # equal as JSON values: only the key order differs
    recs[i] = {"r": recs[i]["r"], "c": "ws", "m": json.dumps(msg)}
    w = write_all(tmp_path / "t.mmz", recs)
    back = list(read_compact(tmp_path / "t.mmz"))
    assert w.stats["escapes"] == 1 and back[i] == recs[i]
    assert all(same(a, b) for a, b in zip(recs, back, strict=True))
    assert [list(json.loads(b["m"])["data"]) for b in back if b["c"] == "ws" and "trade" in b["m"]] == [
        list(json.loads(a["m"])["data"]) for a in recs if a["c"] == "ws" and "trade" in a["m"]
    ]  # every trade keeps its own key order


def test_cut_off_file_reads_to_its_last_whole_block_and_files_are_write_once(tmp_path: Path) -> None:
    recs = make_feed(3, 300)
    p = tmp_path / "c.mmz"
    write_all(p, recs, block_records=100)
    data = p.read_bytes()
    p.write_bytes(data[: len(data) - 7])
    back = list(read_compact(p))
    assert 0 < len(back) < len(recs) and len(back) % 100 == 0
    assert all(same(a, b) for a, b in zip(recs, back, strict=False))
    with pytest.raises(FileExistsError):
        CompactWriter(p)
    with pytest.raises(ValueError):
        w = CompactWriter(tmp_path / "x.mmz")
        w.write({"r": 1, "c": "ws", "m": "{}", "secret": 1})


def test_directory_reads_files_in_name_order(tmp_path: Path) -> None:
    recs = make_feed(5, 200)
    half = len(recs) // 2
    (tmp_path / "raw/2026/12/24").mkdir(parents=True)
    write_all(tmp_path / "raw/2026/12/24/20261224T100000.mmz", recs[:half])
    write_all(tmp_path / "raw/2026/12/24/20261224T110000.mmz", recs[half:])
    back = list(read_records(tmp_path / "raw"))
    assert len(back) == len(recs) and all(same(a, b) for a, b in zip(recs, back, strict=True))


def test_a_store_reads_its_closed_files_in_the_order_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Coverage order, not name order: an old-style "-1" name sorts before its base name. Only a
    store's own directories are read this way."""
    recs = make_feed(5, 200)
    third = len(recs) // 3
    day = tmp_path / "s/raw/2026/12/24"
    day.mkdir(parents=True)
    names = ["20261224T100000.mmz", "20261224T100000-1.mmz", "20261225T000000.mmz"]
    parts = [recs[:third], recs[third : 2 * third], recs[2 * third :]]
    (tmp_path / "s/raw/2026/12/25").mkdir()
    paths = [f"raw/2026/12/24/{names[0]}", f"raw/2026/12/24/{names[1]}", f"raw/2026/12/25/{names[2]}"]
    with open(tmp_path / "s/coverage.jsonl", "w") as f:
        f.write(json.dumps({"kind": "open", "start_us": 1}) + "\n\n")
        for path, part in zip(paths[:2], parts[:2], strict=True):
            write_all(tmp_path / "s" / path, part)
            f.write(json.dumps({"kind": "file", "span_start_us": 1, "path": path}) + "\n")
    write_all(tmp_path / "s" / paths[2], parts[2])  # never closed: no file line
    for where in (tmp_path / "s", tmp_path / "s/raw", tmp_path / "s/raw/2026", day):
        back = list(read_records(where))
        assert len(back) == 2 * third and all(same(a, b) for a, b in zip(recs, back, strict=False)), where
    assert store_closed_files(tmp_path / "s/raw/2026/12/25") == []
    assert list(read_records(tmp_path / "s/raw/2026/12/25")) == []
    assert store_closed_files(day) == [tmp_path / "s" / p for p in paths[:2]]
    # a relative path is the same store
    monkeypatch.chdir(tmp_path / "s/raw")
    assert len(list(read_records("2026"))) == 2 * third and store_closed_files(Path("2026/12/25")) == []
    monkeypatch.chdir(tmp_path / "s")
    assert len(list(read_records("."))) == 2 * third and len(list(read_records("raw/2026/12"))) == 2 * third
    monkeypatch.chdir(tmp_path)
    # a last line with no newline is still being written: it does not count, whatever it says
    with open(tmp_path / "s/coverage.jsonl", "a") as f:
        f.write(json.dumps({"kind": "file", "span_start_us": 1, "path": paths[2]}))
    assert len(list(read_records(tmp_path / "s"))) == 2 * third
    with open(tmp_path / "s/coverage.jsonl", "a") as f:
        f.write("\n" + '{"kind": "fi')  # now the third file is closed, and the next line is torn
    assert len(list(read_records(tmp_path / "s"))) == len(recs)
    # not a store: no coverage log, or a log that is not beside this directory's raw/
    assert store_closed_files(tmp_path) is None
    other = tmp_path / "s/other"
    other.mkdir()
    write_all(other / "b.mmz", parts[1])
    write_all(other / "a.mmz", parts[0])
    assert store_closed_files(other) is None
    back = list(read_records(other))
    assert len(back) == 2 * third and all(same(a, b) for a, b in zip(recs, back, strict=False))


def test_two_files_started_in_one_second_sort_in_the_order_made(tmp_path: Path) -> None:
    st = Store(tmp_path / "d", Limits(), Fake().probes())
    made = []
    for _ in range(3):
        p = st.new_path(T0)
        p.write_bytes(b"")
        made.append(p)
    assert [p.name for p in made] == ["20261223T042640.mmz", "20261223T042640_1.mmz", "20261223T042640_2.mmz"]
    assert sorted(made) == made and st.files() == made


# ---- store ----------------------------------------------------------------------------------
class Fake:
    def __init__(self) -> None:
        self.t = T0
        self.power = "ac"
        self.lid = False
        self.free = 100 * GIB

    def probes(self) -> Probes:
        return Probes(
            power=lambda: self.power,
            lid_closed=lambda: self.lid,
            free=lambda _p: self.free,
            clock=lambda: self.t,
        )


def test_guards_block_in_order(tmp_path: Path) -> None:
    f = Fake()
    st = Store(tmp_path / "d", Limits(cap_bytes=1 * GB, min_free_bytes=20 * GIB), f.probes())
    assert st.blocked() is None
    f.power = "battery"
    assert st.blocked() == "battery"
    f.power = "unknown"
    assert st.blocked() == "power_unknown"
    assert Store(tmp_path / "d", Limits(allow_unknown_power=True), f.probes()).blocked() is None
    f.power, f.lid = "ac", True
    assert st.blocked() == "lid_closed"
    f.lid, f.free = False, 20 * GIB - 1
    assert st.blocked() == "disk_floor"
    f.free = 20 * GIB
    assert st.blocked() is None
    assert (
        st.blocked(used=1 * GB - MARGIN_BYTES) == "store_cap"
        and st.blocked(used=1 * GB - MARGIN_BYTES - 1) is None
    )


def test_default_limits_are_the_ones_agreed_for_the_mac(tmp_path: Path) -> None:
    # 15 GB store cap, 20 GiB free-disk floor, AC power only (DECISIONS D-2)
    assert Limits() == Limits(cap_bytes=15 * 10**9, min_free_bytes=20 * 2**30, allow_unknown_power=False)
    f = Fake()
    st = Store(tmp_path / "d", probes=f.probes())
    f.free = 20 * 2**30 - 1
    assert st.blocked() == "disk_floor"
    f.free = 20 * 2**30
    assert st.blocked() is None
    assert st.blocked(used=15 * 10**9 - MARGIN_BYTES) == "store_cap"
    assert st.blocked(used=15 * 10**9 - MARGIN_BYTES - 1) is None
    f.power = "unknown"
    assert st.blocked() == "power_unknown"


def test_store_refuses_a_directory_inside_a_git_repository(tmp_path: Path) -> None:
    (tmp_path / "repo/.git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside the git repository"):
        Store(tmp_path / "repo/data")


def test_record_ends_spans_on_guards_and_logs_coverage(tmp_path: Path) -> None:
    f = Fake()
    st = Store(tmp_path / "d", Limits(), f.probes())
    feed = [r for r in make_feed(9, 400) if r["c"] == "ws"]
    script = iter(["battery", "sleep", "quit"])
    done = {"quit": False}

    async def fake_run(
        pairs: list[str], on_record: Any, stop_at_us: int, check_s: float, stop: Any
    ) -> dict[str, int]:
        """Delivers lines one second apart until stop() says so, as live.run_live would."""
        what = next(script)
        for i, rec in enumerate(feed):
            f.t += SEC
            on_record({**rec, "r": f.t})
            if what == "battery" and i == 100:
                f.power = "battery"
            if what == "sleep" and i == 50:
                f.t += 3 * 3600 * SEC  # frozen for three hours
            if what == "quit" and i == 120:
                done["quit"] = True  # SIGTERM
            if stop() or f.t >= stop_at_us:
                break
        return {"gaps": 1, "chain_breaks": 0}

    async def go() -> dict[str, int]:
        async def wake() -> None:  # the pause poll: power comes back
            await asyncio.sleep(0.01)
            f.power = "ac"
            f.t += 600 * SEC

        asyncio.get_running_loop().create_task(wake())
        return await record(
            st,
            ["btcusd"],
            T0 + 10 * 86400 * SEC,
            fake_run,
            guard_s=30,
            pause_poll_s=0.02,
            rotate_s=60,
            should_quit=lambda: done["quit"],
        )

    totals = asyncio.run(go())
    lines = list(st.coverage_lines())
    spans = [x for x in lines if x["kind"] == "span"]
    assert [s["reason"] for s in spans] == ["battery", "sleep", "quit"]
    assert [x["reason"] for x in lines if x["kind"] == "pause"] == ["battery"]
    assert totals["spans"] == 3 and totals["records"] == sum(s["records"] for s in spans)
    # the battery span stopped within one guard period (30 s = 30 lines) of the power change
    assert 101 < spans[0]["records"] <= 101 + 1 + 31
    # the sleep span ends at its last line before the jump, not after it
    assert spans[1]["end_us"] - spans[1]["start_us"] < 3 * 3600 * SEC
    # rotation: one file per minute of lines, and every span starts with the gap marker
    assert len(spans[0]["files"]) >= 2
    for s in spans:
        first = next(iter(read_records(st.root / s["files"][0])))
        assert first["c"] == "gap" and first["m"] == "recorder_start"
    assert sum(1 for _ in read_records(st.root / "raw")) == totals["records"]
    assert st.used_bytes() == totals["bytes"]
    cov = coverage_summary(lines)
    assert (
        len(cov["gaps"]) == 2
        and cov["gaps"][0]["after"] == "battery"
        and cov["gaps"][0]["paused_for"] == ["battery"]
    )
    assert cov["gaps"][1]["after"] == "sleep" and cov["gaps"][1]["hours"] >= 3.0
    assert abs(cov["total_hours"] - sum(cov["hours_by_utc_day"].values())) < 1e-9


def test_a_span_that_never_ended_is_counted_to_its_last_closed_file(tmp_path: Path) -> None:
    from market_maker.store import _Span

    f = Fake()
    st = Store(tmp_path / "d", Limits(), f.probes())
    feed = [r for r in make_feed(9, 400) if r["c"] == "ws"]
    span = _Span(st, f.t, rotate_s=60, guard_s=30, should_quit=None)
    for rec in feed[:150]:  # two whole files and part of a third, then the process is killed
        f.t += SEC
        span.on_record({**rec, "r": f.t})
    span.writer.flush()
    lines = list(st.coverage_lines())
    assert [x["kind"] for x in lines] == ["open", "file", "file"]
    assert lines[0] == {"kind": "open", "start_us": T0}
    cov = coverage_summary(lines)
    (got,) = cov["spans"]
    assert got["reason"] == "unterminated" and got["start_us"] == T0
    # counted to the last line of the second file; the third file's 31 lines are left out
    assert got["end_us"] == T0 + 120 * SEC - SEC and got["records"] == 120
    assert abs(cov["total_hours"] - 119 / 3600) < 1e-12
    closed = [x for x in lines if x["kind"] == "file"]
    assert [x["records"] for x in closed] == [60, 60] and [x["path"] for x in closed] == span.files[:2]
    for x in closed:
        recs = list(read_records(st.root / x["path"]))
        assert len(recs) == x["records"] and recs[0]["r"] == x["first_us"] and recs[-1]["r"] == x["last_us"]
        assert (st.root / x["path"]).stat().st_size == x["bytes"]
    # a store read uses the closed files only; the open file, named directly, reads as far as it goes
    assert span.files[2] not in [x["path"] for x in closed]
    assert len(list(read_records(st.root / span.files[2]))) == 31
    for where in (st.root, st.root / "raw", (st.root / span.files[0]).parent):
        got_recs = list(read_records(where))
        assert len(got_recs) == 120 and got_recs[-1]["r"] == closed[-1]["last_us"]
    # a later clean span: the gap between them is listed, and the clean span is not doubled
    f.t += 3600 * SEC
    nxt = _Span(st, f.t, rotate_s=60, guard_s=30, should_quit=None)
    for rec in feed[:10]:
        f.t += SEC
        nxt.on_record({**rec, "r": f.t})
    nxt.close()
    st.log({"kind": "span", "start_us": nxt.start, "end_us": f.t, "reason": "end", "records": 11, "bytes": 1})
    cov = coverage_summary(list(st.coverage_lines()))
    assert [s["reason"] for s in cov["spans"]] == ["unterminated", "end"]
    # a line the recorder is still writing (no newline yet) is not read, and nothing raises
    whole = list(st.coverage_lines())
    with open(st.coverage_path, "a") as fh:
        fh.write('{"kind":"span","start_us":')
    assert list(st.coverage_lines()) == whole and coverage_summary(list(st.coverage_lines())) == cov
    assert cov["gaps"][0]["after"] == "unterminated" and cov["gaps"][0]["from_us"] == T0 + 119 * SEC


def test_coverage_splits_hours_across_utc_days() -> None:
    day = 86_400 * SEC
    lines = [
        {
            "kind": "span",
            "start_us": 10 * day - 3600 * SEC,
            "end_us": 10 * day + 7200 * SEC,
            "reason": "end",
            "records": 5,
            "bytes": 9,
            "client": {"gaps": 2},
        },
        {
            "kind": "span",
            "start_us": 10 * day + 7200 * SEC,
            "end_us": 10 * day + 10800 * SEC,
            "reason": "end",
            "records": 1,
            "bytes": 1,
            "client": {},
        },
    ]
    cov = coverage_summary(lines)
    assert cov["hours_by_utc_day"] == {"1970-01-10": 1.0, "1970-01-11": 3.0}
    assert cov["gaps"] == [] and cov["longest_span_hours"] == 3.0 and cov["spans"][0]["reconnects"] == 2


def test_record_command_refuses_a_second_recorder_on_one_store(tmp_path: Path) -> None:
    import os

    from market_maker import main

    d = tmp_path / "d"
    d.mkdir()
    (d / "recorder.pid").write_text(f"{os.getpid()}\n")  # a live process holds the store
    assert main(["record", "--dir", str(d), "--days", "0"]) == 2
    assert not list((d / "raw").rglob("*.mmz"))


def test_a_snapshot_takes_whole_spans_that_started_in_its_ranges(tmp_path: Path) -> None:
    """Spans by their start, whole (a span that runs past a range's end comes with all its
    files), pauses by their time; lines verbatim and in order; files hard-linked; refusals."""
    from market_maker import main
    from market_maker.store import snapshot

    src = tmp_path / "s"
    feed = make_feed(3, 300)
    parts = [feed[i * 50 : (i + 1) * 50] for i in range(6)]
    starts = [100, 200, 300]  # three spans; span 2 has two files
    files = {100: ["raw/a/1.mmz"], 200: ["raw/a/2.mmz", "raw/b/3.mmz"], 300: ["raw/b/4.mmz"]}
    lines: list[str] = []
    k = 0
    for st in starts:
        lines.append(json.dumps({"kind": "open", "start_us": st}))
        for p in files[st]:
            (src / p).parent.mkdir(parents=True, exist_ok=True)
            write_all(src / p, parts[k])
            k += 1
            size = (src / p).stat().st_size
            lines.append(json.dumps({"kind": "file", "span_start_us": st, "path": p, "bytes": size}))
        lines.append(json.dumps({"kind": "span", "start_us": st, "end_us": st + 90, "files": files[st]}))
        lines.append(json.dumps({"kind": "pause", "t_us": st + 95, "reason": "battery"}))
    lines.append("")  # a blank line is dropped
    (src / "coverage.jsonl").write_text("\n".join(lines) + "\n" + '{"kind": "open", "start_us": 4')
    # an old-style span with files only on its span line, like the first smoke recording
    old = tmp_path / "old"
    (old / "raw/x").mkdir(parents=True)
    write_all(old / "raw/x/0.mmz", parts[5])
    (old / "coverage.jsonl").write_text(
        json.dumps({"kind": "span", "start_us": 5, "files": ["raw/x/0.mmz"]}) + "\n"
    )

    out = tmp_path / "o"
    got = snapshot(src, out, [(0, 150), (250, 301)])
    # span 1's lines (start 100), the pause at 295 (inside the second range) and span 3's lines
    # (start 300); not span 2 (start 200) and not the pauses at 195 and 395
    keep = [lines[i] for i in (0, 1, 2, 8, 9, 10, 11)]
    assert [json.loads(x).get("t_us") for x in keep].count(295) == 1
    assert (out / "coverage.jsonl").read_text() == "\n".join(keep) + "\n"
    assert got == {
        "spans": 2,
        "lines": len(keep),
        "files": 2,
        "bytes": sum((src / p).stat().st_size for p in ("raw/a/1.mmz", "raw/b/4.mmz")),
    }
    assert sorted(str(p.relative_to(out)) for p in out.rglob("*.mmz")) == ["raw/a/1.mmz", "raw/b/4.mmz"]
    assert (out / "raw/a/1.mmz").stat().st_ino == (src / "raw/a/1.mmz").stat().st_ino
    back = list(read_records(out))
    want = parts[0] + parts[3]
    assert len(back) == len(want) and all(same(a, b) for a, b in zip(want, back, strict=True))
    # a range that only touches the start of span 2 takes it whole, with both files
    whole = snapshot(src, tmp_path / "w", [(200, 201)])
    assert whole["spans"] == 1 and whole["files"] == 2 and len(list(read_records(tmp_path / "w"))) == 100
    assert snapshot(old, tmp_path / "old-o", [(0, 10)])["files"] == 1
    # a range ends before its until: a span that starts exactly there is not taken
    edge = snapshot(src, tmp_path / "edge", [(100, 200)])
    assert edge["spans"] == 1 and edge["files"] == 1
    # the CLI prints what it took
    assert main(["snapshot", str(src), "--out", str(tmp_path / "c"), "--range-us", "0", "150"]) == 0
    assert (tmp_path / "c/coverage.jsonl").read_text().count("\n") == 3
    # refusals
    with pytest.raises(ValueError, match="not empty"):
        snapshot(src, out, [(0, 150)])
    with pytest.raises(ValueError, match="from < until"):
        snapshot(src, tmp_path / "r1", [(150, 150)])
    with pytest.raises(ValueError, match="from < until"):
        snapshot(src, tmp_path / "r2", [])
    with pytest.raises(ValueError, match="not a store"):
        snapshot(tmp_path / "nothing", tmp_path / "r3", [(0, 1)])
    (tmp_path / "repo/.git").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside a git repository"):
        snapshot(src, tmp_path / "repo/o", [(0, 150)])
    bad = tmp_path / "bad"
    bad.mkdir()
    for text, msg in [
        ('{"kind": "gap", "t_us": 1}', "unknown coverage line"),
        ('{"kind": "file", "span_start_us": 1, "path": "raw/zz.mmz", "bytes": 3}', "not in the store"),
        (
            '{"kind": "file", "span_start_us": 1, "path": "../s/raw/a/1.mmz", "bytes": 3}',
            "not a path under raw/",
        ),
        ('{"kind": "span", "start_us": 1, "files": ["/etc/hosts"]}', "not a path under raw/"),
        ('{"kind": "file", "span_start_us": 1, "path": "other/x.mmz", "bytes": 3}', "not a path under raw/"),
        ('{"kind": "span", "start_us": 1, "files": ["coverage.jsonl"]}', "not a path under raw/"),
        ('{"kind": "file", "span_start_us": 1, "path": "raw/a/1.mmz", "bytes": 3}', "the log says 3"),
    ]:
        (bad / "raw/a").mkdir(parents=True, exist_ok=True)
        if not (bad / "raw/a/1.mmz").exists():
            write_all(bad / "raw/a/1.mmz", parts[0])
        (bad / "coverage.jsonl").write_text(text + "\n")
        with pytest.raises(ValueError, match=msg):
            snapshot(bad, tmp_path / "bo", [(0, 10)])
        assert not (tmp_path / "bo").exists()
