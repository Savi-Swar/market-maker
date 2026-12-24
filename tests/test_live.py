"""The live client against a fake socket and a fake REST book: subscription, sync snapshots,
missed-message gaps, reconnects, the stop hook. No network."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from market_maker import live
from market_maker.recorder import now_us
from tests.synth import order_msg


def ack(channel: str) -> str:
    return json.dumps({"event": "bts:subscription_succeeded", "channel": channel, "data": {}})


def order(eid: str, pre: str | None, pair: str = "btcusd", price: str | None = None) -> str:
    """A well-formed order message; ``price`` replaces its price string (to make a bad one)."""
    m = order_msg("order_created", 5, 0, 4974461, 100, 1_798_000_000_000_000)
    if price is not None:
        m["data"]["price_str"] = price
    return json.dumps({**m, "channel": f"live_orders_{pair}", "event_id": eid, "pre_event_id": pre})


class FakeWS:
    def __init__(self, messages: list[str]) -> None:
        self.messages = list(messages)
        self.sent: list[str] = []

    async def send(self, m: str) -> None:
        self.sent.append(m)

    async def recv(self) -> str:
        if self.messages:
            await asyncio.sleep(0)
            return self.messages.pop(0)
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


class FakeConnect:
    def __init__(self, sockets: list[FakeWS]) -> None:
        self.sockets = sockets

    def __call__(self, url: str, **kw: Any) -> FakeConnect:
        return self

    async def __aiter__(self) -> AsyncIterator[FakeWS]:
        for ws in self.sockets:
            yield ws
        while True:  # the real client keeps reconnecting
            yield FakeWS([])


def run(
    monkeypatch: pytest.MonkeyPatch,
    sockets: list[FakeWS],
    pairs: list[str],
    seconds: float = 0.5,
    sync_waits: tuple[float, ...] = (0.0,),
    bad_bodies: tuple[str, ...] = (),
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    fetched: list[str] = []
    bad = list(bad_bodies)  # served first, one per fetch, before the good book

    async def fake_fetch(client: Any, pair: str) -> str:
        fetched.append(pair)
        if bad:
            return bad.pop(0)
        return json.dumps({"microtimestamp": "1", "bids": [], "asks": []})

    monkeypatch.setattr(live, "connect", FakeConnect(sockets))
    monkeypatch.setattr(live, "fetch_book", fake_fetch)
    monkeypatch.setattr(live, "SYNC_WAITS_S", sync_waits)
    monkeypatch.setattr(live, "REST_RETRY_S", 0.0)
    records: list[dict[str, Any]] = []
    stats = asyncio.run(live.run_live(pairs, records.append, now_us() + int(seconds * 1e6), check_s=3600.0))
    return records, stats, fetched


def shape(records: list[dict[str, Any]]) -> list[tuple[str, Any, str]]:
    """(kind, pair, what) per record: the event id for an order message, the text for a gap."""
    out = []
    for r in records:
        if r["c"] == "ws":
            m = json.loads(r["m"])
            out.append(("ws", None, m.get("event_id") or m["event"]))
        elif r["c"] == "gap":
            out.append(("gap", r["pair"], r["m"]))
        else:
            out.append((r["c"], r["pair"], ""))
    return out


def test_missed_message_writes_a_gap_before_it_and_fetches_a_new_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = FakeWS(
        [
            ack("live_orders_btcusd"),
            ack("live_trades_btcusd"),
            order("e1", "e0"),
            order("e2", "e1"),
            order("e4", "e3"),  # e3 never arrived
            order("e5", "e4"),
        ]
    )
    records, stats, fetched = run(monkeypatch, [ws], ["btcusd"])
    assert len(ws.sent) == 2 and all("bts:subscribe" in m for m in ws.sent)
    got = shape(records)
    feed = [x for x in got if x[0] != "rest"]
    assert feed == [
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "e1"),
        ("ws", None, "e2"),
        ("gap", "btcusd", "chain_break"),  # before the message that revealed it
        ("ws", None, "e4"),
        ("ws", None, "e5"),
    ]
    # one sync snapshot after both subscriptions, one more for the break
    assert [x for x in got if x[0] == "rest"] == [("rest", "btcusd", "")] * 2 and fetched == ["btcusd"] * 2
    assert stats["chain_checked"] == 3 and stats["chain_breaks"] == 1
    assert (stats["connections"], stats["gaps"], stats["snapshots"], stats["checks"]) == (1, 0, 2, 0)


def test_a_break_on_one_pair_leaves_the_other_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    ws = FakeWS(
        [
            *(ack(f"live_{k}_{p}") for p in ("btcusd", "ethusd") for k in ("orders", "trades")),
            order("b1", "b0"),
            order("x1", "x0", "ethusd"),
            order("b2", "b1"),
            order("x3", "x2", "ethusd"),  # x2 never arrived
            order("b3", "b2"),
        ]
    )
    records, stats, fetched = run(monkeypatch, [ws], ["btcusd", "ethusd"])
    gaps = [x for x in shape(records) if x[0] == "gap"]
    assert gaps == [("gap", "ethusd", "chain_break")]
    assert sorted(fetched) == ["btcusd", "ethusd", "ethusd"]
    assert stats["chain_checked"] == 3 and stats["chain_breaks"] == 1


def test_reconnect_writes_a_gap_for_every_pair_and_starts_a_new_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = FakeWS(
        [
            ack("live_orders_btcusd"),
            ack("live_trades_btcusd"),
            order("e1", "e0"),
            json.dumps({"event": "bts:request_reconnect", "channel": "", "data": {}}),
        ]
    )
    second = FakeWS(
        [
            ack("live_orders_btcusd"),
            ack("live_trades_btcusd"),
            order("k7", "k5"),  # the first message of a new connection has no predecessor
            order("k8", "k7"),
            order("k9", None),  # a null predecessor in mid-stream: the venue restarted
        ]
    )
    records, stats, fetched = run(monkeypatch, [first, second], ["btcusd"])
    got = [x for x in shape(records) if x[0] != "rest"]
    assert got == [
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "e1"),
        ("ws", None, "bts:request_reconnect"),
        ("gap", None, "reconnect"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "k7"),
        ("ws", None, "k8"),
        ("gap", "btcusd", "chain_break"),
        ("ws", None, "k9"),
    ]
    assert (stats["connections"], stats["gaps"], stats["chain_breaks"]) == (2, 1, 1)
    assert len(first.sent) == 2 and len(second.sent) == 2
    assert fetched == ["btcusd"] * 3  # a sync per connection, one for the break


def test_stop_hook_ends_the_session_early(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "connect", FakeConnect([FakeWS([ack("live_orders_btcusd")])]))
    monkeypatch.setattr(live, "SYNC_WAITS_S", (0.0,))
    records: list[dict[str, Any]] = []
    started = now_us()
    stats = asyncio.run(
        live.run_live(["btcusd"], records.append, started + 8_000_000, stop=lambda: len(records) >= 1)
    )
    assert now_us() - started < 4_000_000 and stats["connections"] == 1 and len(records) == 1


def test_a_message_the_parser_refuses_is_recorded_behind_a_gap_and_the_pair_resyncs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = FakeWS(
        [
            *(ack(f"live_{k}_{p}") for p in ("btcusd", "ethusd") for k in ("orders", "trades")),
            order("e1", "e0"),
            order("e2", "e1", price="49744.61063961"),  # 8 decimals on a 2-decimal pair
            order("e3", "e2"),
            order("x1", "x0", "ethusd"),
        ]
    )
    records, stats, fetched = run(monkeypatch, [ws], ["btcusd", "ethusd"])
    got = [x for x in shape(records) if x[0] != "rest"][4:]
    assert got == [
        ("ws", None, "e1"),
        ("gap", "btcusd", "parse_error"),
        ("ws", None, "e2"),  # still recorded, so the raw record stays whole
        ("ws", None, "e3"),
        ("ws", None, "x1"),
    ]
    assert sorted(fetched) == ["btcusd", "btcusd", "ethusd"]
    assert stats["parse_errors"] == 1 and stats["chain_breaks"] == 0 and stats["gaps"] == 0


def test_a_run_of_refused_messages_does_not_flood_the_rest_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = [order(f"e{i + 1}", f"e{i}", price="1.23456") for i in range(200)]
    ws = FakeWS([ack("live_orders_btcusd"), ack("live_trades_btcusd"), *bad])
    # each snapshot round takes 0.1 s here; the 200 messages arrive within a few milliseconds
    records, stats, fetched = run(monkeypatch, [ws], ["btcusd"], seconds=0.6, sync_waits=(0.1,))
    assert stats["parse_errors"] == 200
    assert [x for x in shape(records) if x[0] == "gap"] == [("gap", "btcusd", "parse_error")] * 200
    # the round in flight when they arrived, and one more after it: 2 snapshots, not 201
    assert fetched == ["btcusd"] * 2 and stats["snapshots"] == 2


class QuietWS(FakeWS):
    """A socket whose list holds messages and ``None`` for one receive that times out; after
    the list it stays silent. More than ``limit`` timeouts in all means the client never gave
    the connection up."""

    def __init__(self, script: list[str | None], limit: int = 60) -> None:
        super().__init__([])
        self.script = list(script)
        self.timeouts = 0
        self.limit = limit

    async def recv(self) -> str:
        await asyncio.sleep(0)
        item = self.script.pop(0) if self.script else None
        if item is None:
            self.timeouts += 1
            assert self.timeouts <= self.limit, "silent for good and still connected"
            raise TimeoutError
        return item


def test_a_silent_connection_is_given_up_after_60_seconds_and_a_message_restarts_the_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    quiet: list[str | None] = [None] * 11  # 11 receives of 5 s each: 55 s of silence
    first = QuietWS(
        [
            ack("live_orders_btcusd"),
            ack("live_trades_btcusd"),
            *quiet,
            order("e1", "e0"),
            *quiet,
            order("e2", "e1"),
        ]
    )
    second = FakeWS([ack("live_orders_btcusd"), ack("live_trades_btcusd"), order("k1", "k0")])
    monkeypatch.setattr(live, "connect", FakeConnect([first, second]))
    monkeypatch.setattr(live, "SYNC_WAITS_S", (0.0,))

    async def fake_fetch(client: Any, pair: str) -> str:
        return json.dumps({"microtimestamp": "1", "bids": [], "asks": []})

    monkeypatch.setattr(live, "fetch_book", fake_fetch)
    records: list[dict[str, Any]] = []

    def stop() -> bool:
        return any(r["c"] == "ws" and '"k1"' in r["m"] for r in records)

    stats = asyncio.run(live.run_live(["btcusd"], records.append, now_us() + 3_600_000_000, stop=stop))
    got = [x for x in shape(records) if x[0] != "rest"]
    assert got == [
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "e1"),  # 55 s of silence before it: still connected
        ("ws", None, "e2"),  # and 55 s more: the count started again at e1
        ("gap", None, "reconnect"),  # then 60 s with nothing
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "bts:subscription_succeeded"),
        ("ws", None, "k1"),
    ]
    assert first.timeouts == 11 + 11 + 12  # the twelfth silent 5 s in a row ends the connection
    assert (stats["connections"], stats["gaps"]) == (2, 1)


def test_live_command_marks_a_session_whose_client_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from market_maker import main
    from market_maker.score import load_session

    async def boom(pairs: Any, on_record: Any, stop_at_us: int, **kw: Any) -> dict[str, int]:
        raise RuntimeError("socket library fell over")

    async def fine(pairs: Any, on_record: Any, stop_at_us: int, **kw: Any) -> dict[str, int]:
        return {"connections": 1}

    bad, good = tmp_path / "bad.jsonl", tmp_path / "good.jsonl"
    monkeypatch.setattr(live, "run_live", boom)
    with pytest.raises(RuntimeError):
        main(["live", "--minutes", "1", "--out", str(bad), "--pairs", "btcusd"])
    s = load_session(bad)
    assert s is not None and s.end_reason == "error" and not s.complete
    monkeypatch.setattr(live, "run_live", fine)
    assert main(["live", "--minutes", "1", "--out", str(good), "--pairs", "btcusd"]) == 0
    s = load_session(good)
    assert s is not None and s.end_reason == "end" and s.complete


def test_a_rest_body_that_is_not_a_book_is_fetched_again_and_never_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error page served with status 200, a body cut off, a book with a price off the grid:
    the session would refuse each and end. The client treats them as failed fetches."""
    bad = (
        json.dumps({"status": "error", "reason": "try again"}),
        '{"microtimestamp": "1", "bids": [',
        json.dumps({"microtimestamp": "1", "bids": [["49744.61063961", "1.0", "7"]], "asks": []}),
    )
    ws = FakeWS([ack("live_orders_btcusd"), ack("live_trades_btcusd")])
    records, stats, fetched = run(monkeypatch, [ws], ["btcusd"], bad_bodies=bad)
    rest = [r for r in records if r["c"] == "rest"]
    assert len(fetched) == 4 and stats["rest_errors"] == 3 and stats["snapshots"] == 1
    assert [json.loads(r["m"]) for r in rest] == [{"microtimestamp": "1", "bids": [], "asks": []}]
    assert live.REST_RETRY_S == 0.0  # patched here; the default is checked below


def test_client_stats_count_order_messages_the_chain_could_not_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_id = json.dumps({**json.loads(order("x", None)), "event_id": None})
    ws = FakeWS([ack("live_orders_btcusd"), ack("live_trades_btcusd"), order("e1", None), no_id, no_id])
    records, stats, _ = run(monkeypatch, [ws], ["btcusd"])
    assert stats["chain_unchecked"] == 2 and stats["chain_breaks"] == 0
    assert not [r for r in records if r["c"] == "gap" and r["m"] == "chain_break"]


def test_rest_retry_wait_default() -> None:
    assert live.REST_RETRY_S == 2.0
