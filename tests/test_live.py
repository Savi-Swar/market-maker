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


def ack(channel: str) -> str:
    return json.dumps({"event": "bts:subscription_succeeded", "channel": channel, "data": {}})


def order(eid: str, pre: str | None, pair: str = "btcusd") -> str:
    m = {"event": "order_created", "channel": f"live_orders_{pair}", "event_id": eid, "pre_event_id": pre}
    return json.dumps({**m, "data": {}})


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
    monkeypatch: pytest.MonkeyPatch, sockets: list[FakeWS], pairs: list[str], seconds: float = 0.5
) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    fetched: list[str] = []

    async def fake_fetch(client: Any, pair: str) -> str:
        fetched.append(pair)
        return json.dumps({"microtimestamp": "1", "bids": [], "asks": []})

    monkeypatch.setattr(live, "connect", FakeConnect(sockets))
    monkeypatch.setattr(live, "fetch_book", fake_fetch)
    monkeypatch.setattr(live, "SYNC_WAITS_S", (0.0,))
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
