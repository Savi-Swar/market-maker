"""Live Bitstamp client: public WebSocket + REST snapshots, no account, no keys, no orders.

Produces recorder lines (see recorder.py) and hands each one to a callback as it arrives.
Per connection: subscribe to each pair's orders and trades channels; once both subscriptions
are confirmed, fetch the order-level REST snapshot (the sequencer replays buffered events on
top of it). On a disconnect or ``bts:request_reconnect`` a gap line is emitted and the
connection is rebuilt. A book-check snapshot is fetched every ``check_s`` seconds.

Missed messages: the orders channels chain each message to the one before (``ChainCheck``).
A break emits a gap line for that pair, before the message that revealed it, and a new sync
snapshot is fetched; the session drops every paper order of that pair, as for any gap.
A message the parser refuses is handled the same way (gap line ``parse_error``), and it is
still recorded. However many breaks or refused messages arrive, a pair has one snapshot
round in flight and at most one more waiting, so the REST endpoint is never flooded.

``stop`` (optional) is polled between messages; when it returns True the client returns as at
``stop_at_us``. The recorder uses it to stop on battery power, a closed lid or a full disk.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from market_maker.bitstamp import (
    PAIRS,
    PARSE_ERRORS,
    REST_BOOK_URL,
    WS_URL,
    ChainCheck,
    PairSpec,
    channel_pair,
    parse_snapshot,
    parses,
    subscribe_messages,
)
from market_maker.recorder import now_us

OnRecord = Callable[[dict[str, Any]], None]
REST_RETRY_S = 2.0  # wait after the n-th failed fetch: n times this
SYNC_WAITS_S = (3.0, 3.0, 6.0, 12.0, 24.0)  # cumulative 3, 6, 12, 24, 48 s after subscribing
USER_AGENT = "market-maker-research/0.1 (paper trading study; public data only)"


def book_parses(body: str, spec: PairSpec | None) -> bool:
    """False for a REST body the snapshot parser refuses."""
    if spec is None:
        return True
    try:
        parse_snapshot(json.loads(body), spec)
    except PARSE_ERRORS:
        return False
    return True


async def fetch_book(client: httpx.AsyncClient, pair: str) -> str:
    r = await client.get(REST_BOOK_URL.format(pair=pair), timeout=30)
    r.raise_for_status()
    return r.text


async def run_live(
    pairs: list[str],
    on_record: OnRecord,
    stop_at_us: int,
    check_s: float = 900.0,
    stop: Callable[[], bool] | None = None,
) -> dict[str, int]:
    stats = {
        "connections": 0,
        "gaps": 0,
        "snapshots": 0,
        "checks": 0,
        "rest_errors": 0,
        "chain_checked": 0,
        "chain_breaks": 0,
        "parse_errors": 0,
    }
    chain = ChainCheck()
    specs = {p: PAIRS[p] for p in pairs if p in PAIRS}

    def done() -> bool:
        return now_us() >= stop_at_us or (stop is not None and stop())

    async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}) as client:

        async def sync_snapshots(pair: str) -> None:
            # The REST book is about a second old when it arrives; the sequencer refuses one
            # that predates the stream, so try a few times with growing waits.
            for wait in SYNC_WAITS_S:
                await asyncio.sleep(wait)
                await snapshot(pair, "rest")

        async def snapshot(pair: str, kind: str) -> None:
            for attempt in range(5):
                try:
                    body = await fetch_book(client, pair)
                    if not book_parses(body, specs.get(pair)):
                        # an error page with status 200, a cut-off body: a failed fetch, tried
                        # again, and never recorded (the session would refuse it and end)
                        raise httpx.DecodingError("REST body is not a book")
                    on_record({"r": now_us(), "c": kind, "pair": pair, "m": body})
                    stats["snapshots" if kind == "rest" else "checks"] += 1
                    return
                except (httpx.HTTPError, OSError):
                    stats["rest_errors"] += 1
                    await asyncio.sleep(REST_RETRY_S * (attempt + 1))

        async def checker() -> None:
            while True:
                await asyncio.sleep(check_s)
                for p in pairs:
                    await snapshot(p, "check")

        tasks: list[asyncio.Task[None]] = []
        syncing: dict[str, asyncio.Task[None]] = {}
        again: set[str] = set()

        async def sync_rounds(pair: str) -> None:
            while True:
                again.discard(pair)
                await sync_snapshots(pair)
                if pair not in again:
                    return

        def request_sync(pair: str) -> None:
            t = syncing.get(pair)
            if t is not None and not t.done():
                again.add(pair)  # one more round when the running one ends
                return
            syncing[pair] = asyncio.create_task(sync_rounds(pair))
            tasks.append(syncing[pair])

        check_task = asyncio.create_task(checker())
        try:
            async for ws in connect(WS_URL, max_size=2**24, ping_interval=20, open_timeout=20):
                stats["connections"] += 1
                chain.reset()
                confirmed: dict[str, int] = {p: 0 for p in pairs}
                tasks.clear()
                syncing.clear()
                again.clear()
                try:
                    for p in pairs:
                        for m in subscribe_messages(p):
                            await ws.send(m)
                    silent_s = 0.0
                    while True:
                        if done():
                            return stats
                        left = (stop_at_us - now_us()) / 1e6
                        wait = max(0.05, min(left, 5.0))
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=wait)
                        except TimeoutError:
                            silent_s += wait
                            if done():
                                return stats
                            if silent_s >= 60:  # a live feed is never silent this long
                                raise ConnectionClosed(None, None) from None
                            continue
                        silent_s = 0.0
                        text = raw if isinstance(raw, str) else raw.decode()
                        msg = json.loads(text)
                        why = "chain_break" if chain.broke(msg) else None
                        if why is None and not parses(msg, specs):
                            why = "parse_error"
                            stats["parse_errors"] += 1
                        if why is not None:
                            cp = channel_pair(msg.get("channel", ""))
                            on_record({"r": now_us(), "c": "gap", "pair": cp, "m": why})
                            if cp is not None and cp in confirmed:
                                request_sync(cp)
                        on_record({"r": now_us(), "c": "ws", "m": text})
                        ev = msg.get("event")
                        if ev == "bts:subscription_succeeded":
                            cp = channel_pair(msg.get("channel", ""))
                            if cp is not None and cp in confirmed:
                                confirmed[cp] += 1
                                if confirmed[cp] == 2:
                                    request_sync(cp)
                        elif ev == "bts:request_reconnect":
                            break
                except (ConnectionClosed, OSError):
                    pass
                finally:
                    for t in tasks:
                        t.cancel()
                stats["gaps"] += 1
                on_record({"r": now_us(), "c": "gap", "pair": None, "m": "reconnect"})
                if done():
                    return stats
        finally:
            check_task.cancel()
            stats["chain_checked"] = sum(chain.checked.values())
            stats["chain_breaks"] = sum(chain.breaks.values())
            stats["chain_unchecked"] = sum(chain.unchecked.values())
    return stats
