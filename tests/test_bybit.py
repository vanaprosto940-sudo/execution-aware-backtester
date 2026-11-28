"""Fixture coverage for the public Bybit V5 adapter."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import httpx
import pytest

from exec_backtest.bybit import (
    REST_URL,
    Announcement,
    BybitError,
    BybitPublicStream,
    BybitREST,
    Disconnect,
    MarketEvent,
    MarketUpdate,
    Trade,
    exchange_time,
    subscription_groups,
)

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


def instrument(symbol: str, **overrides: str) -> dict:
    return {
        "symbol": symbol,
        "status": "Trading",
        "contractType": "LinearPerpetual",
        "settleCoin": "USDT",
        "priceFilter": {"tickSize": "0.10"},
        "lotSizeFilter": {
            "qtyStep": "0.001",
            "minOrderQty": "0.002",
            "minNotionalValue": "5",
            "maxMktOrderQty": "10",
        },
        "leverageFilter": {"minLeverage": "1", "maxLeverage": "25", "leverageStep": "0.01"},
        "fundingInterval": 480,
        "lowerFundingRate": "-0.003",
        "upperFundingRate": "0.003",
        **overrides,
    }


def test_instruments_follow_cursor_and_filter_by_contract() -> None:
    requests: list[httpx.Request] = []
    clock = iter([NOW, NOW + timedelta(seconds=1)])

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.url.path == "/v5/market/instruments-info"
        assert request.url.params["category"] == "linear"
        if "cursor" not in request.url.params:
            rows = [
                instrument("BTCUSDT"),
                instrument("XUSDC", settleCoin="USDC"),
                instrument("XYUSDT", status="PreLaunch"),
            ]
            cursor = "abc123"
        else:
            assert request.url.params["cursor"] == "abc123"
            rows = [instrument("ETHUSDT"), instrument("JANUSDT", contractType="LinearFutures")]
            cursor = ""
        return httpx.Response(
            200, json={"retCode": 0, "result": {"list": rows, "nextPageCursor": cursor}}
        )

    async def check() -> None:
        async with httpx.AsyncClient(
            base_url=REST_URL, transport=httpx.MockTransport(respond)
        ) as client:
            result = await BybitREST(client, clock=lambda: next(clock)).instruments()
        assert list(result) == ["BTCUSDT", "ETHUSDT"]
        assert result["BTCUSDT"].received_at == NOW
        assert result["ETHUSDT"].received_at == NOW + timedelta(seconds=1)
        btc = result["BTCUSDT"]
        assert (btc.tick_size, btc.qty_step, btc.min_qty, btc.min_notional, btc.max_market_qty) == (
            Decimal("0.10"),
            Decimal("0.001"),
            Decimal("0.002"),
            Decimal(5),
            Decimal(10),
        )
        assert btc.funding_interval_minutes == 480
        assert btc.lower_funding_rate == Decimal("-0.003")

    asyncio.run(check())
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"retCode": 0, "result": {"list": [], "nextPageCursor": "same"}}, "repeated"),
        ({"retCode": 10006, "retMsg": "Too many visits"}, "10006"),
        ({"retCode": 0, "result": {}}, "invalid result"),
        ([], "invalid response"),
    ],
)
def test_rest_rejects_invalid_or_repeated_pages(payload: object, message: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def check() -> None:
        async with httpx.AsyncClient(
            base_url=REST_URL, transport=httpx.MockTransport(respond)
        ) as client:
            with pytest.raises(BybitError, match=message):
                await BybitREST(client).instruments()

    asyncio.run(check())


def test_announcements_preserve_first_receipt_and_record_edits() -> None:
    clock: list[datetime] = [NOW]
    initial = {
        "type": {"key": "new_crypto"},
        "url": "https://announcements.bybit.com/example/new",
        "title": "Bybit Lists ABCUSDT",
        "description": "Trading starts Nov 29, 2026 at 3:30 PM (UTC). Deposits open 2026-11-29 10:00 UTC.",
        "tags": ["Derivatives", "Listing"],
        "dateTimestamp": 1_790_000_000_000,
        "publishTime": 1_790_000_001_000,
        "startDateTimestamp": 1_790_000_000_000,
    }
    delist = {
        "type": {"key": "delistings"},
        "url": "https://announcements.bybit.com/example/end",
        "title": "Bybit delists XYZUSDT at 2026-11-30 00:00 (UTC)",
        "description": "",
        "dateTimestamp": 0,
        "tags": [],
    }
    rows = {"new_crypto": [initial], "delistings": [delist]}

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v5/announcements/index"
        assert request.url.params["locale"] == "en-US"
        return httpx.Response(
            200, json={"retCode": 0, "result": {"list": rows[request.url.params["type"]]}}
        )

    async def check() -> None:
        async with httpx.AsyncClient(
            base_url=REST_URL, transport=httpx.MockTransport(respond)
        ) as client:
            api = BybitREST(client, clock=lambda: clock[0].astimezone(timezone(timedelta(hours=3))))
            first = [a async for a in api.poll_announcements()]
            assert len(first) == 2
            new, end = first
            assert new.first_received_at == NOW and new.first_received_at.tzinfo is UTC
            assert new.announcement_at == exchange_time(initial["dateTimestamp"])
            assert new.published_at == exchange_time(initial["publishTime"])
            assert new.scheduled_at == datetime(2026, 11, 29, 15, 30, tzinfo=UTC)
            assert end.scheduled_at == datetime(2026, 11, 30, 0, 0, tzinfo=UTC)
            assert end.announcement_at is None

            clock[0] += timedelta(minutes=1)
            initial["tags"].reverse()
            assert [a async for a in api.poll_announcements()] == []

            initial["description"] = "Trading starts 2026-11-30T19:00:00Z."
            revised: list[Announcement] = [a async for a in api.poll_announcements()]
            assert len(revised) == 1
            assert revised[0].url == new.url and revised[0].version != new.version
            assert revised[0].first_received_at == clock[0]
            assert revised[0].scheduled_at == datetime(2026, 11, 30, 19, 0, tzinfo=UTC)

            api = BybitREST(client, seen_announcements=[revised[0].version, end.version])
            assert [a async for a in api.poll_announcements()] == []

            initial["description"] = "Trading starts February 30 2026 at 9:30 UTC."
            invalid = [a async for a in api.poll_announcements()]
            assert invalid[0].scheduled_at is None

    asyncio.run(check())


def test_subscription_groups_are_bounded_complete_and_stable() -> None:
    symbols = ["BTCUSDT", "ETHUSDT", "BTCUSDT"]
    groups = subscription_groups(symbols, max_args_chars=75)
    topics = [topic for group in groups for topic in group]
    assert len(groups) > 1
    assert len(topics) == len(set(topics)) == 6
    assert all(len(json.dumps(group, separators=(",", ":"))) <= 75 for group in groups)
    assert all(len({topic.rsplit(".", 1)[1] for topic in group}) == 1 for group in groups)
    assert topics[0] == "publicTrade.BTCUSDT"
    with pytest.raises(ValueError, match="exceeds"):
        subscription_groups(symbols, max_args_chars=5)
    with pytest.raises(ValueError, match="Invalid Bybit symbol"):
        subscription_groups(["BTC.USDT"])
    with pytest.raises(ValueError, match="must be between"):
        subscription_groups(symbols, max_args_chars=1)


def trade_frame(symbol: str, trade_id: str = "shared") -> str:
    return json.dumps(
        {
            "topic": f"publicTrade.{symbol}",
            "type": "snapshot",
            "ts": 1005,
            "data": [
                {
                    "s": symbol,
                    "i": trade_id,
                    "S": "Buy",
                    "v": "0.5",
                    "p": "1.125",
                    "T": 1000,
                    "BT": True,
                    "RPI": False,
                    "seq": 15,
                }
            ],
        }
    )


class FakeSocket:
    def __init__(self, frames: list[str | Exception]) -> None:
        self.frames = deque(frames)
        self.sent: list[str] = []

    async def send(self, message: str) -> None:
        self.sent.append(message)

    async def recv(self) -> str:
        if not self.frames:
            await asyncio.Future[None]()
        frame = self.frames.popleft()
        if isinstance(frame, Exception):
            raise frame
        return frame


def test_stream_reconnects_and_deduplicates_by_symbol_and_trade_id() -> None:
    first = FakeSocket(
        ['{"op":"subscribe","success":true}', trade_frame("BTCUSDT"), OSError("lost socket")]
    )
    book = json.dumps(
        {
            "topic": "orderbook.50.ETHUSDT",
            "type": "snapshot",
            "ts": 1210,
            "cts": 1200,
            "data": {"s": "ETHUSDT", "b": [["1", "2"]], "a": [["2", "4"]], "u": 56, "seq": 58},
        }
    )
    second = FakeSocket([trade_frame("BTCUSDT"), trade_frame("ETHUSDT"), book, "{invalid json"])
    sockets = iter([first, second])
    pauses: list[float] = []

    @asynccontextmanager
    async def open_socket() -> AsyncIterator[FakeSocket]:
        yield next(sockets)

    async def check() -> None:
        result: list[MarketEvent] = []
        stop = asyncio.Event()

        async def pause(delay: float) -> None:
            pauses.append(delay)
            if len(pauses) == 2:
                await asyncio.Future[None]()

        def receive(event: MarketEvent) -> None:
            result.append(event)
            if len(result) == 5:
                stop.set()

        stream = BybitPublicStream(connect_socket=open_socket, clock=lambda: NOW, sleep=pause)
        task = asyncio.create_task(stream.run(["BTCUSDT", "ETHUSDT"], receive))
        try:
            await asyncio.wait_for(stop.wait(), timeout=2)
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

        assert [event.kind for event in result] == [
            "trade",
            "disconnect",
            "trade",
            "orderbook",
            "disconnect",
        ]
        btc, offline, eth, update, malformed = result
        assert isinstance(btc, Trade) and isinstance(eth, Trade)
        assert btc.symbol == "BTCUSDT" and eth.symbol == "ETHUSDT"
        assert (btc.trade_id, eth.trade_id) == ("shared", "shared")
        assert btc.exchange_at == exchange_time(1000)
        assert btc.message_at == exchange_time(1005)
        assert btc.received_at == NOW and btc.block_trade is True and btc.rpi is False
        assert isinstance(offline, Disconnect) and offline.reason == "lost socket"
        assert isinstance(update, MarketUpdate) and update.matching_at == exchange_time(1200)
        assert update.sequence == 58 and update.data["u"] == 56
        assert isinstance(malformed, Disconnect) and "Malformed Bybit frame" in malformed.reason

    asyncio.run(check())
    assert pauses == [2, 4]
    assert first.sent == second.sent and json.loads(first.sent[0])["op"] == "subscribe"


def test_receive_requires_timezone_and_rejection_surfaces() -> None:
    async def check() -> None:
        socket = FakeSocket(['{"op":"subscribe","success":false,"ret_msg":"no such topic"}'])

        @asynccontextmanager
        async def open_socket() -> AsyncIterator[FakeSocket]:
            yield socket

        with pytest.raises(ExceptionGroup) as error:
            await BybitPublicStream(connect_socket=open_socket).run(["BTCUSDT"], lambda _: None)
        assert isinstance(error.value.exceptions[0], BybitError)
        assert "no such topic" in str(error.value.exceptions[0])

        async with httpx.AsyncClient(
            base_url=REST_URL,
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
        ) as client:
            with pytest.raises(ValueError, match="timezone-aware"):
                await BybitREST(client, clock=lambda: NOW.replace(tzinfo=None)).instruments()

    asyncio.run(check())
