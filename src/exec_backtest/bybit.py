"""Read-only Bybit V5 linear perpetual instruments, news, and market streams."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException

REST_URL = "https://api.bybit.com"
LINEAR_WS_URL = "wss://stream.bybit.com/v5/public/linear"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT")
ANNOUNCEMENT_TYPES = ("new_crypto", "delistings")
TOPIC_PREFIXES = ("publicTrade", "tickers", "orderbook.50")
MAX_ARGS_CHARS = 21_000
HEARTBEAT_SECONDS = 20

JsonObject = dict[str, Any]
Clock = Callable[[], datetime]


class BybitError(RuntimeError):
    """A public Bybit request or subscription failed."""


class Instrument(BaseModel):
    kind: Literal["instrument"] = "instrument"
    source: Literal["bybit"] = "bybit"
    symbol: str
    status: Literal["Trading"] = "Trading"
    contract_type: Literal["LinearPerpetual"] = "LinearPerpetual"
    settle_coin: Literal["USDT"] = "USDT"
    tick_size: Decimal
    qty_step: Decimal
    min_qty: Decimal
    min_notional: Decimal
    max_market_qty: Decimal | None = None
    min_leverage: Decimal
    max_leverage: Decimal
    leverage_step: Decimal
    funding_interval_minutes: int
    lower_funding_rate: Decimal | None
    upper_funding_rate: Decimal | None
    received_at: datetime
    raw: JsonObject


class Announcement(BaseModel):
    kind: Literal["announcement"] = "announcement"
    source: Literal["bybit"] = "bybit"
    category: str
    url: str
    title: str
    description: str
    tags: list[str]
    announcement_at: datetime | None
    published_at: datetime | None
    scheduled_at: datetime | None
    first_received_at: datetime
    version: str
    raw: JsonObject


class Trade(BaseModel):
    kind: Literal["trade"] = "trade"
    source: Literal["bybit"] = "bybit"
    symbol: str
    trade_id: str
    side: Literal["Buy", "Sell"]
    price: Decimal
    quantity: Decimal
    block_trade: bool | None
    rpi: bool | None
    sequence: int | None
    exchange_at: datetime
    message_at: datetime
    received_at: datetime
    raw: JsonObject


class MarketUpdate(BaseModel):
    kind: Literal["ticker", "orderbook"]
    source: Literal["bybit"] = "bybit"
    symbol: str
    topic: str
    update_type: Literal["snapshot", "delta"]
    exchange_at: datetime
    matching_at: datetime | None
    sequence: int | None
    received_at: datetime
    data: JsonObject


class Disconnect(BaseModel):
    kind: Literal["disconnect"] = "disconnect"
    source: Literal["bybit"] = "bybit"
    topics: tuple[str, ...]
    received_at: datetime
    reason: str


MarketEvent = Trade | MarketUpdate | Disconnect


def utc_now() -> datetime:
    return datetime.now(UTC)


def _receive_time(clock: Clock) -> datetime:
    value = clock()
    if value.utcoffset() is None:
        raise ValueError("The receive clock must return a timezone-aware datetime")
    return value.astimezone(UTC)


def exchange_time(milliseconds: int | str) -> datetime:
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=int(milliseconds))


def _optional_time(milliseconds: int | str | None) -> datetime | None:
    return None if milliseconds in (None, "", "0", 0) else exchange_time(int(milliseconds))


_SCHEDULE = re.compile(
    r"\b(?P<date>\d{4}-\d{2}-\d{2}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
    r"\s*(?:T|,|at\s+)?\s*(?P<hour>\d{1,2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2}))?\s*(?P<meridian>[AP]M)?\s*(?:\(UTC\)|UTC\b|Z\b)",
    re.IGNORECASE,
)
_SCHEDULE_ACTION = {
    "new_crypto": re.compile(r"\b(?:list(?:s|ed|ing)?|trading (?:time|starts?|opens?))\b", re.I),
    "delistings": re.compile(r"\b(?:delist(?:s|ed|ing)?|trading (?:ends?|closes?|stops?))\b", re.I),
}
_OTHER_EVENT = re.compile(r"\b(?:deposits?|withdrawals?|campaign)\b", re.IGNORECASE)
_MONTHS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
    )
}


def _schedule_datetime(match: re.Match[str]) -> datetime:
    date_text = match["date"]
    if date_text[0].isdigit():
        year, month, day = map(int, date_text.split("-"))
    else:
        month_text, day_text, year_text = date_text.replace(",", "").split()
        year, month, day = int(year_text), _MONTHS.get(month_text[:3].lower(), 0), int(day_text)
    hour = int(match["hour"])
    if meridian := match["meridian"]:
        if not 1 <= hour <= 12:
            raise ValueError("Invalid 12-hour time")
        hour = hour % 12 + (12 if meridian.upper() == "PM" else 0)
    return datetime(
        year, month, day, hour, int(match["minute"]), int(match["second"] or 0), tzinfo=UTC
    )


def _scheduled_time(category: str, title: str, description: str) -> datetime | None:
    # Bybit's start/end timestamps are defined for the latest_activities category.
    times: set[datetime] = set()
    for text in (title, description):
        for match in _SCHEDULE.finditer(text):
            clause = re.split(r"(?<=[.!?])\s+|[\n;]", text[: match.start()])[-1]
            action = _SCHEDULE_ACTION[category].search(clause)
            if action and not _OTHER_EVENT.search(clause[action.end() :]):
                try:
                    times.add(_schedule_datetime(match))
                except ValueError:
                    continue
    return times.pop() if len(times) == 1 else None


class BybitREST:
    """Public reads using a caller-owned async HTTP client."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        clock: Clock = utc_now,
        seen_announcements: Iterable[str] = (),
    ) -> None:
        self._client = client
        self._clock = clock
        self._announcement_versions = set(seen_announcements)

    async def _get(self, path: str, params: dict[str, str]) -> tuple[JsonObject, datetime]:
        response = await self._client.get(path, params=params)
        received_at = _receive_time(self._clock)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise BybitError(f"{path} returned an invalid response")
        if payload.get("retCode") != 0:
            raise BybitError(f"{path} returned {payload.get('retCode')}: {payload.get('retMsg')}")
        result = payload.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("list"), list):
            raise BybitError(f"{path} returned an invalid result")
        return result, received_at

    async def instruments(self) -> dict[str, Instrument]:
        """Fetch all active USDT-settled linear perpetuals with page receive times."""
        instruments: dict[str, Instrument] = {}
        params = {"category": "linear", "limit": "500"}
        seen_cursors: set[str] = set()
        while True:
            page, received_at = await self._get("/v5/market/instruments-info", params)
            for row in page["list"]:
                if (row["status"], row["contractType"], row["settleCoin"]) != (
                    "Trading",
                    "LinearPerpetual",
                    "USDT",
                ):
                    continue
                leverage = row["leverageFilter"]
                lot = row["lotSizeFilter"]
                instrument = Instrument(
                    symbol=row["symbol"],
                    tick_size=row["priceFilter"]["tickSize"],
                    qty_step=lot["qtyStep"],
                    min_qty=lot["minOrderQty"],
                    min_notional=lot["minNotionalValue"],
                    max_market_qty=lot.get("maxMktOrderQty") or None,
                    min_leverage=leverage["minLeverage"],
                    max_leverage=leverage["maxLeverage"],
                    leverage_step=leverage["leverageStep"],
                    funding_interval_minutes=row["fundingInterval"],
                    lower_funding_rate=row.get("lowerFundingRate") or None,
                    upper_funding_rate=row.get("upperFundingRate") or None,
                    received_at=received_at,
                    raw=row,
                )
                instruments[instrument.symbol] = instrument
            cursor = page.get("nextPageCursor")
            if not cursor:
                return instruments
            if not isinstance(cursor, str) or cursor in seen_cursors:
                raise BybitError("instruments-info returned an invalid or repeated nextPageCursor")
            seen_cursors.add(cursor)
            params["cursor"] = cursor

    async def poll_announcements(self) -> AsyncIterator[Announcement]:
        """Yield newly observed versions from the latest page of each category."""
        for category in ANNOUNCEMENT_TYPES:
            page, received_at = await self._get(
                "/v5/announcements/index",
                {"locale": "en-US", "type": category, "page": "1", "limit": "20"},
            )
            for row in page["list"]:
                if row["type"]["key"] != category:
                    continue
                tags = sorted(row.get("tags") or [])
                canonical = json.dumps({**row, "tags": tags}, sort_keys=True, ensure_ascii=False)
                version = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                if version in self._announcement_versions:
                    continue
                title = row["title"]
                description = row.get("description") or ""
                event = Announcement(
                    category=category,
                    url=row["url"],
                    title=title,
                    description=description,
                    tags=tags,
                    announcement_at=_optional_time(row.get("dateTimestamp")),
                    published_at=_optional_time(row.get("publishTime")),
                    scheduled_at=_scheduled_time(category, title, description),
                    first_received_at=received_at,
                    version=version,
                    raw=row,
                )
                self._announcement_versions.add(version)
                yield event


def subscription_groups(
    symbols: Iterable[str], *, max_args_chars: int = MAX_ARGS_CHARS
) -> list[tuple[str, ...]]:
    """Keep a symbol's three topics on the same connection for gap recovery."""
    if not 2 <= max_args_chars <= MAX_ARGS_CHARS:
        raise ValueError(f"max_args_chars must be between 2 and {MAX_ARGS_CHARS}")
    groups: list[tuple[str, ...]] = []
    group: list[str] = []
    args_size = 2  # JSON brackets
    for symbol in dict.fromkeys(symbols):
        if not symbol or not symbol.isascii() or not symbol.isalnum():
            raise ValueError(f"Invalid Bybit symbol: {symbol!r}")
        topics = [f"{prefix}.{symbol}" for prefix in TOPIC_PREFIXES]
        topics_size = len(json.dumps(topics, separators=(",", ":"))) - 2
        if topics_size + 2 > max_args_chars:
            raise ValueError(f"Subscription for {symbol!r} exceeds the args limit")
        if args_size + bool(group) + topics_size > max_args_chars:
            groups.append(tuple(group))
            group, args_size = [], 2
        args_size += bool(group) + topics_size
        group.extend(topics)
    if group:
        groups.append(tuple(group))
    return groups


class WebSocket(Protocol):
    async def send(self, message: str) -> None: ...

    async def recv(self) -> str | bytes: ...


def _connect_linear() -> AbstractAsyncContextManager[WebSocket]:
    return connect(LINEAR_WS_URL, open_timeout=10, close_timeout=3, ping_interval=None)


def _market_events(
    topic: str, packet: JsonObject, received_at: datetime
) -> Iterator[Trade | MarketUpdate]:
    stream, symbol = topic.rsplit(".", 1)
    message_at = exchange_time(packet["ts"])
    if stream == "publicTrade":
        for row in packet["data"]:
            if row["s"] != symbol:
                raise ValueError("Trade symbol does not match its topic")
            yield Trade(
                symbol=symbol,
                trade_id=row["i"],
                side=row["S"],
                price=row["p"],
                quantity=row["v"],
                block_trade=row.get("BT"),
                rpi=row.get("RPI"),
                sequence=row.get("seq"),
                exchange_at=exchange_time(row["T"]),
                message_at=message_at,
                received_at=received_at,
                raw=row,
            )
        return
    data = packet["data"]
    if data.get("s", data.get("symbol", symbol)) != symbol:
        raise ValueError("Market update symbol does not match its topic")
    yield MarketUpdate(
        kind="ticker" if stream == "tickers" else "orderbook",
        symbol=symbol,
        topic=topic,
        update_type=packet["type"],
        exchange_at=message_at,
        matching_at=_optional_time(packet.get("cts")),
        sequence=packet.get("cs", data.get("seq")),
        received_at=received_at,
        data=data,
    )


class BybitPublicStream:
    """Reconnect public subscriptions independently and report observed gaps."""

    def __init__(
        self,
        *,
        connect_socket: Callable[[], AbstractAsyncContextManager[WebSocket]] = _connect_linear,
        clock: Clock = utc_now,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_args_chars: int = MAX_ARGS_CHARS,
        trade_id_limit: int = 100_000,
    ) -> None:
        if trade_id_limit < 1:
            raise ValueError("trade_id_limit must be positive")
        self._connect = connect_socket
        self._clock = clock
        self._sleep = sleep
        self._max_args_chars = max_args_chars
        self._trade_id_limit = trade_id_limit

    async def run(self, symbols: Iterable[str], emit: Callable[[MarketEvent], None]) -> None:
        """Deliver market events until cancelled."""
        seen: OrderedDict[tuple[str, str], None] = OrderedDict()
        async with asyncio.TaskGroup() as tasks:
            for topics in subscription_groups(symbols, max_args_chars=self._max_args_chars):
                tasks.create_task(self._forward(topics, emit, seen))

    async def _forward(
        self,
        topics: tuple[str, ...],
        emit: Callable[[MarketEvent], None],
        seen: OrderedDict[tuple[str, str], None],
    ) -> None:
        loop = asyncio.get_running_loop()
        subscription = json.dumps({"op": "subscribe", "args": topics}, separators=(",", ":"))
        delay = 2
        while True:
            started = loop.time()
            try:
                async with self._connect() as socket:
                    await socket.send(subscription)
                    next_ping = loop.time() + HEARTBEAT_SECONDS
                    last_received = loop.time()
                    while True:
                        now = loop.time()
                        if now - last_received >= HEARTBEAT_SECONDS * 2:
                            raise TimeoutError("No Bybit WebSocket response to heartbeat")
                        if now >= next_ping:
                            await socket.send('{"op":"ping"}')
                            next_ping = loop.time() + HEARTBEAT_SECONDS
                        try:
                            async with asyncio.timeout_at(next_ping):
                                raw = await socket.recv()
                        except TimeoutError:
                            continue
                        last_received = loop.time()
                        received_at = _receive_time(self._clock)
                        try:
                            packet = json.loads(raw)
                            if not isinstance(packet, dict):
                                raise ValueError("Expected a Bybit frame object")
                            if (
                                packet.get("op") == "subscribe"
                                and packet.get("success") is not True
                            ):
                                raise BybitError(f"Subscription rejected: {packet.get('ret_msg')}")
                            topic = packet.get("topic")
                            events = (
                                tuple(_market_events(topic, packet, received_at))
                                if isinstance(topic, str) and topic in topics
                                else ()
                            )
                        except (KeyError, TypeError, ValueError, OverflowError) as exc:
                            raise WebSocketException(f"Malformed Bybit frame: {exc}") from exc
                        for event in events:
                            if isinstance(event, Trade):
                                key = (event.symbol, event.trade_id)
                                if key in seen:
                                    continue
                                seen[key] = None
                                if len(seen) > self._trade_id_limit:
                                    seen.popitem(last=False)
                            emit(event)
            except (OSError, TimeoutError, WebSocketException) as error:
                if isinstance(error, InvalidStatus) and error.response.status_code in (
                    401,
                    403,
                    451,
                ):
                    raise BybitError(f"Public Bybit WebSocket access denied: {error}") from error
                emit(
                    Disconnect(
                        topics=topics, received_at=_receive_time(self._clock), reason=str(error)
                    )
                )
            if loop.time() - started >= HEARTBEAT_SECONDS:
                delay = 2
            await self._sleep(delay)
            delay = min(delay * 2, 30)
