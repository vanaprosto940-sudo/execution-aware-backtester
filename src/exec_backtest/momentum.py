"""Arrival-time features for the price/volume control and trade-flow variant."""

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from exec_backtest.bybit import Disconnect, MarketUpdate, Trade
from exec_backtest.market_archive import Gap, RecordedEvent
from exec_backtest.market_book import Book
from exec_backtest.paper_execution import ZERO


@dataclass(frozen=True, slots=True)
class Features:
    first_ordinal: int
    last_ordinal: int
    return_bps: Decimal
    spread_bps: Decimal
    gross_notional: Decimal
    signed_fraction: Decimal


class MomentumWindow:
    def __init__(self, duration: timedelta) -> None:
        self.duration = duration
        self.books: dict[str, deque[tuple[datetime, int, int, Decimal]]] = defaultdict(deque)
        self.trades: dict[str, deque[tuple[datetime, Decimal]]] = defaultdict(deque)

    def _reset(self, symbols: tuple[str, ...]) -> None:
        for symbol in symbols or tuple(self.books):
            self.books.pop(symbol, None)
            self.trades.pop(symbol, None)

    def observe(self, record: RecordedEvent, now: datetime, book: Book | None) -> Features | None:
        event = record.event
        if isinstance(event, Gap) and event.scope == "market":
            self._reset(event.symbols)
        elif isinstance(event, Disconnect):
            self._reset(tuple(topic.rsplit(".", 1)[1] for topic in event.topics))
        elif isinstance(event, Trade) and event.symbol in self.books:
            if not (event.block_trade or event.rpi):
                notional = event.price * event.quantity * (1 if event.side == "Buy" else -1)
                trades = self.trades[event.symbol]
                trades.append((now, notional))
                while trades and trades[0][0] < now - self.duration:
                    trades.popleft()
        elif isinstance(event, MarketUpdate):
            if book is None:
                self._reset((event.symbol,))
            elif event.kind == "orderbook":
                if event.update_type == "snapshot" and book.update_id == 1:
                    self._reset((event.symbol,))
                return self._features(record, now, book)
        return None

    def _features(self, record: RecordedEvent, now: datetime, book: Book) -> Features | None:
        samples = self.books[book.symbol]
        if samples and samples[-1][2] == book.update_id:
            return None
        bid, ask = book.bids[0][0], book.asks[0][0]
        mid = (bid + ask) / 2
        samples.append((now, record.ordinal, book.update_id, mid))
        cutoff = now - self.duration
        while len(samples) >= 2 and samples[1][0] <= cutoff:
            samples.popleft()
        if samples[0][0] > cutoff:
            return None
        trades = self.trades[book.symbol]
        while trades and trades[0][0] < cutoff:
            trades.popleft()
        gross = sum((abs(value) for _, value in trades), ZERO)
        return Features(
            samples[0][1],
            record.ordinal,
            (mid / samples[0][3] - 1) * 10_000,
            (ask - bid) / mid * 10_000,
            gross,
            sum((value for _, value in trades), ZERO) / gross if gross else ZERO,
        )
