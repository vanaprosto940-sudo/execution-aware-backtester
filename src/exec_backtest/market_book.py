"""Reconstruct Bybit L2 books from the original, ordered market updates."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal

from exec_backtest.bybit import Disconnect, MarketUpdate

Level = tuple[Decimal, Decimal]


class BookError(ValueError):
    """The current orderbook update cannot be safely applied."""


@dataclass(frozen=True, slots=True)
class Book:
    symbol: str
    bids: tuple[Level, ...]
    asks: tuple[Level, ...]
    update_id: int
    sequence: int
    received_at: datetime

    def fresh(self, now: datetime, max_age: timedelta) -> bool:
        return bool(self.bids and self.asks and timedelta(0) <= now - self.received_at <= max_age)


class OrderBooks:
    def __init__(self) -> None:
        self.books: dict[str, Book] = {}

    def invalidate(self, symbols: tuple[str, ...] = ()) -> None:
        if not symbols:
            self.books.clear()
        for symbol in symbols:
            self.books.pop(symbol, None)

    def disconnect(self, event: Disconnect) -> None:
        self.invalidate(tuple(topic.rsplit(".", 1)[1] for topic in event.topics))

    def update(self, event: MarketUpdate) -> Book | None:
        """Return a new book, or wait for a snapshot or skip a duplicate."""
        if event.kind != "orderbook":
            return None
        previous = self.books.get(event.symbol)
        try:
            book = self._apply(event, previous)
        except (KeyError, TypeError, ValueError, InvalidOperation) as exc:
            self.books.pop(event.symbol, None)
            raise BookError(f"{event.symbol}: {exc}") from exc
        if book is not None:
            self.books[event.symbol] = book
        return book

    @staticmethod
    def _apply(event: MarketUpdate, previous: Book | None) -> Book | None:
        update_id = event.data["u"]
        sequence = event.sequence
        if type(update_id) is not int or update_id < 1 or sequence is None or sequence < 0:
            raise ValueError("missing or invalid orderbook sequence")
        if event.update_type == "delta":
            if update_id == 1:
                raise ValueError("book reset requires a snapshot")
            if previous is None:
                return None
            if (update_id, sequence) == (previous.update_id, previous.sequence):
                return None
            # Bybit's cross sequence may jump. A socket gap is handled explicitly.
            if update_id <= previous.update_id or sequence <= previous.sequence:
                raise ValueError("orderbook sequence moved backwards")
        else:
            previous = None
        bids = _apply_side(event, "b", previous.bids if previous else ())
        asks = _apply_side(event, "a", previous.asks if previous else ())
        if bids and asks and bids[0][0] >= asks[0][0]:
            raise ValueError("orderbook crossed its best quotes")
        return Book(event.symbol, bids, asks, update_id, sequence, event.received_at)


def _apply_side(
    event: MarketUpdate, side: Literal["a", "b"], previous: tuple[Level, ...]
) -> tuple[Level, ...]:
    levels = dict(previous)
    changes = event.data[side] if event.update_type == "snapshot" else event.data.get(side, [])
    if not isinstance(changes, list):
        raise ValueError("orderbook levels must be a list")
    for price_text, quantity_text in changes:
        price, quantity = Decimal(price_text), Decimal(quantity_text)
        if not price.is_finite() or price <= 0 or not quantity.is_finite() or quantity < 0:
            raise ValueError("invalid price or quantity in orderbook")
        if quantity:
            levels[price] = quantity
        else:
            levels.pop(price, None)
    return tuple(sorted(levels.items(), reverse=side == "b"))
