"""Deterministic IOC execution and isolated USDT paper accounting."""

from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_DOWN, Decimal
from typing import Literal

from exec_backtest.market_book import Book

Side = Literal["Buy", "Sell"]
ZERO = Decimal("0")


def floor_step(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def opposite(side: Side) -> Side:
    return "Sell" if side == "Buy" else "Buy"


@dataclass(frozen=True, slots=True)
class Fill:
    price: Decimal
    quantity: Decimal
    fee: Decimal

    @property
    def notional(self) -> Decimal:
        return self.price * self.quantity


def execute_ioc(
    book: Book,
    side: Side,
    requested: Decimal,
    limit: Decimal,
    qty_step: Decimal,
    fee_rate: Decimal,
) -> tuple[Fill, ...]:
    """Walk the visible book without taking a price beyond the order limit."""
    remaining = floor_step(requested, qty_step)
    fills: list[Fill] = []
    for price, available in book.asks if side == "Buy" else book.bids:
        if (side == "Buy" and price > limit) or (side == "Sell" and price < limit):
            break
        size = floor_step(min(remaining, available), qty_step)
        if size > 0:
            fills.append(Fill(price, size, price * size * fee_rate))
            remaining -= size
        if remaining == 0:
            break
    return tuple(fills)


@dataclass(slots=True)
class Position:
    symbol: str
    side: Side
    quantity: Decimal
    entry_price: Decimal
    leverage: Decimal
    opened_at: datetime
    mark: Decimal
    fee_rate: Decimal

    def pnl(self, exit_price: Decimal, quantity: Decimal) -> Decimal:
        direction = 1 if self.side == "Buy" else -1
        return quantity * (exit_price - self.entry_price) * direction

    @property
    def initial_margin(self) -> Decimal:
        return self.quantity * self.entry_price / self.leverage

    @property
    def close_fee_reserve(self) -> Decimal:
        change = -self.initial_margin if self.side == "Buy" else self.initial_margin
        return (self.quantity * self.entry_price + change) * self.fee_rate

    def liquidation_price(self, rate: Decimal, deduction: Decimal = ZERO) -> Decimal:
        value = self.quantity * self.entry_price
        if self.side == "Buy":
            return max(
                ZERO, (value - self.initial_margin - deduction) / (self.quantity * (1 - rate))
            )
        return (value + self.initial_margin + deduction) / (self.quantity * (1 + rate))


class IsolatedAccount:
    """Single-position virtual account. Reserved margin is excluded from free cash."""

    def __init__(self, cash: Decimal) -> None:
        self.cash = cash
        self.position: Position | None = None

    @property
    def equity(self) -> Decimal:
        position = self.position
        return (
            self.cash
            if position is None
            else self.cash + position.pnl(position.mark, position.quantity)
        )

    @property
    def free_cash(self) -> Decimal:
        position = self.position
        return (
            self.cash
            if position is None
            else self.cash - position.initial_margin - position.close_fee_reserve
        )

    def enter(
        self,
        symbol: str,
        side: Side,
        fills: tuple[Fill, ...],
        leverage: Decimal,
        at: datetime,
        mark: Decimal,
        fee_rate: Decimal,
    ) -> None:
        if self.position is not None:
            raise ValueError("An isolated position is already open")
        quantity = sum((fill.quantity for fill in fills), ZERO)
        value = sum((fill.notional for fill in fills), ZERO)
        fees = sum((fill.fee for fill in fills), ZERO)
        position = Position(symbol, side, quantity, value / quantity, leverage, at, mark, fee_rate)
        if fees + position.initial_margin + position.close_fee_reserve > self.cash:
            raise ValueError("Insufficient free margin")
        self.position = position
        self.cash -= fees

    def exit(self, fills: tuple[Fill, ...]) -> Decimal:
        position = self.position
        quantity = sum((fill.quantity for fill in fills), ZERO)
        if position is None or quantity > position.quantity:
            raise ValueError("Close quantity exceeds the open position")
        net = sum((position.pnl(fill.price, fill.quantity) - fill.fee for fill in fills), ZERO)
        self.cash += net
        position.quantity -= quantity
        if position.quantity == 0:
            self.position = None
        return net

    def apply_funding(self, side: Side, quantity: Decimal, rate: Decimal, mark: Decimal) -> Decimal:
        amount = quantity * mark * rate * (-1 if side == "Buy" else 1)
        self.cash += amount
        return amount

    def liquidate_if_needed(self, rate: Decimal, deduction: Decimal = ZERO) -> Decimal | None:
        position = self.position
        if position is None:
            return None
        trigger = position.liquidation_price(rate, deduction)
        if (position.side == "Buy" and position.mark > trigger) or (
            position.side == "Sell" and position.mark < trigger
        ):
            return None
        loss = position.initial_margin + position.close_fee_reserve
        self.cash -= loss
        self.position = None
        return loss
