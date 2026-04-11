"""Portfolio management: positions, cash, margin, corporate actions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import polars as pl

__all__ = ["Portfolio", "CorporateAction", "apply_splits", "apply_dividends"]


@dataclass
class Position:
    """Represents a single asset position."""

    symbol: str
    quantity: float = 0.0
    avg_cost: float = 0.0
    realized_pnl: float = 0.0

    @property
    def market_value(self) -> float:
        """Not used directly; computed externally with market prices."""
        return 0.0


@dataclass
class CorporateAction:
    """Represents a split or dividend event."""

    symbol: str
    action_type: str  # "split" or "dividend"
    ratio: float  # split ratio (e.g., 2.0 for 2:1) or dividend per share
    ex_date: str  # ISO format date


class Portfolio:
    """Tracks portfolio state: cash, positions, margin.

    Args:
        initial_capital: Starting cash.
        max_position_pct: Maximum single position as fraction of NAV.
        max_leverage: Maximum gross exposure / NAV.
        margin_requirement: Fraction of position value required as margin.
    """

    def __init__(
        self,
        initial_capital: float = 1_000_000.0,
        max_position_pct: float = 0.10,
        max_leverage: float = 1.0,
        margin_requirement: float = 0.5,
    ) -> None:
        self.cash = initial_capital
        self.positions: dict[str, Position] = {}
        self.max_position_pct = max_position_pct
        self.max_leverage = max_leverage
        self.margin_requirement = margin_requirement
        self._trade_log: list[dict[str, Any]] = []

    def get_position(self, symbol: str) -> float:
        """Return current position quantity for a symbol."""
        pos = self.positions.get(symbol)
        return pos.quantity if pos else 0.0

    def get_nav(self, tick: pl.DataFrame | None = None) -> float:
        """Calculate Net Asset Value.

        Args:
            tick: Current market data with 'symbol' and 'close' columns.

        Returns:
            NAV = cash + sum(position * mark_price).
        """
        nav = self.cash
        if tick is not None:
            for symbol, pos in self.positions.items():
                if pos.quantity == 0:
                    continue
                price_row = tick.filter(pl.col("symbol") == symbol)
                if not price_row.is_empty():
                    nav += pos.quantity * price_row["close"][0]
        return nav

    def buy(self, symbol: str, quantity: float, price: float) -> None:
        """Execute a buy order.

        Args:
            symbol: Asset symbol.
            quantity: Number of shares.
            price: Execution price.
        """
        cost = quantity * price
        if cost > self.cash:
            # Allow on margin if within limits
            required = cost * self.margin_requirement
            if required > self.cash:
                return  # Reject: insufficient margin

        pos = self.positions.setdefault(
            symbol, Position(symbol=symbol, quantity=0, avg_cost=0)
        )

        # Update average cost
        total_qty = pos.quantity + quantity
        if total_qty > 0:
            pos.avg_cost = (
                (pos.quantity * pos.avg_cost + cost) / total_qty
            )
        pos.quantity = total_qty
        self.cash -= cost

        self._trade_log.append(
            {"symbol": symbol, "side": "BUY", "qty": quantity, "price": price}
        )

    def sell(self, symbol: str, quantity: float, price: float) -> None:
        """Execute a sell order.

        Args:
            symbol: Asset symbol.
            quantity: Number of shares.
            price: Execution price.
        """
        pos = self.positions.get(symbol)
        if pos is None or pos.quantity < quantity:
            return  # Cannot sell what you don't have

        proceeds = quantity * price
        realized = quantity * (price - pos.avg_cost)
        pos.realized_pnl += realized
        pos.quantity -= quantity
        self.cash += proceeds

        self._trade_log.append(
            {"symbol": symbol, "side": "SELL", "qty": quantity, "price": price}
        )

    def apply_corporate_actions(
        self, actions: list[CorporateAction], tick: pl.DataFrame
    ) -> None:
        """Apply splits and dividends to portfolio.

        Args:
            actions: List of corporate actions.
            tick: Current market data for price lookups.
        """
        for action in actions:
            pos = self.positions.get(action.symbol)
            if pos is None:
                continue

            if action.action_type == "split":
                # Adjust quantity and avg cost
                pos.quantity *= action.ratio
                pos.avg_cost /= action.ratio
            elif action.action_type == "dividend":
                # Cash dividend per share
                dividend_cash = pos.quantity * action.ratio
                self.cash += dividend_cash


def apply_splits(
    data: pl.DataFrame, split_symbol: str, split_ratio: float
) -> pl.DataFrame:
    """Adjust historical prices and quantities for a stock split.

    All prices before the split are divided by the ratio.
    This keeps returns consistent.

    Args:
        data: OHLCV data with 'symbol', 'close', 'volume'.
        split_symbol: Symbol that underwent a split.
        split_ratio: Split ratio (e.g., 2.0 for 2:1).

    Returns:
        Adjusted DataFrame.
    """
    return data.with_columns(
        [
            pl.when(pl.col("symbol") == split_symbol)
            .then(pl.col("close") / split_ratio)
            .otherwise(pl.col("close"))
            .alias("close"),
            pl.when(pl.col("symbol") == split_symbol)
            .then(pl.col("volume") * split_ratio)
            .otherwise(pl.col("volume"))
            .alias("volume"),
        ]
    )


def apply_dividends(
    data: pl.DataFrame,
    symbol: str,
    dividend_per_share: float,
    ex_date: str,
) -> pl.DataFrame:
    """Adjust prices for dividend payment (cash drag adjustment).

    Args:
        data: OHLCV data.
        symbol: Dividend-paying symbol.
        dividend_per_share: Cash dividend per share.
        ex_date: Ex-dividend date (ISO format).

    Returns:
        Adjusted DataFrame with price drop on ex_date.
    """
    return data.with_columns(
        pl.when(
            (pl.col("symbol") == symbol) & (pl.col("timestamp") >= ex_date)
        )
        .then(pl.col("close") - dividend_per_share)
        .otherwise(pl.col("close"))
        .alias("close")
    )
