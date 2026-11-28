"""Event-driven backtesting engine: tick → signal → order → fill → update."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from itertools import pairwise
from typing import Any, Protocol

import polars as pl
import structlog

from exec_backtest.config import BacktestConfig
from exec_backtest.impact_models import compute_implementation_shortfall
from exec_backtest.metrics import (
    calc_cvar,
    calc_deflated_sharpe,
    calc_max_drawdown,
    calc_turnover,
)
from exec_backtest.portfolio import Portfolio
from exec_backtest.slippage import calculate_slippage

logger = structlog.get_logger(__name__)


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass
class Order:
    """Represents an order to be executed."""

    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    timestamp: datetime | None = None
    order_id: int = 0

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(f"Order quantity must be positive, got {self.quantity}")
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("Limit price required for LIMIT orders")


@dataclass
class Fill:
    """Represents a filled order with execution details."""

    order: Order
    fill_price: float
    fill_quantity: float
    slippage_bps: float
    impact_cost_bps: float
    timestamp: datetime
    commission: float = 0.0


class SignalGenerator(Protocol):
    """Protocol for signal generators."""

    def generate(self, data: pl.DataFrame, current_idx: int) -> dict[str, float]:
        """Return signals keyed by symbol with values in [-1, 1].

        Data contains all rows through the current timestamp, in timestamp order.
        current_idx is the zero-based index among distinct timestamps.
        """
        ...


class ExecutionEngine:
    """Main event-driven backtesting loop.

    Event sequence per timestep:
        1. TICK — receive new market data
        2. SIGNAL — compute trading signals
        3. ORDER — generate orders from signals
        4. FILL — execute orders with impact/slippage
        5. UPDATE — update portfolio state
    """

    def __init__(self, config: BacktestConfig) -> None:
        self.config = config
        self.portfolio = Portfolio(
            initial_capital=config.risk.initial_capital,
            max_position_pct=config.risk.max_position_pct,
            max_leverage=config.risk.max_leverage,
            margin_requirement=config.risk.margin_requirement,
        )
        self._fills: list[Fill] = []
        self._equity_curve: list[dict[str, Any]] = []
        self._order_counter = 0

    def run(
        self,
        data: pl.DataFrame,
        signal_gen: SignalGenerator | None = None,
    ) -> dict[str, Any]:
        """Execute the backtesting loop.

        Args:
            data: Polars DataFrame with columns
                  [timestamp, symbol, open, high, low, close, volume].
                  Timestamp is the time at which a row becomes available.
                  Rows with a missing timestamp are skipped.
            signal_gen: Optional signal generator. If None, uses simple momentum.

        Returns:
            Dictionary with results: fills, equity_curve, metrics.
        """
        self._validate_schema(data)
        data = data.drop_nulls("timestamp")
        # Break ties by input row order.
        data = data.sort("timestamp", pl.int_range(0, data.height))
        tick_starts = data["timestamp"].arg_unique().to_list()

        logger.info("backtest_start", n_rows=len(data), n_steps=len(tick_starts))
        tick_starts.append(data.height)

        for step, (tick_start, tick_end) in enumerate(pairwise(tick_starts)):
            # 1. TICK
            tick = data.slice(tick_start, tick_end - tick_start)
            ts = tick["timestamp"][0]
            history = data.slice(0, tick_end)
            self._assert_no_lookahead(history, ts)

            # 2. SIGNAL
            if signal_gen is not None:
                signals = signal_gen.generate(history, step)
            else:
                signals = self._default_signal(history, step)

            # 3. ORDER
            orders = self._generate_orders(signals, tick, ts)

            # 4. FILL
            fills = self._execute_orders(orders, tick, ts)
            self._fills.extend(fills)

            # 5. UPDATE
            self._update_portfolio(fills, tick, ts)

            # Record equity
            nav = self.portfolio.get_nav(tick)
            self._equity_curve.append({"timestamp": ts, "nav": nav})

        logger.info("backtest_end", n_fills=len(self._fills))

        return self._build_results()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_schema(self, data: pl.DataFrame) -> None:
        required = {"timestamp", "symbol", "close", "volume"}
        missing = required - set(data.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    @staticmethod
    def _assert_no_lookahead(history: pl.DataFrame, ts: datetime) -> None:
        """Runtime guard: ensure no data from future timestamps leaks in."""
        max_ts_val = history["timestamp"].max()
        if max_ts_val is not None and max_ts_val > ts:  # type: ignore[operator]
            raise AssertionError(
                f"Look-ahead bias detected: history contains ts={max_ts_val!s} > current={ts!s}"
            )

    def _default_signal(self, data: pl.DataFrame, step: int) -> dict[str, float]:
        """Simple momentum signal if no signal generator provided."""
        lookback = self.config.strategy.lookback
        if step < lookback:
            return {}
        signals: dict[str, float] = {}
        for sym in self.config.data.symbols:
            sym_data = data.filter(pl.col("symbol") == sym)
            if len(sym_data) < lookback + 1:
                continue
            returns = sym_data["close"].slice(-lookback).pct_change().fill_null(0).sum()
            signals[sym] = max(-1.0, min(1.0, float(returns)))
        return signals

    def _generate_orders(
        self,
        signals: dict[str, float],
        tick: pl.DataFrame,
        ts: datetime,
    ) -> list[Order]:
        orders: list[Order] = []
        for symbol, signal in signals.items():
            if abs(signal) < self.config.strategy.threshold:
                continue
            price_row = tick.filter(pl.col("symbol") == symbol)
            if price_row.is_empty():
                continue
            price = price_row["close"][0]
            current_pos = self.portfolio.get_position(symbol)
            nav = self.portfolio.get_nav(tick)
            max_qty = (nav * self.config.risk.max_position_pct) / max(price, 1e-9)

            target_qty = signal * max_qty
            delta = target_qty - current_pos
            if abs(delta) < 1e-9:
                continue
            side = OrderSide.BUY if delta > 0 else OrderSide.SELL
            self._order_counter += 1
            orders.append(
                Order(
                    symbol=symbol,
                    side=side,
                    quantity=abs(delta),
                    timestamp=ts,
                    order_id=self._order_counter,
                )
            )
        return orders[: self.config.strategy.max_orders_per_step]

    def _execute_orders(self, orders: list[Order], tick: pl.DataFrame, ts: datetime) -> list[Fill]:
        fills: list[Fill] = []
        for order in orders:
            price_row = tick.filter(pl.col("symbol") == order.symbol)
            if price_row.is_empty():
                continue
            mid_price = price_row["close"][0]
            volume = price_row["volume"][0]
            volatility = float(price_row["close"].pct_change().std() or 0.02)  # type: ignore[arg-type]
            spread = mid_price * 0.001  # 10 bps proxy spread

            participation = order.quantity / max(volume, 1e-9)

            # Slippage
            slippage_bps = calculate_slippage(
                volume=order.quantity,
                volatility=volatility,
                spread=spread,
                participation_rate=participation,
                config=self.config.slippage,
            )

            # Impact cost (Almgren-Chriss)
            ac = self.config.risk.almgren_chriss
            impact_cost_bps = compute_implementation_shortfall(
                trade_size=order.quantity,
                adv=ac.adv,
                volatility=ac.volatility,
                eta=ac.eta,
                lambda_=ac.lambda_,
                gamma=ac.gamma,
            )

            # Fill price with costs applied
            if order.side == OrderSide.BUY:
                fill_price = mid_price * (1 + (slippage_bps + impact_cost_bps) / 1e4)
            else:
                fill_price = mid_price * (1 - (slippage_bps + impact_cost_bps) / 1e4)

            fill = Fill(
                order=order,
                fill_price=fill_price,
                fill_quantity=order.quantity,
                slippage_bps=slippage_bps,
                impact_cost_bps=impact_cost_bps,
                timestamp=ts,
            )
            fills.append(fill)
        return fills

    def _update_portfolio(self, fills: list[Fill], tick: pl.DataFrame, ts: datetime) -> None:
        for fill in fills:
            if fill.order.side == OrderSide.BUY:
                self.portfolio.buy(
                    symbol=fill.order.symbol,
                    quantity=fill.fill_quantity,
                    price=fill.fill_price,
                )
            else:
                self.portfolio.sell(
                    symbol=fill.order.symbol,
                    quantity=fill.fill_quantity,
                    price=fill.fill_price,
                )

    def _build_results(self) -> dict[str, Any]:
        equity = pl.DataFrame(self._equity_curve)
        returns = equity["nav"].pct_change().drop_nulls()

        metrics = {
            "deflated_sharpe": calc_deflated_sharpe(
                returns.to_list(), self.config.risk.risk_free_rate
            ),
            "max_drawdown": calc_max_drawdown(equity["nav"].to_list()),
            "turnover": calc_turnover(self._fills),
            "cvar_95": calc_cvar(returns.to_list(), alpha=0.05),
            "total_return_pct": (equity["nav"][-1] / equity["nav"][0] - 1) * 100,
            "implementation_shortfall_bps": sum(
                f.slippage_bps + f.impact_cost_bps for f in self._fills
            )
            / max(len(self._fills), 1),
        }

        return {
            "fills": self._fills,
            "equity_curve": equity,
            "metrics": metrics,
        }
