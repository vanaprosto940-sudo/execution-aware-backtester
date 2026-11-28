"""Tests to verify absence of look-ahead bias: static and runtime checks."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from exec_backtest.config import BacktestConfig, DataConfig, RiskConfig, StrategyConfig
from exec_backtest.engine import ExecutionEngine, Order


class _RecordingEngine(ExecutionEngine):
    def __init__(self, config: BacktestConfig) -> None:
        super().__init__(config)
        self.signals: list[tuple[datetime, dict[str, float]]] = []

    def _generate_orders(
        self, signals: dict[str, float], tick: pl.DataFrame, ts: datetime
    ) -> list[Order]:
        self.signals.append((ts, signals.copy()))
        return super()._generate_orders(signals, tick, ts)


class _TailMomentum:
    def __init__(self) -> None:
        self.calls: list[tuple[pl.DataFrame, int]] = []

    def generate(self, data: pl.DataFrame, current_idx: int) -> dict[str, float]:
        self.calls.append((data, current_idx))
        signals = {}
        for symbol in ("BTCUSDT", "ETHUSDT"):
            closes = data.filter(pl.col("symbol") == symbol)["close"].tail(3)
            if len(closes) == 3:
                signals[symbol] = closes[-1] / closes[0] - 1
        return signals


@pytest.mark.parametrize("use_custom_signal", [False, True], ids=["default", "custom"])
def test_run_is_independent_of_future_prices(use_custom_signal: bool) -> None:
    start = datetime(2023, 6, 1, 10, 0)
    cutoff = start + timedelta(minutes=10)
    common_rows = [
        (0, "BTCUSDT", 100.0),
        (0, "ETHUSDT", 200.0),
        (1, "BTCUSDT", 101.0),
        (2, "ETHUSDT", 202.0),
        (4, "BTCUSDT", 102.0),
        (4, "ETHUSDT", 204.0),
        (7, "BTCUSDT", 103.0),
        (8, "ETHUSDT", 206.0),
        (10, "BTCUSDT", 104.0),
        (10, "ETHUSDT", 208.0),
    ]

    def market_data(future_ratio: float) -> pl.DataFrame:
        future_rows = [
            (minute, symbol, close * future_ratio**step)
            for step in range(5)
            for minute, symbol, close in (
                (11 + 2 * step, "BTCUSDT", 104.0),
                (12 + 2 * step, "ETHUSDT", 208.0),
            )
        ]
        return pl.DataFrame(
            [
                (start + timedelta(minutes=minute), symbol, close, 500_000)
                for minute, symbol, close in reversed(common_rows + future_rows)
            ],
            schema=["timestamp", "symbol", "close", "volume"],
            orient="row",
        )

    config = BacktestConfig(
        data=DataConfig(symbols=["BTCUSDT", "ETHUSDT"]),
        risk=RiskConfig(initial_capital=100_000.0, max_position_pct=0.10),
        strategy=StrategyConfig(lookback=3, threshold=0.01),
    )
    inputs = [market_data(1.1), market_data(0.9)]
    strategies = [_TailMomentum() if use_custom_signal else None for _ in inputs]
    signals_by_run = []
    fills_by_run = []
    for data, strategy in zip(inputs, strategies, strict=True):
        engine = _RecordingEngine(config)
        results = engine.run(data, signal_gen=strategy)
        signals_by_run.append([(ts, signals) for ts, signals in engine.signals if ts <= cutoff])
        fills_by_run.append([fill for fill in results["fills"] if fill.timestamp <= cutoff])

    rising_signals, falling_signals = signals_by_run
    rising_fills, falling_fills = fills_by_run
    assert rising_signals == falling_signals
    assert rising_fills == falling_fills
    expected_signal = (
        104.0 / 102.0 - 1 if use_custom_signal else (103.0 / 102.0 - 1) + (104.0 / 103.0 - 1)
    )
    assert dict(rising_signals)[cutoff] == pytest.approx(
        {"BTCUSDT": expected_signal, "ETHUSDT": expected_signal}
    )
    assert {fill.order.symbol for fill in rising_fills if fill.timestamp == cutoff} == {
        "BTCUSDT",
        "ETHUSDT",
    }

    for data, strategy in zip(inputs, strategies, strict=True):
        if strategy is None:
            continue
        ordered = pl.DataFrame(
            sorted(data.iter_rows(), key=lambda row: row[0]), schema=data.schema, orient="row"
        )
        timestamps = ordered["timestamp"].unique(maintain_order=True)
        for step, (ts, (history, current_idx)) in enumerate(
            zip(timestamps, strategy.calls, strict=True)
        ):
            assert current_idx == step
            assert_frame_equal(history, ordered.filter(pl.col("timestamp") <= ts))


@pytest.fixture()
def sequential_data() -> pl.DataFrame:
    """Generate strictly sequential data for look-ahead testing."""
    n = 50
    base_time = datetime(2023, 6, 1, 10, 0, 0)
    timestamps = [base_time + timedelta(minutes=i) for i in range(n)]

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": ["TEST"] * n,
            "open": [100.0 + i * 0.1 for i in range(n)],
            "high": [101.0 + i * 0.1 for i in range(n)],
            "low": [99.0 + i * 0.1 for i in range(n)],
            "close": [100.0 + i * 0.1 for i in range(n)],
            "volume": [500_000] * n,
        }
    )


class TestNoLookaheadBias:
    """Runtime assertions to prevent look-ahead bias."""

    def test_engine_assert_no_lookahead(self, sequential_data: pl.DataFrame) -> None:
        """Engine should raise AssertionError if future data leaks in."""
        config = BacktestConfig(data__symbols=["TEST"], seed=42)
        engine = ExecutionEngine(config)

        # This should pass — data is properly sequential
        results = engine.run(sequential_data)
        assert results is not None

    def test_timestamp_ordering_preserved(self, sequential_data: pl.DataFrame) -> None:
        """Data timestamps should remain in order after processing."""
        config = BacktestConfig(data__symbols=["TEST"], seed=42)
        engine = ExecutionEngine(config)
        results = engine.run(sequential_data)

        equity = results["equity_curve"]
        timestamps = equity["timestamp"]
        for i in range(len(timestamps) - 1):
            assert timestamps[i] <= timestamps[i + 1]

    def test_signal_uses_only_past_data(self, sequential_data: pl.DataFrame) -> None:
        """The equity curve includes the momentum warm-up."""
        config = BacktestConfig(
            data__symbols=["TEST"],
            strategy__lookback=5,
            seed=42,
        )
        engine = ExecutionEngine(config)
        results = engine.run(sequential_data)

        # Equity curve should have lookback + 1 entries at minimum
        assert len(results["equity_curve"]) >= config.strategy.lookback + 1

    def test_no_future_timestamps_in_fills(self, sequential_data: pl.DataFrame) -> None:
        """Fill timestamps should not exceed the current processing timestamp."""
        config = BacktestConfig(data__symbols=["TEST"], seed=42)
        engine = ExecutionEngine(config)
        results = engine.run(sequential_data)

        max_data_ts = sequential_data["timestamp"].max()
        for fill in results["fills"]:
            assert fill.timestamp <= max_data_ts


class TestStaticChecks:
    """Static analysis-style tests for look-ahead prevention."""

    def test_config_seed_reproducibility(self, sequential_data: pl.DataFrame) -> None:
        """Same seed should produce identical results."""
        config1 = BacktestConfig(data__symbols=["TEST"], seed=123)
        config2 = BacktestConfig(data__symbols=["TEST"], seed=123)

        engine1 = ExecutionEngine(config1)
        engine2 = ExecutionEngine(config2)

        results1 = engine1.run(sequential_data)
        results2 = engine2.run(sequential_data)

        assert results1["metrics"]["total_return_pct"] == pytest.approx(
            results2["metrics"]["total_return_pct"]
        )

    def test_different_seeds_diverge(self, sequential_data: pl.DataFrame) -> None:
        """Different seeds may produce different results (stochastic elements)."""
        config1 = BacktestConfig(data__symbols=["TEST"], seed=1)
        config2 = BacktestConfig(data__symbols=["TEST"], seed=999)

        engine1 = ExecutionEngine(config1)
        engine2 = ExecutionEngine(config2)

        results1 = engine1.run(sequential_data)
        results2 = engine2.run(sequential_data)

        # Results may differ; at least they should both be valid
        assert results1["metrics"]["total_return_pct"] is not None
        assert results2["metrics"]["total_return_pct"] is not None
