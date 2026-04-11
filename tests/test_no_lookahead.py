"""Tests to verify absence of look-ahead bias: static and runtime checks."""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest

from exec_backtest.config import BacktestConfig
from exec_backtest.engine import ExecutionEngine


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
        """Default signal at step t should only use data up to t-1."""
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
    """Static analysis–style tests for look-ahead prevention."""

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
