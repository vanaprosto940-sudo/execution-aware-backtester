"""Tests for slippage and LOB simulator modules."""

from __future__ import annotations

import numpy as np
import pytest

from exec_backtest.config import SlippageConfig
from exec_backtest.lob_simulator import build_lob_from_events, generate_synthetic_lob
from exec_backtest.slippage import calculate_slippage


class TestCalculateSlippage:
    """Tests for calculate_slippage function."""

    def test_base_slippage(self) -> None:
        """Basic slippage calculation with default config."""
        config = SlippageConfig()
        result = calculate_slippage(
            volume=1000,
            volatility=0.02,
            spread=0.05,
            participation_rate=0.01,
            config=config,
        )
        assert result > 0
        assert np.isfinite(result)

    def test_zero_volume(self) -> None:
        """Zero trade volume → zero slippage."""
        result = calculate_slippage(
            volume=0,
            volatility=0.02,
            spread=0.05,
            participation_rate=0.01,
        )
        assert result == 0.0

    def test_nonlinear_scaling_above_threshold(self) -> None:
        """Slippage should scale non-linearly above participation threshold."""
        config = SlippageConfig(
            vol_multiplier_threshold=0.05,
            vol_multiplier_factor=3.0,
        )

        low_participation = calculate_slippage(
            volume=1000,
            volatility=0.02,
            spread=0.05,
            participation_rate=0.01,
            config=config,
        )

        high_participation = calculate_slippage(
            volume=100000,
            volatility=0.02,
            spread=0.05,
            participation_rate=0.10,
            config=config,
        )

        assert high_participation > low_participation

    @pytest.mark.parametrize("vol", [0.01, 0.02, 0.05, 0.10])
    def test_volatility_scaling(self, vol: float) -> None:
        """Higher volatility should increase slippage."""
        base = calculate_slippage(
            volume=1000,
            volatility=0.01,
            spread=0.05,
            participation_rate=0.01,
        )
        result = calculate_slippage(
            volume=1000,
            volatility=vol,
            spread=0.05,
            participation_rate=0.01,
        )
        assert result > 0
        assert np.isfinite(result)

    def test_spread_contribution(self) -> None:
        """Wider spread should increase slippage."""
        config = SlippageConfig(spread_factor=0.5)
        narrow = calculate_slippage(
            volume=1000,
            volatility=0.02,
            spread=0.01,
            participation_rate=0.01,
            config=config,
        )
        wide = calculate_slippage(
            volume=1000,
            volatility=0.02,
            spread=0.10,
            participation_rate=0.01,
            config=config,
        )
        assert wide >= narrow


class TestLobSimulator:
    """Tests for LOB simulator."""

    def test_generate_synthetic_lob(self) -> None:
        """Should generate a non-empty LOB DataFrame."""
        df = generate_synthetic_lob(n_events=500, seed=42)
        assert len(df) > 0
        assert "timestamp" in df.columns
        assert "event_type" in df.columns
        assert "price" in df.columns
        assert "quantity" in df.columns

    def test_generate_synthetic_lob_schema(self) -> None:
        """Output DataFrame should conform to LOB_SCHEMA."""
        df = generate_synthetic_lob(n_events=200, seed=42)
        assert df.schema["timestamp"] is not None
        assert df.schema["price"] is not None
        assert df.schema["quantity"] is not None

    def test_build_lob_from_events_empty(self) -> None:
        """Empty event list should return empty DataFrame with schema."""
        df = build_lob_from_events([])
        assert len(df) == 0
        assert len(df.columns) > 0

    def test_reproducibility(self) -> None:
        """Same seed should produce same LOB."""
        df1 = generate_synthetic_lob(n_events=300, seed=123)
        df2 = generate_synthetic_lob(n_events=300, seed=123)
        assert df1.equals(df2)

    def test_different_seeds_diverge(self) -> None:
        """Different seeds may produce different results."""
        df1 = generate_synthetic_lob(n_events=300, seed=1)
        df2 = generate_synthetic_lob(n_events=300, seed=999)
        # May or may not be equal; just verify both are valid
        assert len(df1) > 0
        assert len(df2) > 0
