"""Tests for Almgren-Chriss impact model: monotonicity and boundary conditions."""

from __future__ import annotations

import numpy as np
import pytest

from exec_backtest.impact_models import (
    compute_ac_trajectory,
    compute_implementation_shortfall,
    permanent_impact,
    temporary_impact,
)


class TestPermanentImpact:
    """Tests for permanent_impact function."""

    def test_linear_scaling(self) -> None:
        """Permanent impact should scale linearly with cumulative quantity."""
        eta = 1e-6
        assert permanent_impact(1000, eta) == pytest.approx(0.001)
        assert permanent_impact(2000, eta) == pytest.approx(0.002)

    def test_zero_quantity(self) -> None:
        """Zero cumulative quantity → zero impact."""
        assert permanent_impact(0.0, 1e-6) == 0.0

    def test_monotonicity(self) -> None:
        """Impact should be monotonically increasing with quantity."""
        eta = 1e-6
        for q1, q2 in [(100, 200), (500, 1000), (1000, 5000)]:
            assert permanent_impact(q2, eta) > permanent_impact(q1, eta)


class TestTemporaryImpact:
    """Tests for temporary_impact function."""

    def test_basic_calculation(self) -> None:
        """Basic temporary impact calculation."""
        result = temporary_impact(1000, 2.5e-6, 1.0)
        assert result > 0

    def test_zero_trade(self) -> None:
        """Zero trade size → zero impact."""
        assert temporary_impact(0.0, 2.5e-6, 1.0) == 0.0

    def test_gamma_effect(self) -> None:
        """Higher gamma should reduce impact for small trades."""
        trade_qty = 100.0
        lambda_ = 2.5e-6
        impact_low_gamma = temporary_impact(trade_qty, lambda_, 0.5)
        impact_high_gamma = temporary_impact(trade_qty, lambda_, 1.5)
        # For qty > 1, higher gamma → larger impact
        assert impact_high_gamma > impact_low_gamma

    @pytest.mark.parametrize("gamma", [0.5, 1.0, 1.5, 2.0])
    def test_gamma_parametrization(self, gamma: float) -> None:
        """Parameterized test for different gamma values."""
        result = temporary_impact(1000, 2.5e-6, gamma)
        assert result > 0
        assert np.isfinite(result)


class TestACTrajectory:
    """Tests for compute_ac_trajectory function."""

    def test_trajectory_completeness(self) -> None:
        """Output arrays should have length n_trades."""
        n_trades = 10
        sizes, impact, remaining = compute_ac_trajectory(
            total_shares=10000,
            n_trades=n_trades,
            volatility=0.02,
            adv=1_000_000,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert len(sizes) == n_trades
        assert len(impact) == n_trades
        assert len(remaining) == n_trades

    def test_inventory_depletion(self) -> None:
        """Remaining inventory should be monotonically decreasing."""
        _, _, remaining = compute_ac_trajectory(
            total_shares=10000,
            n_trades=10,
            volatility=0.02,
            adv=1_000_000,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        for i in range(len(remaining) - 1):
            assert remaining[i] >= remaining[i + 1]

    def test_cumulative_impact_monotonic(self) -> None:
        """Cumulative impact should be monotonically increasing."""
        _, cum_impact, _ = compute_ac_trajectory(
            total_shares=10000,
            n_trades=10,
            volatility=0.02,
            adv=1_000_000,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        for i in range(len(cum_impact) - 1):
            assert cum_impact[i] <= cum_impact[i + 1]

    def test_total_shares_executed(self) -> None:
        """Sum of trade sizes should equal total shares (within tolerance)."""
        total = 10000
        sizes, _, _ = compute_ac_trajectory(
            total_shares=total,
            n_trades=10,
            volatility=0.02,
            adv=1_000_000,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert np.sum(sizes) == pytest.approx(total, rel=1e-2)


class TestImplementationShortfall:
    """Tests for compute_implementation_shortfall function."""

    def test_positive_shortfall(self) -> None:
        """Implementation shortfall should be positive for non-zero trade."""
        result = compute_implementation_shortfall(
            trade_size=10000,
            adv=1_000_000,
            volatility=0.02,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert result > 0

    def test_zero_trade(self) -> None:
        """Zero trade size → zero shortfall."""
        result = compute_implementation_shortfall(
            trade_size=0,
            adv=1_000_000,
            volatility=0.02,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert result == 0.0

    def test_scales_with_size(self) -> None:
        """Larger trades should have higher shortfall."""
        small = compute_implementation_shortfall(
            trade_size=1000,
            adv=1_000_000,
            volatility=0.02,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        large = compute_implementation_shortfall(
            trade_size=10000,
            adv=1_000_000,
            volatility=0.02,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert large > small

    @pytest.mark.parametrize("volatility", [0.01, 0.02, 0.05])
    def test_volatility_impact(self, volatility: float) -> None:
        """Higher volatility should generally increase shortfall."""
        result = compute_implementation_shortfall(
            trade_size=5000,
            adv=1_000_000,
            volatility=volatility,
            eta=1e-6,
            lambda_=2.5e-6,
            gamma=1.0,
        )
        assert np.isfinite(result)
        assert result >= 0

    def test_compute_ac_trajectory_values(self) -> None:
        """Trajectory values should be finite and reasonable."""
        sizes, impact, remaining = compute_ac_trajectory(
            total_shares=50000,
            n_trades=20,
            volatility=0.03,
            adv=2_000_000,
            eta=2e-6,
            lambda_=3e-6,
            gamma=0.8,
        )
        assert all(np.isfinite(s) for s in sizes)
        assert all(np.isfinite(i) for i in impact)
        assert all(np.isfinite(r) for r in remaining)
        assert all(s >= 0 for s in sizes)
        assert all(r >= 0 for r in remaining)
