"""Tests for performance attribution: sum(components) ≈ total_return."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from exec_backtest.attribution import (
    build_attribution_table,
    compute_beta,
    decompose_pnl,
)


class TestDecomposePnl:
    """Tests for decompose_pnl function."""

    def test_attribution_identity(self) -> None:
        """alpha + beta_return + exec_cost + cash_drag ≈ total_return."""
        np.random.seed(42)
        n = 100
        returns = np.random.normal(0.001, 0.02, n)
        factor_returns = np.random.normal(0.0005, 0.015, n)
        beta = 0.8
        execution_costs = np.random.uniform(-0.001, 0, n)
        cash_fraction = 0.1
        risk_free_rate = 0.05

        result = decompose_pnl(
            returns=returns,
            factor_returns=factor_returns,
            beta=beta,
            execution_costs=execution_costs,
            cash_fraction=cash_fraction,
            risk_free_rate=risk_free_rate,
        )

        reconstructed = (
            result["alpha"]
            + result["beta_return"]
            + result["execution_cost"]
            + result["cash_drag"]
        )

        assert reconstructed == pytest.approx(result["total_return"], rel=1e-6)

    def test_zero_costs(self) -> None:
        """With zero execution costs, attribution should still hold."""
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 50)
        factor_returns = np.random.normal(0.0005, 0.015, 50)

        result = decompose_pnl(
            returns=returns,
            factor_returns=factor_returns,
            beta=1.0,
            execution_costs=np.zeros(50),
            cash_fraction=0.0,
            risk_free_rate=0.05,
        )

        reconstructed = result["alpha"] + result["beta_return"]
        assert reconstructed == pytest.approx(result["total_return"], rel=1e-6)

    def test_all_cash(self) -> None:
        """100% cash portfolio: return ≈ cash_drag."""
        result = decompose_pnl(
            returns=np.zeros(100),
            factor_returns=np.random.normal(0.001, 0.01, 100),
            beta=0.0,
            execution_costs=np.zeros(100),
            cash_fraction=1.0,
            risk_free_rate=0.05,
        )

        daily_rf = 0.05 / 252
        expected_drag = 1.0 * daily_rf * 100
        assert result["cash_drag"] == pytest.approx(expected_drag, rel=1e-3)
        assert result["total_return"] == pytest.approx(0.0)

    @pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 1.5])
    def test_beta_variations(self, beta: float) -> None:
        """Attribution should hold for various beta values."""
        np.random.seed(42)
        n = 50
        returns = np.random.normal(0.001, 0.02, n)
        factor_returns = np.random.normal(0.0005, 0.015, n)

        result = decompose_pnl(
            returns=returns,
            factor_returns=factor_returns,
            beta=beta,
            execution_costs=np.random.uniform(-0.001, 0, n),
            cash_fraction=0.1,
            risk_free_rate=0.05,
        )

        reconstructed = (
            result["alpha"]
            + result["beta_return"]
            + result["execution_cost"]
            + result["cash_drag"]
        )
        assert reconstructed == pytest.approx(result["total_return"], rel=1e-6)


class TestBuildAttributionTable:
    """Tests for build_attribution_table function."""

    def test_table_structure(self) -> None:
        """Output should be a Polars DataFrame with required columns."""
        attribution = {
            "total_return": 0.10,
            "alpha": 0.03,
            "beta_return": 0.06,
            "execution_cost": -0.005,
            "cash_drag": 0.005,
        }
        table = build_attribution_table(attribution)

        assert "component" in table.columns
        assert "value" in table.columns
        assert "pct_of_total" in table.columns
        assert len(table) == 5

    def test_percentages_sum(self) -> None:
        """Percentages should reflect component proportions."""
        attribution = {
            "total_return": 0.10,
            "alpha": 0.05,
            "beta_return": 0.05,
            "execution_cost": 0.0,
            "cash_drag": 0.0,
        }
        table = build_attribution_table(attribution)
        total_row = table.filter(pl.col("component") == "total_return")
        assert total_row["pct_of_total"][0] == pytest.approx(100.0)


class TestComputeBeta:
    """Tests for compute_beta function."""

    def test_beta_one_to_one(self) -> None:
        """Identical returns → beta ≈ 1."""
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 100)
        beta = compute_beta(returns, returns)
        assert beta == pytest.approx(1.0, rel=1e-6)

    def test_beta_scaled(self) -> None:
        """Portfolio = 2 * factor → beta ≈ 2."""
        np.random.seed(42)
        factor = np.random.normal(0.001, 0.01, 100)
        portfolio = 2.0 * factor
        beta = compute_beta(portfolio, factor)
        assert beta == pytest.approx(2.0, rel=1e-3)

    def test_beta_zero(self) -> None:
        """Uncorrelated returns → beta ≈ 0."""
        np.random.seed(42)
        portfolio = np.random.normal(0, 0.01, 100)
        factor = np.random.normal(0, 0.01, 100)
        beta = compute_beta(portfolio, factor)
        # May not be exactly 0 due to random correlation
        assert abs(beta) < 0.3  # Loose bound for randomness

    def test_insufficient_data(self) -> None:
        """Too few data points → beta = 0."""
        assert compute_beta(np.array([0.01]), np.array([0.01])) == 0.0
