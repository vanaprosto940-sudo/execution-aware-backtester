"""Performance attribution: decompose PnL into alpha, beta, execution cost, cash drag."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl

__all__ = [
    "decompose_pnl",
    "build_attribution_table",
]


def decompose_pnl(
    returns: np.ndarray,
    factor_returns: np.ndarray,
    beta: float,
    execution_costs: np.ndarray,
    cash_fraction: float,
    risk_free_rate: float,
) -> dict[str, float]:
    """Decompose total return into components.

    Attribution identity:
        total_return = alpha + beta_return + execution_cost + cash_drag

    Args:
        returns: Array of portfolio returns.
        factor_returns: Array of factor (benchmark) returns.
        beta: Portfolio beta to the factor.
        execution_costs: Array of per-period execution costs (slippage + impact).
        cash_fraction: Average fraction of portfolio in cash.
        risk_free_rate: Annual risk-free rate.

    Returns:
        Dictionary with attribution components (cumulative).
    """
    total = float(np.sum(returns))
    beta_return = float(beta * np.sum(factor_returns))
    exec_cost = float(np.sum(execution_costs))
    daily_rf = risk_free_rate / 252
    cash_drag = float(cash_fraction * daily_rf * len(returns))
    alpha = total - beta_return - exec_cost - cash_drag

    return {
        "total_return": total,
        "alpha": alpha,
        "beta_return": beta_return,
        "execution_cost": exec_cost,
        "cash_drag": cash_drag,
    }


def build_attribution_table(
    attribution: dict[str, float],
) -> pl.DataFrame:
    """Build a tabular view of performance attribution.

    Args:
        attribution: Output of decompose_pnl.

    Returns:
        Polars DataFrame with component breakdown.
    """
    rows = []
    for component, value in attribution.items():
        rows.append({"component": component, "value": value})

    df = pl.DataFrame(rows)
    # Add percentage of total
    total = abs(attribution["total_return"])
    if total > 1e-9:
        df = df.with_columns(
            (pl.col("value") / total * 100).alias("pct_of_total")
        )
    else:
        df = df.with_columns(pl.lit(0.0).alias("pct_of_total"))

    return df


def compute_beta(
    portfolio_returns: np.ndarray, factor_returns: np.ndarray
) -> float:
    """Estimate portfolio beta via OLS.

    Args:
        portfolio_returns: Array of portfolio returns.
        factor_returns: Array of factor returns.

    Returns:
        Beta coefficient.
    """
    if len(portfolio_returns) < 2 or len(factor_returns) < 2:
        return 0.0

    cov_matrix = np.cov(portfolio_returns, factor_returns)
    var_factor = cov_matrix[1, 1]
    if var_factor < 1e-12:
        return 0.0

    return float(cov_matrix[0, 1] / var_factor)
