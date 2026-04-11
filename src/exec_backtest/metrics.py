"""Performance metrics: Deflated Sharpe, CVaR, Max Drawdown, Turnover, Implementation Shortfall."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from exec_backtest.engine import Fill

__all__ = [
    "calc_cost_as_pct_alpha",
    "calc_cvar",
    "calc_deflated_sharpe",
    "calc_max_drawdown",
    "calc_turnover",
]


def calc_deflated_sharpe(
    returns: list[float],
    risk_free_rate: float = 0.05,
    n_trials: int = 1000,
) -> float:
    """Calculate the Deflated Sharpe Ratio (DSR).

    DSR adjusts the observed Sharpe for multiple testing / selection bias
    using the Bailey-Lopez de Prado methodology.

    Args:
        returns: List of periodic returns.
        risk_free_rate: Annual risk-free rate.
        n_trials: Number of independent trials (for deflation).

    Returns:
        Deflated Sharpe Ratio.
    """
    if len(returns) < 2:
        return 0.0

    ret = np.array(returns, dtype=np.float64)
    mu = float(np.mean(ret))
    sigma = float(np.std(ret, ddof=1))

    if sigma < 1e-12:
        return 0.0

    # Annualized Sharpe
    daily_rf = risk_free_rate / 252
    sharpe = (mu - daily_rf) / sigma * math.sqrt(252)

    # Deflation factor (simplified approximation)
    # E[max(X_1, ..., X_N)] ≈ Φ^{-1}(1 - 1/(N * sqrt(pi * ln N)))
    if n_trials <= 1:
        return max(sharpe, 0.0)

    # Approximate expected maximum of N standard normals
    from scipy.stats import norm

    z_score = norm.ppf(
        1 - 1 / (n_trials * math.sqrt(math.pi * math.log(max(n_trials, 2))))
    )
    deflated = max(sharpe - z_score * sigma / math.sqrt(len(returns)), 0.0)

    return float(deflated)


def calc_cvar(returns: list[float], alpha: float = 0.05) -> float:
    """Calculate Conditional Value at Risk (CVaR / Expected Shortfall).

    Args:
        returns: List of returns.
        alpha: Significance level (e.g., 0.05 for 95% CVaR).

    Returns:
        CVaR as a positive number (loss).
    """
    if len(returns) < 2:
        return 0.0

    ret = np.array(returns, dtype=np.float64)
    var_threshold = np.percentile(ret, alpha * 100)
    cvar = float(-np.mean(ret[ret <= var_threshold]))

    return max(cvar, 0.0)


def calc_max_drawdown(equity_curve: list[float]) -> float:
    """Calculate maximum drawdown from an equity curve.

    Args:
        equity_curve: List of NAV values.

    Returns:
        Maximum drawdown as a positive fraction (e.g., 0.15 = 15%).
    """
    if len(equity_curve) < 2:
        return 0.0

    equity = np.array(equity_curve, dtype=np.float64)
    running_max = np.maximum.accumulate(equity)
    drawdown = (equity - running_max) / np.maximum(running_max, 1e-12)
    return float(-np.min(drawdown))


def calc_turnover(fills: list[Fill]) -> float:
    """Calculate portfolio turnover rate.

    Turnover = sum(|trade_value|) / (2 * average_NAV)
    (factor of 2 normalizes for round-trip trades)

    Args:
        fills: List of Fill objects.

    Returns:
        Turnover as a fraction of average NAV.
    """
    if not fills:
        return 0.0

    total_volume = sum(f.fill_quantity * f.fill_price for f in fills)
    # Approximate average NAV (simplified)
    avg_nav = np.mean([f.fill_price * f.fill_quantity for f in fills])
    if avg_nav < 1e-12:
        return 0.0

    return float(total_volume / (2 * avg_nav * len(fills)))


def calc_cost_as_pct_alpha(
    total_execution_cost: float,
    gross_alpha: float,
) -> float:
    """Calculate execution cost as a percentage of gross alpha.

    Args:
        total_execution_cost: Total slippage + impact cost.
        gross_alpha: Gross alpha generated (before costs).

    Returns:
        Cost as percentage of alpha.
    """
    if abs(gross_alpha) < 1e-12:
        return 0.0
    return (total_execution_cost / gross_alpha) * 100
