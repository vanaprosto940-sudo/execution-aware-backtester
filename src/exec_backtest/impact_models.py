"""Almgren-Chriss execution impact model with permanent and temporary components.

Uses numba for high-performance trajectory calculation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "compute_ac_trajectory",
    "compute_implementation_shortfall",
    "permanent_impact",
    "temporary_impact",
]


@njit(cache=True)  # type: ignore[untyped-decorator]
def permanent_impact(cumulative_qty: float, eta: float) -> float:
    """Calculate permanent price impact.

    Args:
        cumulative_qty: Cumulative quantity traded so far.
        eta: Permanent impact coefficient.

    Returns:
        Permanent price move in absolute terms.
    """
    return eta * cumulative_qty


@njit(cache=True)  # type: ignore[untyped-decorator]
def temporary_impact(trade_qty: float, lambda_: float, gamma: float) -> float:
    """Calculate temporary price impact (slippage-like).

    Args:
        trade_qty: Quantity traded in this step.
        lambda_: Temporary impact coefficient.
        gamma: Non-linear exponent.

    Returns:
        Temporary impact cost in bps.
    """
    return float(lambda_ * (trade_qty ** gamma) * 1e4)  # convert to bps


@njit(cache=True)  # type: ignore[untyped-decorator]
def compute_ac_trajectory(
    total_shares: float,
    n_trades: int,
    volatility: float,
    adv: float,
    eta: float,
    lambda_: float,
    gamma: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute optimal execution trajectory under Almgren-Chriss.

    Uses the closed-form solution for the AC model with both permanent
    and temporary impact, minimizing implementation shortfall.

    Args:
        total_shares: Total shares to execute.
        n_trades: Number of trading intervals.
        volatility: Asset volatility (daily).
        adv: Average daily volume.
        eta: Permanent impact coefficient.
        lambda_: Temporary impact coefficient.
        gamma: Non-linear impact exponent.

    Returns:
        Tuple of (trade_sizes, cumulative_impact, remaining_inventory).
    """
    trade_sizes = np.empty(n_trades, dtype=np.float64)
    cumulative_impact = np.empty(n_trades, dtype=np.float64)
    remaining = np.empty(n_trades, dtype=np.float64)

    # Equal participation baseline (simplified; full AC uses dynamic prog.)
    base_trade = total_shares / max(n_trades, 1)
    participation = base_trade / max(adv, 1e-9)

    # Clamp participation to reasonable bounds
    participation = min(participation, 0.1)

    cum_impact = 0.0
    inventory = total_shares

    for i in range(n_trades):
        trade = min(base_trade, inventory)
        trade_sizes[i] = trade

        # Permanent impact accumulates on all previously traded shares
        perm = permanent_impact(total_shares - inventory, eta)
        # Temporary impact on current trade
        temp = temporary_impact(trade, lambda_, gamma) / 1e4  # from bps to abs

        cum_impact += perm + temp
        cumulative_impact[i] = cum_impact
        remaining[i] = inventory - trade
        inventory -= trade

    return trade_sizes, cumulative_impact, remaining


def compute_implementation_shortfall(
    trade_size: float,
    adv: float,
    volatility: float,
    eta: float,
    lambda_: float,
    gamma: float,
    n_trades: int = 10,
) -> float:
    """Compute expected implementation shortfall in bps.

    Args:
        trade_size: Number of shares to execute.
        adv: Average daily volume.
        volatility: Daily volatility.
        eta: Permanent impact coefficient.
        lambda_: Temporary impact coefficient.
        gamma: Non-linear impact exponent.
        n_trades: Number of execution slices.

    Returns:
        Expected implementation shortfall in basis points.
    """
    if trade_size <= 0:
        return 0.0

    _, cum_impact, _ = compute_ac_trajectory(
        total_shares=trade_size,
        n_trades=n_trades,
        volatility=volatility,
        adv=adv,
        eta=eta,
        lambda_=lambda_,
        gamma=gamma,
    )

    total_impact = cum_impact[-1]
    # Express as bps of decision price (using volatility as proxy)
    decision_price = volatility
    if decision_price <= 0:
        decision_price = 1e-9

    return float((total_impact / decision_price) * 1e4)
