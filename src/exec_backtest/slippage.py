"""Dynamic slippage model with volume/volatility regime-dependent scaling."""

from __future__ import annotations

from numba import njit

from exec_backtest.config import SlippageConfig

__all__ = ["calculate_slippage"]


@njit(cache=True)  # type: ignore[untyped-decorator]
def _slippage_core(
    volume: float,
    volatility: float,
    spread: float,
    participation_rate: float,
    base_slippage_bps: float,
    vol_multiplier_threshold: float,
    vol_multiplier_factor: float,
    spread_factor: float,
) -> float:
    """Numba-optimized core slippage calculation.

    Args:
        volume: Trade volume (shares).
        volatility: Realized volatility.
        spread: Current bid-ask spread.
        participation_rate: Fraction of market volume.
        base_slippage_bps: Base slippage in bps.
        vol_multiplier_threshold: Participation rate threshold.
        vol_multiplier_factor: Multiplier above threshold.
        spread_factor: Spread contribution factor.

    Returns:
        Slippage in basis points.
    """
    # Base component
    slippage = base_slippage_bps

    # Volatility scaling: higher vol → higher slippage
    vol_scale = 1.0 + volatility * 10.0  # 2% vol → 1.2x
    slippage *= vol_scale

    # Non-linear participation penalty
    if participation_rate > vol_multiplier_threshold:
        excess = (
            participation_rate - vol_multiplier_threshold
        ) / vol_multiplier_threshold
        nonlinear_factor = 1.0 + vol_multiplier_factor * (excess**2)
        slippage *= nonlinear_factor

    # Spread contribution
    mid_price = max(spread / 0.001, 1e-9)  # reverse-engineer mid from spread
    spread_bps = (spread / mid_price) * 1e4 if mid_price > 0 else 0.0
    slippage += spread_factor * spread_bps

    return max(slippage, 0.0)


def calculate_slippage(
    volume: float,
    volatility: float,
    spread: float,
    participation_rate: float,
    config: SlippageConfig | None = None,
) -> float:
    """Calculate dynamic slippage in basis points.

    The model accounts for:
    - Base slippage (exchange fees, latency)
    - Volatility scaling
    - Non-linear participation rate penalty (scales quadratically above threshold)
    - Bid-ask spread contribution

    Args:
        volume: Trade volume (number of shares/contracts).
        volatility: Realized volatility (e.g., 0.02 for 2% daily).
        spread: Current bid-ask spread in price units.
        participation_rate: Fraction of total market volume (0-1).
        config: Slippage configuration parameters.

    Returns:
        Estimated slippage in basis points.

    Example:
        >>> cfg = SlippageConfig()
        >>> calculate_slippage(10000, 0.02, 0.05, 0.03, cfg)
        1.2  # approximate
    """
    if config is None:
        config = SlippageConfig()

    if volume <= 0:
        return 0.0

    result = _slippage_core(
        volume=volume,
        volatility=volatility,
        spread=spread,
        participation_rate=participation_rate,
        base_slippage_bps=config.base_slippage_bps,
        vol_multiplier_threshold=config.vol_multiplier_threshold,
        vol_multiplier_factor=config.vol_multiplier_factor,
        spread_factor=config.spread_factor,
    )

    return float(result)
