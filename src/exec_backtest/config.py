"""Pydantic configuration models for strategy, risk, and data parameters."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    """Configuration for data source and preprocessing."""

    source: Literal["synthetic", "csv", "parquet", "api"] = "synthetic"
    start_date: datetime = Field(default_factory=lambda: datetime(2023, 1, 1))
    end_date: datetime = Field(default_factory=lambda: datetime(2023, 12, 31))
    symbols: list[str] = Field(default_factory=lambda: ["AAPL", "MSFT"])
    freq: str = "1min"
    seed: int = 42
    data_path: str | None = None

    @field_validator("freq")
    @classmethod
    def validate_freq(cls, v: str) -> str:
        valid_freqs = {"1min", "5min", "15min", "1h", "1d"}
        if v not in valid_freqs:
            raise ValueError(f"Frequency must be one of {valid_freqs}, got '{v}'")
        return v


class AlmgrenChrissConfig(BaseModel):
    """Parameters for the Almgren-Chriss impact model."""

    eta: float = Field(
        default=1e-6,
        description="Permanent impact coefficient (price move per unit traded).",
    )
    lambda_: float = Field(
        default=2.5e-6,
        description="Temporary impact coefficient (slippage per unit traded).",
    )
    gamma: float = Field(
        default=1e-4,
        description="Non-linear impact exponent (typically 0.5–1.0).",
    )
    volatility: float = Field(
        default=0.02, description="Daily volatility of the asset."
    )
    adv: float = Field(default=1_000_000, description="Average daily volume (shares).")

    @field_validator("eta", "lambda_", "gamma", "volatility", "adv")
    @classmethod
    def validate_positive(cls, v: float, info: Any) -> float:
        if v <= 0:
            raise ValueError(f"{info.field_name} must be positive, got {v}")
        return v


class RiskConfig(BaseModel):
    """Risk management and portfolio parameters."""

    initial_capital: float = 1_000_000.0
    max_position_pct: float = Field(
        default=0.10, le=1.0, gt=0, description="Max position as % of NAV"
    )
    max_leverage: float = Field(
        default=1.0, ge=1.0, description="Maximum leverage ratio"
    )
    stop_loss_pct: float = Field(
        default=0.02, ge=0, le=1, description="Per-trade stop loss"
    )
    margin_requirement: float = Field(
        default=0.5, ge=0, le=1, description="Margin requirement fraction"
    )
    risk_free_rate: float = Field(
        default=0.05, ge=0, description="Annual risk-free rate"
    )

    almgren_chriss: AlmgrenChrissConfig = Field(default_factory=AlmgrenChrissConfig)


class SlippageConfig(BaseModel):
    """Dynamic slippage model parameters."""

    base_slippage_bps: float = Field(
        default=1.0, ge=0, description="Base slippage in bps"
    )
    vol_multiplier_threshold: float = Field(
        default=0.05,
        gt=0,
        le=1.0,
        description="Participation rate threshold for non-linear scaling",
    )
    vol_multiplier_factor: float = Field(
        default=3.0, ge=1, description="Multiplier when threshold exceeded"
    )
    spread_factor: float = Field(
        default=0.5, ge=0, description="Spread contribution factor"
    )


class StrategyConfig(BaseModel):
    """Strategy-level configuration."""

    name: str = "momentum"
    lookback: int = Field(default=20, gt=0, description="Signal lookback window")
    threshold: float = Field(default=0.0, description="Signal entry threshold")
    rebalance_freq: str = "1d"
    max_orders_per_step: int = Field(default=10, gt=0)

    @field_validator("lookback", "max_orders_per_step")
    @classmethod
    def validate_positive_int(cls, v: int, info: Any) -> int:
        if v <= 0:
            raise ValueError(f"{info.field_name} must be positive, got {v}")
        return v


class BacktestConfig(BaseModel):
    """Top-level backtest configuration."""

    data: DataConfig = Field(default_factory=DataConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    slippage: SlippageConfig = Field(default_factory=SlippageConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    output_dir: str = "output"
    verbose: bool = False
