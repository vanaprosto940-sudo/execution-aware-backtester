#!/usr/bin/env python3
"""Generate synthetic LOB data using Hawkes process for backtester testing.

Usage:
    python generate_synthetic.py --output data/lob_events.parquet --n-events 50000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from exec_backtest.config import DataConfig
from exec_backtest.lob_simulator import generate_synthetic_lob


def generate_and_save(
    output_path: str,
    n_events: int = 10_000,
    seed: int = 42,
) -> Path:
    """Generate synthetic LOB data and save to parquet.

    Args:
        output_path: Path to save the parquet file.
        n_events: Number of events to generate.
        seed: Random seed for reproducibility.

    Returns:
        Path to the generated file.
    """
    config = DataConfig(seed=seed)
    df = generate_synthetic_lob(config=config, n_events=n_events)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(out))
    print(f"Generated {len(df)} LOB events → {out}")
    return out


def generate_ohlcv(
    output_path: str,
    n_bars: int = 1000,
    seed: int = 42,
) -> Path:
    """Generate synthetic OHLCV data for backtest engine testing.

    Args:
        output_path: Path to save the parquet file.
        n_bars: Number of bars to generate.
        seed: Random seed.

    Returns:
        Path to the generated file.
    """
    import numpy as np
    from datetime import datetime, timedelta

    np.random.seed(seed)

    timestamps = [datetime(2023, 1, 2, 9, 30, 0) + timedelta(minutes=i) for i in range(n_bars)]
    symbols = ["AAPL"] * n_bars

    # Geometric Brownian Motion
    mu = 0.0001
    sigma = 0.002
    log_returns = np.random.normal(mu, sigma, n_bars)
    prices = 100.0 * np.exp(np.cumsum(log_returns))

    volumes = np.random.lognormal(mean=14, sigma=1, size=n_bars).astype(int)

    df = pl.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbols,
            "open": prices * (1 + np.random.uniform(-0.001, 0.001, n_bars)),
            "high": prices * (1 + np.abs(np.random.normal(0, 0.002, n_bars))),
            "low": prices * (1 - np.abs(np.random.normal(0, 0.002, n_bars))),
            "close": prices,
            "volume": volumes,
        }
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(out))
    print(f"Generated {len(df)} OHLCV bars → {out}")
    return out


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Generate synthetic market data")
    parser.add_argument("--output", default="data/synthetic_lob.parquet", help="Output path")
    parser.add_argument("--n-events", type=int, default=10_000, help="Number of LOB events")
    parser.add_argument("--ohlcv", action="store_true", help="Generate OHLCV instead of LOB")
    parser.add_argument("--n-bars", type=int, default=1000, help="Number of OHLCV bars")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    if args.ohlcv:
        generate_ohlcv(args.output, n_bars=args.n_bars, seed=args.seed)
    else:
        generate_and_save(args.output, n_events=args.n_events, seed=args.seed)


if __name__ == "__main__":
    main()
