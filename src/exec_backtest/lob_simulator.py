"""Limit Order Book simulator using Hawkes process for event generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl
from numba import njit

from exec_backtest.config import DataConfig

__all__ = [
    "build_lob_from_events",
    "generate_hawkes_events",
    "generate_synthetic_lob",
]

LOB_SCHEMA: dict[str, type] = {
    "timestamp": pl.Datetime,
    "event_type": pl.Utf8,  # "ORDER", "CANCEL", "TRADE"
    "side": pl.Utf8,  # "BID", "ASK"
    "price": pl.Float64,
    "quantity": pl.Float64,
    "order_id": pl.Int64,
}


@dataclass
class LOBEvent:
    """A single LOB event."""

    timestamp: datetime
    event_type: str
    side: str
    price: float
    quantity: float
    order_id: int


@njit(cache=True)  # type: ignore[untyped-decorator]
def _simulate_hawkes(
    baseline_rate: float,
    excitation: float,
    decay: float,
    horizon: float,
    seed: int,
    max_events: int = 50_000,
) -> np.ndarray:
    """Simulate a univariate Hawkes process using Ogata's thinning method.

    Args:
        baseline_rate: Base intensity (lambda_0).
        excitation: Jump size in intensity after each event (alpha).
        decay: Exponential decay rate (beta).
        horizon: Simulation time horizon.
        seed: Random seed.
        max_events: Safety limit on number of events.

    Returns:
        Sorted array of event timestamps.
    """
    np.random.seed(seed)
    events: list[float] = []
    t = 0.0
    intensity = baseline_rate

    while t < horizon and len(events) < max_events:
        # Propose next event from Poisson process with upper bound
        proposed = t - np.log(np.random.uniform()) / max(intensity, 1e-9)
        if proposed >= horizon:
            break

        # Compute actual intensity at proposed time
        actual_intensity = baseline_rate
        for evt in events:
            actual_intensity += excitation * np.exp(-decay * (proposed - evt))

        # Acceptance-rejection
        if np.random.uniform() < actual_intensity / max(intensity, 1e-9):
            events.append(proposed)
            t = proposed
            intensity = actual_intensity
        else:
            t = proposed
            intensity = baseline_rate
            for evt in events:
                intensity += excitation * np.exp(-decay * (t - evt))

    return np.array(events)


def generate_hawkes_events(
    n_events: int,
    baseline_rate: float = 5.0,
    excitation: float = 0.5,
    decay: float = 1.0,
    horizon: float = 3600.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate synthetic event timestamps using a Hawkes process.

    Args:
        n_events: Target number of events (used to scale horizon).
        baseline_rate: Base arrival rate.
        excitation: Self-excitation magnitude.
        decay: Decay rate of excitation.
        horizon: Time horizon in seconds.
        seed: Random seed for reproducibility.

    Returns:
        Array of event timestamps (seconds from start).
    """
    events = _simulate_hawkes(
        baseline_rate=baseline_rate,
        excitation=excitation,
        decay=decay,
        horizon=horizon,
        seed=seed,
    )
    return events  # type: ignore[no-any-return]


def _match_orders(
    bids: list[tuple[float, float, int, datetime]],
    asks: list[tuple[float, float, int, datetime]],
) -> list[LOBEvent]:
    """Match orders using price-time priority.

    Args:
        bids: List of (price, qty, order_id, timestamp) for bids.
        asks: List of (price, qty, order_id, timestamp) for asks.

    Returns:
        List of trade events from matching.
    """
    # Sort: highest bid first, lowest ask first; time priority for ties
    bids.sort(key=lambda x: (-x[0], x[3]))
    asks.sort(key=lambda x: (x[0], x[3]))

    trades: list[LOBEvent] = []
    bi = 0
    ai = 0

    while bi < len(bids) and ai < len(asks):
        bid_price, bid_qty, bid_id, bid_ts = bids[bi]
        ask_price, ask_qty, ask_id, ask_ts = asks[ai]

        if bid_price >= ask_price:
            # Match
            trade_qty = min(bid_qty, ask_qty)
            trade_price = ask_price  # aggressor pays spread
            trade_ts = max(bid_ts, ask_ts)

            trades.append(
                LOBEvent(
                    timestamp=trade_ts,
                    event_type="TRADE",
                    side="MATCHED",
                    price=trade_price,
                    quantity=trade_qty,
                    order_id=max(bid_id, ask_id),
                )
            )

            bids[bi] = (bid_price, bid_qty - trade_qty, bid_id, bid_ts)
            asks[ai] = (ask_price, ask_qty - trade_qty, ask_id, ask_ts)

            if bids[bi][1] <= 1e-9:
                bi += 1
            if asks[ai][1] <= 1e-9:
                ai += 1
        else:
            break

    return trades


def build_lob_from_events(events: list[LOBEvent]) -> pl.DataFrame:
    """Build a polars DataFrame from LOB events with schema enforcement.

    Args:
        events: List of LOBEvent objects.

    Returns:
        Polars DataFrame conforming to LOB_SCHEMA.
    """
    if not events:
        return pl.DataFrame(schema=LOB_SCHEMA)

    data = {
        "timestamp": [e.timestamp for e in events],
        "event_type": [e.event_type for e in events],
        "side": [e.side for e in events],
        "price": [e.price for e in events],
        "quantity": [e.quantity for e in events],
        "order_id": [e.order_id for e in events],
    }

    df = pl.DataFrame(data).cast(
        {
            "timestamp": pl.Datetime,
            "event_type": pl.Utf8,
            "side": pl.Utf8,
            "price": pl.Float64,
            "quantity": pl.Float64,
            "order_id": pl.Int64,
        }
    )
    return df


def generate_synthetic_lob(
    config: DataConfig | None = None,
    n_events: int = 10_000,
    base_price: float = 100.0,
    price_tick: float = 0.01,
) -> pl.DataFrame:
    """Generate a synthetic LOB using Hawkes process and order matching.

    Args:
        config: Data configuration (for seed).
        n_events: Number of events to generate.
        base_price: Center price for the book.
        price_tick: Minimum price increment.

    Returns:
        Polars DataFrame with LOB events.
    """
    if config is None:
        config = DataConfig()

    seed = config.seed
    np.random.seed(seed)

    # Generate event timestamps
    timestamps = generate_hawkes_events(
        n_events=n_events,
        baseline_rate=5.0,
        excitation=2.0,
        decay=1.0,
        horizon=3600.0,
        seed=seed,
    )

    start_time = datetime(2023, 1, 2, 9, 30, 0)
    events: list[LOBEvent] = []
    order_id = 0

    bids: list[tuple[float, float, int, datetime]] = []
    asks: list[tuple[float, float, int, datetime]] = []

    for _i, ts in enumerate(timestamps):
        event_time = start_time + timedelta(seconds=float(ts))
        rng_val = np.random.uniform()

        if rng_val < 0.45:
            # New limit order
            side = "BID" if np.random.uniform() < 0.5 else "ASK"
            offset = np.random.exponential(scale=0.5)
            if side == "BID":
                price = round(base_price - offset, 2)
            else:
                price = round(base_price + offset, 2)
            qty = np.random.lognormal(mean=3.0, sigma=1.0)
            order_id += 1

            evt = LOBEvent(
                timestamp=event_time,
                event_type="ORDER",
                side=side,
                price=price,
                quantity=qty,
                order_id=order_id,
            )
            events.append(evt)

            if side == "BID":
                bids.append((price, qty, order_id, event_time))
            else:
                asks.append((price, qty, order_id, event_time))

        elif rng_val < 0.75:
            # Cancel random order
            if np.random.uniform() < 0.5 and bids:
                idx = np.random.randint(0, len(bids))
                _, _, cid, _ = bids[idx]
                events.append(
                    LOBEvent(
                        timestamp=event_time,
                        event_type="CANCEL",
                        side="BID",
                        price=bids[idx][0],
                        quantity=bids[idx][1],
                        order_id=cid,
                    )
                )
                bids.pop(idx)
            elif asks:
                idx = np.random.randint(0, len(asks))
                _, _, cid, _cts = asks[idx]
                events.append(
                    LOBEvent(
                        timestamp=event_time,
                        event_type="CANCEL",
                        side="ASK",
                        price=asks[idx][0],
                        quantity=asks[idx][1],
                        order_id=cid,
                    )
                )
                asks.pop(idx)
        else:
            # Attempt matching
            trades = _match_orders(bids, asks)
            events.extend(trades)

    df = build_lob_from_events(events)
    return df
