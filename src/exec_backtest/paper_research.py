"""Offline signal horizons and isolated entry / exit experiments on a pilot archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any

from exec_backtest.market_archive import EventArchive, RecordedEvent, atomic_bytes
from exec_backtest.market_book import Book
from exec_backtest.momentum import Features
from exec_backtest.paper_compare import check_pilot, summarize
from exec_backtest.paper_execution import ZERO, Position, Side, execute_ioc, floor_step, opposite
from exec_backtest.paper_replay import PaperOrder, PaperReplay, PaperSettings, ReplayGroup

D = Decimal
HORIZONS = (30, 60, 180, 300, 900)
SECOND = timedelta(seconds=1)
MAX_GAP = 2 * SECOND
DEPTH = 5
IMBALANCE = D("0.10")
TREND_BPS = D(5)
TARGET_BPS = D(5)
ARM_BPS = D(10)
GIVEBACK_BPS = D(5)


def exit_bps(position: Position, book: Book, limit: Decimal, step: Decimal) -> Decimal | None:
    """Full-size IOC estimate in basis points of entry notional, net of both fees."""
    fills = execute_ioc(
        book, opposite(position.side), position.quantity, limit, step, position.fee_rate
    )
    if sum((f.quantity for f in fills), ZERO) != position.quantity:
        return None
    value = position.quantity * position.entry_price
    net = sum((position.pnl(f.price, f.quantity) - f.fee for f in fills), ZERO)
    return (net - value * position.fee_rate) * 10_000 / value


@dataclass
class Probe:
    ordinal: int
    position: Position
    horizon: int
    due: datetime
    sent: datetime | None = None
    limit: Decimal = ZERO
    status: str = "end_of_archive"
    net_bps: Decimal | None = None


class Horizons:
    """Independent hypothetical exits from actual fills. These never enter the portfolio."""

    def __init__(self, settings: PaperSettings) -> None:
        self.latency = timedelta(milliseconds=settings.latency_ms)
        self.lifetime = timedelta(milliseconds=settings.approval_lifetime_ms)
        self.pending: dict[str, list[Probe]] = defaultdict(list)
        self.samples: list[Probe] = []

    def start(self, ordinal: int, position: Position) -> None:
        entry = replace(position)  # later partial closes mutate the account's position
        for seconds in HORIZONS:
            item = Probe(ordinal, entry, seconds, entry.opened_at + seconds * SECOND)
            self.pending[entry.symbol].append(item)
            self.samples.append(item)

    def invalidate(self, symbol: str) -> None:
        for item in self.pending.pop(symbol, []):
            item.status = "gap"

    def update(self, run: PaperReplay, book: Book) -> None:
        pending = self.pending.get(book.symbol)
        if not pending:
            return
        now = run.when
        for item in pending[:]:
            if now < item.due:
                continue
            if item.sent is None:
                if now - item.due > MAX_GAP:
                    item.status = "late_quote"
                else:
                    item.sent = now
                    side = opposite(item.position.side)
                    price = run._limit(book, side)
                    tick = run.instruments[book.symbol].tick_size
                    item.limit = floor_step(price, tick)
                    if side == "Sell" and item.limit < price:
                        item.limit += tick
                    continue
            elif now - item.sent > self.lifetime:
                item.status = "expired"
            elif now - item.sent < self.latency:
                continue
            else:
                item.net_bps = exit_bps(
                    item.position, book, item.limit, run.instruments[book.symbol].qty_step
                )
                item.status = "filled" if item.net_bps is not None else "not_fully_filled"
            pending.remove(item)

    def report(self) -> dict[str, Any]:
        counts = Counter(item.ordinal for item in self.samples if item.net_bps is not None)
        paired = {key for key, count in counts.items() if count == len(HORIZONS)}
        stats = {}
        for seconds in HORIZONS:
            items = [item for item in self.samples if item.horizon == seconds]
            values = [i.net_bps for i in items if i.net_bps is not None]
            common = [i.net_bps for i in items if i.ordinal in paired and i.net_bps is not None]
            stats[seconds] = {
                "counts": dict(Counter(i.status for i in items)),
                "winners": sum(x > 0 for x in values),
                "mean_net_bps": sum(values, ZERO) / len(values) if values else None,
                "median_net_bps": median(values) if values else None,
                "paired_mean_net_bps": sum(common, ZERO) / len(common) if common else None,
            }
        return {
            "paired_entries": len(paired),
            "horizons_seconds": stats,
            "observations": [
                {
                    "entry_ordinal": i.ordinal,
                    "at": i.position.opened_at.isoformat(),
                    "symbol": i.position.symbol,
                    "side": i.position.side,
                    "seconds": i.horizon,
                    "status": i.status,
                    "net_bps": i.net_bps,
                }
                for i in self.samples
            ],
        }


class PriorTrend:
    """One sample per second or slower. Leave the last 30 seconds to the entry signal."""

    def __init__(self) -> None:
        self.history: deque[tuple[datetime, Decimal]] = deque()

    def observe(self, now: datetime, book: Book) -> None:
        if self.history and now - self.history[-1][0] < SECOND:
            return
        self.history.append((now, (book.bids[0][0] + book.asks[0][0]) / 2))
        cutoff = now - 152 * SECOND
        while self.history and self.history[0][0] < cutoff:
            self.history.popleft()

    def _asof(self, when: datetime) -> Decimal | None:
        return next((p for t, p in reversed(self.history) if when - MAX_GAP <= t <= when), None)

    def aligned(self, now: datetime, direction: int) -> bool:
        start = self._asof(now - 150 * SECOND)
        end = self._asof(now - 30 * SECOND)
        return (
            start is not None
            and end is not None
            and direction * (end / start - 1) * 10_000 >= TREND_BPS
        )


def aligned_depth(book: Book, direction: int) -> bool:
    if min(len(book.bids), len(book.asks)) < DEPTH:
        return False
    bids = sum((q for _, q in book.bids[:DEPTH]), ZERO)
    asks = sum((q for _, q in book.asks[:DEPTH]), ZERO)
    return direction * (bids - asks) >= IMBALANCE * (bids + asks)


@dataclass(frozen=True)
class Trial:
    trend: bool = False
    depth: bool = False
    target: bool = False
    trail: bool = False


TRIALS = {
    "baseline": Trial(),
    "selective": Trial(),
    "pause": Trial(),
    "pause_depth": Trial(depth=True),
    "pause_trend": Trial(trend=True),
    "pause_both": Trial(depth=True, trend=True),
    "pause_target": Trial(target=True),
    "pause_trail": Trial(trail=True),
    "pause_both_trail": Trial(trend=True, depth=True, trail=True),
}


def scenarios() -> list[PaperSettings]:
    return [
        PaperSettings(
            run_id=name,
            strategy=(
                "price_flow"
                if name == "baseline"
                else "flow_selective" if name == "selective" else "flow_pause"
            ),
        )
        for name in TRIALS
    ]


class ResearchReplay(PaperReplay):
    """Experimental rules scoped to this offline command."""

    def __init__(self, settings: PaperSettings) -> None:
        super().__init__(settings)
        self.trial = TRIALS[settings.run_id]
        self.probes = Horizons(settings) if settings.run_id in ("baseline", "pause") else None
        self.trends: dict[str, PriorTrend] = defaultdict(PriorTrend)
        self.previous: dict[str, datetime] = {}
        self.best_bps = ZERO
        self.trigger = ""

    def _forget(self, symbol: str) -> None:
        self.previous.pop(symbol, None)
        self.trends.pop(symbol, None)
        if self.probes:
            self.probes.invalidate(symbol)
        if self.account.position and self.account.position.symbol == symbol:
            self.best_bps = ZERO

    def _gap(self, symbols: tuple[str, ...], reason: str) -> None:
        for symbol in symbols or tuple(self.previous):
            self._forget(symbol)
        super()._gap(symbols, reason)

    def _on_book(self, book: Book) -> None:
        symbol = book.symbol
        if self.probes or self.trial.trend or self.trial.trail:
            previous = self.previous.get(symbol)
            if not book.fresh(self.when, MAX_GAP) or (previous and self.when - previous > MAX_GAP):
                self._forget(symbol)
            if book.fresh(self.when, MAX_GAP):
                self.previous[symbol] = self.when
                if self.trial.trend:
                    self.trends[symbol].observe(self.when, book)
                if self.probes:
                    self.probes.update(self, book)
        flat = self.account.position is None
        super()._on_book(book)
        if flat and self.account.position is not None:
            self.best_bps = ZERO
            self.trigger = ""
            if self.probes:
                self.probes.start(self.ordinal, self.account.position)

    def _entry(self, book: Book, features: Features | None) -> PaperOrder | None:
        order = super()._entry(book, features)
        if order is None:
            return None
        direction = 1 if order.side == "Buy" else -1
        if self.trial.depth and not aligned_depth(book, direction):
            return None
        if self.trial.trend and not self.trends[book.symbol].aligned(self.when, direction):
            return None
        return order

    def _position_exit(self, book: Book, features: Features | None) -> PaperOrder | None:
        original = super()._position_exit(book, features)
        if original or not (self.trial.target or self.trial.trail):
            return original
        position = self.account.position
        if position is None or position.symbol != book.symbol:
            return None
        side: Side = opposite(position.side)
        limit = self._limit(book, side)
        if not self.trigger:
            bps = exit_bps(position, book, limit, self.instruments[book.symbol].qty_step)
            if bps is None:
                return None
            self.best_bps = max(self.best_bps, bps)
            if self.trial.target and bps >= TARGET_BPS:
                self.trigger = "net_target"
            elif (
                self.trial.trail
                and self.best_bps >= ARM_BPS
                and self.best_bps - bps >= GIVEBACK_BPS
            ):
                self.trigger = "net_trail"
        if not self.trigger:
            return None
        return PaperOrder(
            order_id=f"{self.trigger}-{self.ordinal}-{book.symbol}",
            after_ordinal=self.ordinal,
            symbol=book.symbol,
            action="close",
            side=side,
            quantity=position.quantity,
            limit=limit,
            features={"exit_reason": self.trigger, "best_net_bps": str(self.best_bps)},
        )


def research(records: Iterable[RecordedEvent], journal: Path) -> dict[str, Any]:
    group = ReplayGroup(scenarios(), run_type=ResearchReplay)
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.digest_bytes())
        group.step(record)
        if record.ordinal % 100_000 == 0:
            print(f"Processed {record.ordinal:,} events", file=sys.stderr, flush=True)
    if not group.runs[0].ordinal:
        raise ValueError("Empty event archive")
    hashes = {"archive_sha256": digest.hexdigest(), "orders_sha256": hashlib.sha256().hexdigest()}
    baseline = group.runs[0].result().model_copy(update=hashes)
    runs = {}
    studies = {}
    for run in group.runs:
        assert isinstance(run, ResearchReplay)
        name = run.settings.run_id
        row = summarize(run.result())
        row["rules"] = asdict(run.trial)
        row["net_per_close"] = row["closed_after_fees"] / row["closed"] if row["closed"] else None
        row["exit_orders_filled"] = dict(
            Counter(
                oid.split("-")[0]
                for oid in {
                    e.details["order_id"]
                    for e in run.events
                    if e.kind == "fill" and e.details["action"] == "close"
                }
            )
        )
        runs[name] = row
        if run.probes:
            studies[name] = run.probes.report()
    return {
        "pilot_check": check_pilot(journal, baseline),
        "events": baseline.last_ordinal,
        "archive_sha256": digest.hexdigest(),
        "runs": runs,
        "entry_studies": studies,
        "parameters": {
            "depth_levels": DEPTH,
            "imbalance": IMBALANCE,
            "prior_trend_bps": TREND_BPS,
            "target_bps": TARGET_BPS,
            "arm_bps": ARM_BPS,
            "giveback_bps": GIVEBACK_BPS,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory.resolve()
    if not directory.is_dir():
        parser.error(f"Missing directory: {directory}")
    archive = EventArchive(directory, max_bytes=1)
    print(f"Reading {archive.committed_ordinal:,} events", file=sys.stderr, flush=True)
    report = research(archive.records(), directory / "paper.sqlite")
    if report["events"] != archive.committed_ordinal:
        raise ValueError("Archive changed during replay. Stop capture and retry.")
    output = directory.parent / f"research-{datetime.now(UTC):%Y%m%d-%H%M%S-%f}.json"
    atomic_bytes(output, json.dumps(report, indent=2, default=str, sort_keys=True).encode())
    print(f"Pilot check: {report['pilot_check']}")
    print("Scenario             Closed  Net closed   Per trade    Max DD   Open qty")
    for name, row in report["runs"].items():
        avg = row["net_per_close"]
        mean = f"{avg:.5f}" if avg is not None else "n/a"
        print(
            f"{name:20} {row['closed']:6} {row['closed_after_fees']:11.5f} "
            f"{mean:>11} {row['max_drawdown_pct']:8.2f}% {row['open_quantity']:10}"
        )
    print(f"Saved {output}")
    if report["pilot_check"] != "matched":
        print("Unverified control. Inspect the pilot and archive before interpreting results.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
