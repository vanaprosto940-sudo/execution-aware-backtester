"""Measure Bybit announcement reactions from a recorded Parquet market archive."""

import argparse
import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from exec_backtest.bybit import ANNOUNCEMENT_TYPES, Announcement, Instrument
from exec_backtest.market_archive import EventArchive, RecordedEvent
from exec_backtest.market_book import Book, BookError, OrderBooks
from exec_backtest.paper_execution import floor_step

HORIZONS = (1, 5, 10)
SYMBOL = re.compile(r"(?<![A-Z0-9_])[A-Z0-9]+USDT(?![A-Z0-9_])", re.ASCII)
PERPETUAL = re.compile(r"\bPERPETUALS?\b")
SPOT = re.compile(r"\bSPOT\b")
BOOK_WAIT = timedelta(minutes=15)

Missing = Literal[
    "no_quote_in_window",
    "no_executable_book_in_window",
    "market_gap",
    "archive_ended",
    "superseded",
    "trading_ended",
    "instrument_unconfirmed",
]


class Quote(BaseModel):
    ordinal: int
    received_at: datetime
    bid: Decimal
    ask: Decimal
    bid_notional: Decimal
    ask_notional: Decimal
    mid: Decimal
    spread_bps: Decimal

    @classmethod
    def from_book(cls, book: Book, ordinal: int) -> "Quote":
        bid, bid_qty = book.bids[0]
        ask, ask_qty = book.asks[0]
        mid = (bid + ask) / 2
        return cls(
            ordinal=ordinal,
            received_at=book.received_at,
            bid=bid,
            ask=ask,
            bid_notional=bid * bid_qty,
            ask_notional=ask * ask_qty,
            mid=mid,
            spread_bps=(ask - bid) / mid * 10_000,
        )


class Observation(BaseModel):
    target_at: datetime
    quote: Quote | None = None
    mid_return_bps: Decimal | None = None
    missing: Missing | None = None


class WindowReport(BaseModel):
    anchor_at: datetime | None
    baseline: Observation | None
    horizons_minutes: dict[int, Observation]
    missing: Missing | None = None


class Reaction(BaseModel):
    announcement_ordinal: int
    url: str
    version: str
    title: str
    category: str
    received_at: datetime
    published_at: datetime | None
    scheduled_at: datetime | None
    symbol: str | None
    instrument_confirmed_at: datetime | None = None
    skipped: Literal["derivative_scope_unconfirmed", "no_exact_symbol"] | None = None
    from_receipt: WindowReport | None = None
    from_executable_book: WindowReport | None = None


class StudyReport(BaseModel):
    archive_sha256: str
    last_ordinal: int
    max_quote_delay_ms: int
    executable_book_wait_seconds: int
    announcement_gaps: int
    reactions: list[Reaction]


@dataclass
class Window:
    anchor_at: datetime
    max_delay: timedelta
    points: dict[int, Observation] = field(init=False)

    def __post_init__(self) -> None:
        self.points = {
            minute: Observation(target_at=self.anchor_at + timedelta(minutes=minute))
            for minute in (0, *HORIZONS)
        }

    def observe(self, quote: Quote) -> None:
        for point in self.points.values():
            if point.quote is not None or point.missing is not None:
                continue
            if quote.received_at > point.target_at + self.max_delay:
                point.missing = "no_quote_in_window"
            elif quote.received_at >= point.target_at:
                point.quote = quote
                baseline = self.points[0].quote
                if baseline is not None:
                    point.mid_return_bps = (quote.mid / baseline.mid - 1) * 10_000

    def close(self, when: datetime, reason: Missing) -> None:
        for point in self.points.values():
            if point.quote is None and point.missing is None:
                point.missing = (
                    "no_quote_in_window" if when > point.target_at + self.max_delay else reason
                )

    @property
    def complete(self) -> bool:
        return all(
            point.quote is not None or point.missing is not None for point in self.points.values()
        )

    def report(self) -> WindowReport:
        return WindowReport(
            anchor_at=self.anchor_at,
            baseline=self.points[0],
            horizons_minutes={minute: self.points[minute] for minute in HORIZONS},
        )


@dataclass
class ContractReaction:
    row: Reaction
    receipt: Window
    eligible_at: datetime
    stop_at: datetime | None
    executable: Window | None = None
    missing: Missing | None = None

    def observe(self, quote: Quote, executable: bool) -> None:
        when = quote.received_at
        if self.stop_at is not None and when >= self.stop_at:
            self.close(self.stop_at, "trading_ended")
            return
        self.receipt.observe(quote)
        if self.executable is None and self.missing is None:
            if when > self.eligible_at + BOOK_WAIT:
                self.missing = "no_executable_book_in_window"
            elif when >= self.eligible_at and executable:
                self.executable = Window(when, self.receipt.max_delay)
        if self.executable is not None:
            self.executable.observe(quote)

    def close(self, when: datetime, reason: Missing) -> None:
        if self.stop_at is not None and when >= self.stop_at:
            when, reason = self.stop_at, "trading_ended"
        self.receipt.close(when, reason)
        if self.executable is not None:
            self.executable.close(when, reason)
        elif self.missing is None:
            self.missing = (
                "no_executable_book_in_window" if when > self.eligible_at + BOOK_WAIT else reason
            )

    @property
    def complete(self) -> bool:
        return self.receipt.complete and (
            self.missing is not None or (self.executable is not None and self.executable.complete)
        )

    def report(self, when: datetime) -> Reaction:
        self.close(when, "archive_ended")
        if self.row.instrument_confirmed_at is None:
            self.row.from_receipt = WindowReport(
                anchor_at=self.receipt.anchor_at,
                baseline=None,
                horizons_minutes={},
                missing="instrument_unconfirmed",
            )
            self.row.from_executable_book = WindowReport(
                anchor_at=None, baseline=None, horizons_minutes={}, missing="instrument_unconfirmed"
            )
        else:
            self.row.from_receipt = self.receipt.report()
            self.row.from_executable_book = (
                self.executable.report()
                if self.executable is not None
                else WindowReport(
                    anchor_at=None, baseline=None, horizons_minutes={}, missing=self.missing
                )
            )
        return self.row


def _executable(book: Book, instrument: Instrument) -> bool:
    # Require capacity for a minimum order on each side at the best quote.
    for price, available in (book.bids[0], book.asks[0]):
        size = floor_step(available, instrument.qty_step)
        if instrument.max_market_qty is not None:
            size = min(size, floor_step(instrument.max_market_qty, instrument.qty_step))
        if size < instrument.min_qty or size * price < instrument.min_notional:
            return False
    return True


def _candidates(
    event: Announcement,
) -> tuple[list[str], Literal["derivative_scope_unconfirmed", "no_exact_symbol"] | None]:
    title = event.title.upper()
    if SPOT.search(title) or not (
        PERPETUAL.search(title) or any("derivativ" in tag.lower() for tag in event.tags)
    ):
        return [], "derivative_scope_unconfirmed"
    symbols = sorted(set(SYMBOL.findall(title)))
    return (symbols, None) if symbols else ([], "no_exact_symbol")


class _Study:
    def __init__(self, max_delay: timedelta) -> None:
        self.max_delay = max_delay
        self.books = OrderBooks()
        self.instruments: dict[str, Instrument] = {}
        self.active: dict[str, list[ContractReaction]] = defaultdict(list)
        self.rows: list[Reaction | ContractReaction] = []
        self.versions: set[tuple[str, str]] = set()
        self.by_url: dict[str, list[ContractReaction]] = {}
        self.news_gaps = 0

    def announcement(self, event: Announcement, ordinal: int, when: datetime) -> None:
        key = (event.url, event.version)
        if event.category not in ANNOUNCEMENT_TYPES or key in self.versions:
            return
        self.versions.add(key)
        for previous in self.by_url.pop(event.url, ()):
            if previous.executable is None and previous.missing is None:
                previous.missing = (
                    "no_executable_book_in_window"
                    if when > previous.eligible_at + BOOK_WAIT
                    else "superseded"
                )
        symbols, skipped = _candidates(event)
        candidates: Iterable[str | None] = symbols if symbols else (None,)
        for symbol in candidates:
            row = Reaction(
                announcement_ordinal=ordinal,
                url=event.url,
                version=event.version,
                title=event.title,
                category=event.category,
                received_at=event.first_received_at,
                published_at=event.published_at,
                scheduled_at=event.scheduled_at,
                symbol=symbol,
                skipped=skipped,
            )
            if symbol is None:
                self.rows.append(row)
                continue
            listing = event.category == "new_crypto"
            if symbol in self.instruments:
                row.instrument_confirmed_at = self.instruments[symbol].received_at
            reaction = ContractReaction(
                row,
                Window(when, self.max_delay),
                max(when, event.scheduled_at or when) if listing else when,
                None if listing else event.scheduled_at,
            )
            self.rows.append(reaction)
            self.active[symbol].append(reaction)
            self.by_url.setdefault(event.url, []).append(reaction)

    def gap(self, symbols: tuple[str, ...], when: datetime) -> None:
        self.books.invalidate(symbols)
        for symbol in symbols or tuple(self.active):
            for reaction in self.active.get(symbol, ()):
                reaction.close(when, "market_gap")
        # A later instrument record can confirm a candidate, even after its windows close.

    def process(self, record: RecordedEvent, when: datetime) -> None:
        event = record.event
        match event.kind:
            case "instrument":
                self.instruments[event.symbol] = event
                for reaction in self.active.get(event.symbol, ()):
                    if reaction.row.instrument_confirmed_at is None:
                        reaction.row.instrument_confirmed_at = when
            case "announcement":
                self.announcement(event, record.ordinal, when)
            case "gap":
                if event.scope == "announcements":
                    self.news_gaps += 1
                else:
                    self.gap(event.symbols, when)
            case "disconnect":
                self.gap(tuple(topic.rsplit(".", 1)[1] for topic in event.topics), when)
            case "orderbook":
                try:
                    book = self.books.update(event)
                except BookError:
                    self.gap((event.symbol,), when)
                    return
                instrument = self.instruments.get(event.symbol)
                pending = self.active.get(event.symbol)
                if book is None or instrument is None or not pending:
                    return
                if book.received_at != when or not book.bids or not book.asks:
                    return
                quote = Quote.from_book(book, record.ordinal)
                executable = _executable(book, instrument)
                for reaction in pending:
                    reaction.observe(quote, executable)
                self.active[event.symbol] = [row for row in pending if not row.complete]


def study(records: Iterable[RecordedEvent], *, max_quote_delay_ms: int = 5000) -> StudyReport:
    if max_quote_delay_ms <= 0:
        raise ValueError("quote delay must be positive")
    run = _Study(timedelta(milliseconds=max_quote_delay_ms))
    digest = hashlib.sha256()
    when: datetime | None = None
    ordinal = 0
    for record in records:
        if record.ordinal != ordinal + 1:
            raise ValueError("Study requires the complete original arrival sequence")
        digest.update(record.digest_bytes())
        ordinal = record.ordinal
        when = max(when or record.received_at, record.received_at)
        run.process(record, when)
    reactions = []
    for row in run.rows:
        if isinstance(row, ContractReaction):
            assert when is not None
            row = row.report(when)
        reactions.append(row)
    return StudyReport(
        archive_sha256=digest.hexdigest(),
        last_ordinal=ordinal,
        max_quote_delay_ms=max_quote_delay_ms,
        executable_book_wait_seconds=int(BOOK_WAIT.total_seconds()),
        announcement_gaps=run.news_gaps,
        reactions=reactions,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--max-quote-delay-ms", type=int, default=5000)
    args = parser.parse_args()
    if args.max_quote_delay_ms <= 0:
        parser.error("--max-quote-delay-ms must be positive")
    if not any(args.directory.glob("events-*.parquet")):
        parser.error(f"No archived Parquet events in {args.directory}")
    archive = EventArchive(args.directory, max_bytes=1)
    report = study(archive.records(), max_quote_delay_ms=args.max_quote_delay_ms)
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
