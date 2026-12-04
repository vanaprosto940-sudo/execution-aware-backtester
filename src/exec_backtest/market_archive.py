"""Bounded append-only Parquet storage for received public events."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

import polars as pl
from pydantic import BaseModel, Field, TypeAdapter

from exec_backtest.bybit import Announcement, Disconnect, Instrument, MarketUpdate, Trade

SCHEMA_VERSION = 1
ARCHIVE_SCHEMA: dict[str, type[pl.DataType] | pl.DataType] = {
    "ordinal": pl.Int64,
    "schema_version": pl.Int64,
    "source": pl.String,
    "kind": pl.String,
    "symbol": pl.String,
    "received_at": pl.Datetime("us", "UTC"),
    "exchange_at": pl.Datetime("us", "UTC"),
    "sequence": pl.Int64,
    "event_id": pl.String,
    "payload": pl.String,
}


class ArchiveLimitError(RuntimeError):
    """The next Parquet batch would exceed the configured byte limit."""


class ArchiveObserverError(RuntimeError):
    """A consumer failed after the corresponding archive batch was committed."""


class Gap(BaseModel):
    kind: Literal["gap"] = "gap"
    source: Literal["capture"] = "capture"
    scope: Literal["market", "announcements"] = "market"
    symbols: tuple[str, ...] = ()
    received_at: datetime
    reason: str


class FundingSettlement(BaseModel):
    """A known settlement with a funding rate and the corresponding mark price."""

    kind: Literal["funding"] = "funding"
    source: Literal["bybit", "fixture"]
    symbol: str
    settled_at: datetime
    received_at: datetime
    rate: Decimal
    mark: Decimal = Field(gt=0)


Event = Trade | MarketUpdate | Disconnect | Announcement | Instrument | Gap | FundingSettlement
_EVENT: TypeAdapter[Event] = TypeAdapter(Annotated[Event, Field(discriminator="kind")])


@dataclass(frozen=True, slots=True)
class RecordedEvent:
    ordinal: int
    event: Event

    def digest_bytes(self) -> bytes:
        return f"{self.ordinal}:".encode() + self.event.model_dump_json().encode() + b"\n"

    @property
    def received_at(self) -> datetime:
        if isinstance(self.event, Announcement):
            return self.event.first_received_at
        return self.event.received_at

    def row(self) -> tuple[object, ...]:
        event = self.event
        symbol = (
            event.symbol
            if isinstance(event, (Instrument, MarketUpdate, Trade, FundingSettlement))
            else None
        )
        exchange_at = event.exchange_at if isinstance(event, (MarketUpdate, Trade)) else None
        if isinstance(event, Announcement):
            exchange_at = event.published_at or event.announcement_at
        sequence = event.sequence if isinstance(event, (MarketUpdate, Trade)) else None
        event_id = event.trade_id if isinstance(event, Trade) else None
        if isinstance(event, Announcement):
            event_id = event.version
        elif isinstance(event, FundingSettlement):
            exchange_at = event.settled_at
            event_id = f"{event.symbol}:{event.settled_at.isoformat()}"
        return (
            self.ordinal,
            SCHEMA_VERSION,
            event.source,
            event.kind,
            symbol,
            self.received_at,
            exchange_at,
            sequence,
            event_id,
            event.model_dump_json(),
        )


def atomic_bytes(path: Path, content: bytes) -> None:
    """Write beside the target, close the temporary file and replace atomically."""
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


class EventArchive:
    """One writer with commit points at complete, atomic Parquet batches."""

    def __init__(
        self,
        directory: Path,
        *,
        max_bytes: int,
        batch_size: int = 512,
        on_commit: Callable[[Sequence[RecordedEvent]], None] | None = None,
    ) -> None:
        if max_bytes < 1 or batch_size < 1:
            raise ValueError("archive byte limit and batch size must be positive")
        self.directory = directory
        self.max_bytes = max_bytes
        self.batch_size = batch_size
        self.on_commit = on_commit
        directory.mkdir(parents=True, exist_ok=True)
        parts = self._parts()
        self.bytes_written = sum(path.stat().st_size for path in parts)
        self.committed_ordinal = (
            int(pl.read_parquet(parts[-1], columns=["ordinal"])["ordinal"][-1]) if parts else 0
        )
        self._pending: list[RecordedEvent] = []

    def _parts(self) -> list[Path]:
        return sorted(self.directory.glob("events-*.parquet"))

    def append(self, event: Event) -> RecordedEvent:
        record = RecordedEvent(self.committed_ordinal + len(self._pending) + 1, event)
        self._pending.append(record)
        if len(self._pending) >= self.batch_size:
            self.flush()
        return record

    def flush(self) -> None:
        if not self._pending:
            return
        data = pl.DataFrame(
            [record.row() for record in self._pending], schema=ARCHIVE_SCHEMA, orient="row"
        )
        output = BytesIO()
        data.write_parquet(output, compression="zstd")
        payload = output.getvalue()
        if self.bytes_written + len(payload) > self.max_bytes:
            raise ArchiveLimitError("configured Parquet disk limit reached")
        path = self.directory / f"events-{self._pending[0].ordinal:020d}.parquet"
        atomic_bytes(path, payload)
        self.committed_ordinal = self._pending[-1].ordinal
        self.bytes_written += len(payload)
        committed, self._pending = self._pending, []
        if self.on_commit is not None:
            self.on_commit(committed)

    def announcement_versions(self) -> Iterator[str]:
        for part in self._parts():
            values = (
                pl.scan_parquet(part).filter(pl.col("kind") == "announcement").select("event_id")
            )
            yield from values.collect()["event_id"].to_list()

    def instrument_symbols(self) -> set[str]:
        """Recover the previously tracked contracts without decoding market updates."""
        parts = self._parts()
        if not parts:
            return set()
        symbols = (
            pl.scan_parquet(parts)
            .filter(pl.col("kind") == "instrument")
            .select("symbol")
            .unique()
            .collect()
        )
        return set(symbols["symbol"].to_list())

    def records(self, *, after: int = 0) -> Iterator[RecordedEvent]:
        """Read the original arrival order and reject missing or unknown records."""
        expected = after + 1
        for part in self._parts():
            rows = (
                pl.scan_parquet(part)
                .filter(pl.col("ordinal") > after)
                .select("ordinal", "schema_version", "payload")
                .collect()
            )
            for ordinal, schema_version, payload in rows.iter_rows():
                if ordinal != expected or schema_version != SCHEMA_VERSION:
                    raise ValueError(f"unexpected archive ordinal or schema in {part.name}")
                expected += 1
                yield RecordedEvent(ordinal, _EVENT.validate_json(payload))
