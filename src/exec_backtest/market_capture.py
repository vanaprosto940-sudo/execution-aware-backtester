"""Capture Bybit observations to Parquet and record interruptions explicitly."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
from filelock import FileLock
from filelock import Timeout as LockTimeout

from exec_backtest.bybit import (
    DEFAULT_SYMBOLS,
    REST_URL,
    BybitError,
    BybitPublicStream,
    BybitREST,
    Disconnect,
    MarketUpdate,
    Trade,
    utc_now,
)
from exec_backtest.market_archive import (
    ArchiveLimitError,
    ArchiveObserverError,
    Event,
    EventArchive,
    Gap,
    atomic_bytes,
)
from exec_backtest.market_book import BookError, OrderBooks


class CaptureOverflowError(RuntimeError):
    """A public update could not be enqueued and continuity was lost."""


@dataclass(frozen=True, slots=True)
class CaptureReport:
    started_at: str
    ended_at: str
    elapsed_seconds: float
    reason: str
    detail: str
    recorded_events: int
    parquet_bytes_added: int
    received_counts: dict[str, int]
    symbols_with_snapshots: tuple[str, ...]
    feed_delay_mean_ms: float | None
    feed_delay_max_ms: float | None


def _first_error(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


async def capture(
    archive: EventArchive,
    api: BybitREST,
    stream: BybitPublicStream,
    symbols: Iterable[str],
    *,
    seconds: float | None = None,
    queue_size: int = 8192,
    announcement_interval: float = 60,
    flush_interval: float | None = None,
) -> CaptureReport:
    """Record one observation session. A stopped session always requires new snapshots."""
    symbols = tuple(dict.fromkeys(symbols))
    if not symbols or queue_size < 1 or announcement_interval <= 0:
        raise ValueError("capture requires symbols, positive queue size and polling interval")
    if seconds is not None and seconds <= 0:
        raise ValueError("capture duration must be positive")
    if flush_interval is not None and flush_interval <= 0:
        raise ValueError("flush interval must be positive")

    queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=queue_size)
    counts: Counter[str] = Counter()
    snapshots: set[str] = set()
    books = OrderBooks()
    started_at = utc_now()
    loop = asyncio.get_running_loop()
    initial_elapsed = loop.time()
    initial_ordinal = archive.committed_ordinal
    initial_bytes = archive.bytes_written
    reason, detail = "duration_limit", ""
    delay_count = 0
    delay_total = 0.0
    delay_max = 0.0

    def emit(event: Event) -> None:
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull as exc:
            raise CaptureOverflowError("market capture queue full") from exc

    def write(event: Event) -> None:
        nonlocal delay_count, delay_total, delay_max
        archive.append(event)
        if isinstance(event, (MarketUpdate, Trade)):
            counts[f"{event.symbol}.{event.kind}"] += 1
            delay = (event.received_at - event.exchange_at).total_seconds() * 1000
            if delay < 0:
                counts["negative_feed_delay"] += 1
            else:
                delay_count += 1
                delay_total += delay
                delay_max = max(delay_max, delay)
        else:
            counts[event.kind] += 1
        if isinstance(event, Disconnect):
            books.disconnect(event)
        elif isinstance(event, Gap) and event.scope == "market":
            books.invalidate(event.symbols)
        elif isinstance(event, MarketUpdate):
            book = books.update(event)
            if book is not None and event.update_type == "snapshot":
                snapshots.add(event.symbol)

    async def news() -> None:
        while True:
            try:
                async for announcement in api.poll_announcements():
                    emit(announcement)
            except (httpx.HTTPError, BybitError, ValueError, KeyError) as exc:
                emit(
                    Gap(
                        scope="announcements",
                        received_at=utc_now(),
                        reason=f"announcements_unavailable: {exc}",
                    )
                )
            await asyncio.sleep(announcement_interval)

    try:
        write(Gap(received_at=started_at, reason="capture_started"))
        instruments = await api.instruments()
        missing = set(symbols) - instruments.keys()
        if missing:
            raise BybitError(f"Symbols unavailable as trading USDT perpetuals: {sorted(missing)}")
        for symbol in symbols:
            write(instruments[symbol])
        async with asyncio.timeout(seconds):
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(stream.run(symbols, emit))
                tasks.create_task(news())
                flush_at = loop.time() + flush_interval if flush_interval is not None else None
                while True:
                    try:
                        async with asyncio.timeout_at(flush_at):
                            event = await queue.get()
                    except TimeoutError:
                        archive.flush()
                        assert flush_interval is not None
                        flush_at = loop.time() + flush_interval
                    else:
                        write(event)
                        if flush_at is not None and loop.time() >= flush_at:
                            archive.flush()
                            assert flush_interval is not None
                            flush_at = loop.time() + flush_interval
    except TimeoutError:
        pass
    except asyncio.CancelledError:
        reason = "capture_interrupted"
        raise
    except (
        ExceptionGroup,
        ArchiveLimitError,
        ArchiveObserverError,
        httpx.HTTPError,
        BybitError,
        OSError,
        ValueError,
        KeyError,
    ) as exc:
        error = _first_error(exc)
        detail = str(error)
        if isinstance(error, ArchiveLimitError):
            reason = "disk_limit"
        elif isinstance(error, ArchiveObserverError):
            reason = "checkpoint_error"
        elif isinstance(error, CaptureOverflowError):
            reason = "queue_overflow"
        elif isinstance(error, OSError):
            reason = "disk_error"
        else:
            reason = "market_error"
    finally:
        ended_at = utc_now()
        try:
            if reason in {"duration_limit", "capture_interrupted", "queue_overflow"}:
                while not queue.empty():
                    write(queue.get_nowait())
        except BookError as exc:
            reason, detail = "market_error", str(exc)
        except ArchiveObserverError as exc:
            reason, detail = "checkpoint_error", str(exc)
        except (ArchiveLimitError, OSError) as exc:
            reason, detail = (
                "disk_limit" if isinstance(exc, ArchiveLimitError) else "disk_error"
            ), str(exc)
        try:
            if reason not in {"disk_limit", "disk_error", "checkpoint_error"}:
                write(Gap(received_at=ended_at, reason=reason))
                archive.flush()
        except ArchiveLimitError as exc:
            reason, detail = "disk_limit", str(exc)
        except ArchiveObserverError as exc:
            reason, detail = "checkpoint_error", str(exc)
        except (BookError, OSError) as exc:
            reason, detail = "market_error" if isinstance(exc, BookError) else "disk_error", str(
                exc
            )

        report = CaptureReport(
            started_at.isoformat(),
            ended_at.isoformat(),
            round(loop.time() - initial_elapsed, 3),
            reason,
            detail,
            archive.committed_ordinal - initial_ordinal,
            archive.bytes_written - initial_bytes,
            dict(counts),
            tuple(sorted(snapshots)),
            round(delay_total / delay_count, 3) if delay_count else None,
            round(delay_max, 3) if delay_count else None,
        )
        atomic_bytes(archive.directory / "capture-status.json", json.dumps(asdict(report)).encode())
    return report


async def _capture_from_bybit(
    directory: Path, symbols: tuple[str, ...], seconds: float | None, max_bytes: int
) -> CaptureReport:
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "capture.lock"), timeout=0):
        archive = EventArchive(directory, max_bytes=max_bytes)
        return await capture_bybit(archive, symbols, seconds=seconds)


async def capture_bybit(
    archive: EventArchive,
    symbols: tuple[str, ...],
    *,
    seconds: float | None = None,
    flush_interval: float | None = None,
) -> CaptureReport:
    async with httpx.AsyncClient(base_url=REST_URL, timeout=12) as client:
        api = BybitREST(client, seen_announcements=archive.announcement_versions())
        return await capture(
            archive,
            api,
            BybitPublicStream(),
            symbols,
            seconds=seconds,
            flush_interval=flush_interval,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--seconds", type=float, help="Stop after this many seconds of streaming.")
    parser.add_argument(
        "--max-mib", type=int, default=1024, help="Total Parquet storage budget in MiB."
    )
    args = parser.parse_args()
    try:
        report = asyncio.run(
            _capture_from_bybit(
                args.directory, tuple(args.symbols), args.seconds, args.max_mib * 2**20
            )
        )
    except LockTimeout:
        parser.exit(2, "Another capture owns this directory.\n")
    except KeyboardInterrupt:
        return 130
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.reason == "duration_limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
