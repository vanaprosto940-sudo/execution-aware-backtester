"""Reconstruction, archive integrity and capture interruption fixtures."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import httpx
import polars as pl
import pytest
from test_bybit import NOW, FakeSocket, instrument, trade_frame

from exec_backtest.bybit import REST_URL, BybitPublicStream, BybitREST, Disconnect, MarketUpdate
from exec_backtest.market_archive import ArchiveLimitError, EventArchive, Gap, RecordedEvent
from exec_backtest.market_book import BookError, OrderBooks
from exec_backtest.market_capture import capture


def update(
    kind: str,
    update_id: int,
    sequence: int,
    bids: list[list[str]] | None = None,
    asks: list[list[str]] | None = None,
    symbol: str = "BTCUSDT",
) -> MarketUpdate:
    return MarketUpdate.model_validate(
        {
            "kind": "orderbook",
            "symbol": symbol,
            "topic": f"orderbook.50.{symbol}",
            "update_type": kind,
            "exchange_at": NOW,
            "matching_at": NOW,
            "sequence": sequence,
            "received_at": NOW,
            "data": {"s": symbol, "u": update_id, "b": bids or [], "a": asks or []},
        }
    )


def test_books_replace_snapshots_and_apply_sparse_deltas() -> None:
    state = OrderBooks()
    snapshot = update("snapshot", 12, 100, [["9", "4"], ["10", "2"]], [["12", "3"], ["11", "2"]])
    first = state.update(snapshot)
    assert first is not None and first.bids[0] == (Decimal(10), Decimal(2))
    assert first.fresh(NOW, timedelta(seconds=1))
    assert not first.fresh(NOW + timedelta(seconds=2), timedelta(seconds=1))

    delta = update("delta", 18, 500, [["9", "0"], ["10", "7"]], [["11", "0"], ["13", "6"]])
    book = state.update(delta)
    assert book is not None and book.bids == ((Decimal(10), Decimal(7)),)
    assert [price for price, _ in book.asks] == [Decimal(12), Decimal(13)]
    assert state.update(delta) is None
    restarted = state.update(update("snapshot", 1, 4, [["8", "1"]], [["9", "5"]]))
    assert restarted is not None and restarted.bids == ((Decimal(8), Decimal(1)),)
    assert restarted.asks == ((Decimal(9), Decimal(5)),)


def test_book_waits_for_snapshot_on_loss_corruption_and_reverse_sequence() -> None:
    state = OrderBooks()
    snapshot = update("snapshot", 12, 100, [["9", "4"]], [["11", "2"]])
    other = update("snapshot", 13, 102, [["19", "4"]], [["21", "2"]], symbol="ETHUSDT")
    state.update(snapshot)
    state.update(other)
    state.disconnect(
        Disconnect(topics=("publicTrade.BTCUSDT",), reason="ping timeout", received_at=NOW)
    )
    assert list(state.books) == ["ETHUSDT"]
    assert state.update(update("delta", 13, 105, [["10", "1"]])) is None
    state.update(snapshot)
    with pytest.raises(BookError, match="moved backwards"):
        state.update(update("delta", 11, 104, [["10", "1"]]))
    assert "BTCUSDT" not in state.books
    state.update(snapshot)
    with pytest.raises(BookError, match="crossed"):
        state.update(update("delta", 13, 104, [["11", "1"]]))
    assert "BTCUSDT" not in state.books
    with pytest.raises(BookError, match="reset requires"):
        state.update(update("delta", 1, 4))
    state.invalidate()
    assert not state.books


def test_parquet_reopens_in_arrival_order_and_resumes(tmp_path: Path) -> None:
    archive = EventArchive(tmp_path, max_bytes=2**20, batch_size=2)
    archive.append(Gap(reason="capture_started", received_at=NOW))
    archive.append(update("snapshot", 1, 102, [["9", "4"]], [["11", "2"]]))
    archive.append(update("delta", 2, 109, [["9", "0"]]))
    archive.flush()

    resumed = EventArchive(tmp_path, max_bytes=2**20, batch_size=2)
    assert resumed.committed_ordinal == 3
    resumed.append(Gap(reason="duration_limit", received_at=NOW + timedelta(seconds=1)))
    resumed.flush()
    assert [r.ordinal for r in resumed.records()] == [1, 2, 3, 4]
    assert [(r.ordinal, r.event.kind) for r in resumed.records(after=2)] == [
        (3, "orderbook"),
        (4, "gap"),
    ]
    first_file = sorted(tmp_path.glob("events-*.parquet"))[0]
    frame = pl.read_parquet(first_file)
    assert frame["source"].to_list() == ["capture", "bybit"]
    assert frame["sequence"].to_list() == [None, 102]
    assert frame.schema["received_at"] == pl.Datetime("us", "UTC")


def test_quota_keeps_previously_committed_batches(tmp_path: Path) -> None:
    gap = Gap(reason="capture_started", received_at=NOW)
    archive = EventArchive(tmp_path, max_bytes=2**20, batch_size=1)
    archive.append(gap)
    committed = archive.bytes_written
    limited = EventArchive(tmp_path, max_bytes=committed, batch_size=1)
    with pytest.raises(ArchiveLimitError, match="disk limit"):
        limited.append(gap)
    assert limited.bytes_written == committed and limited.committed_ordinal == 1
    assert [r.event for r in limited.records()] == [gap]
    assert len(list(tmp_path.iterdir())) == 1


def book_frame(frame_type: str, update_id: int) -> str:
    return json.dumps(
        {
            "topic": "orderbook.50.BTCUSDT",
            "type": frame_type,
            "ts": 1_790_000_000_000,
            "data": {
                "s": "BTCUSDT",
                "b": [["99.50", "2"]],
                "a": [["100.50", "4"]],
                "u": update_id,
                "seq": update_id + 14,
            },
        }
    )


def captured_fixture(
    directory: Path,
    frames: list[str | Exception],
    *,
    budget: int,
    queue_size: int,
    flush_interval: float | None = None,
    on_commit: Callable[[Sequence[RecordedEvent]], None] | None = None,
):
    socket = FakeSocket(frames)
    seen = {
        "url": "https://announcements.bybit.com/example",
        "type": {"key": "new_crypto"},
        "title": "ABCUSDT Listing",
        "description": "Trading starts 2026-12-01 15:00 UTC.",
    }

    @asynccontextmanager
    async def open_socket() -> AsyncIterator[FakeSocket]:
        yield socket

    def respond(request: httpx.Request) -> httpx.Response:
        rows: list[dict] = []
        if request.url.path.startswith("/v5/market/"):
            rows = [instrument("BTCUSDT")]
        elif request.url.params["type"] == "new_crypto":
            rows = [seen]
        return httpx.Response(200, json={"retCode": 0, "result": {"list": rows}})

    archive = EventArchive(directory, max_bytes=budget, on_commit=on_commit)

    async def run():
        async with httpx.AsyncClient(
            base_url=REST_URL, transport=httpx.MockTransport(respond)
        ) as client:
            return await capture(
                archive,
                BybitREST(
                    client, clock=lambda: NOW, seen_announcements=archive.announcement_versions()
                ),
                BybitPublicStream(connect_socket=open_socket, clock=lambda: NOW),
                ["BTCUSDT"],
                seconds=0.025,
                queue_size=queue_size,
                flush_interval=flush_interval,
            )

    return asyncio.run(run()), archive


def test_capture_flushes_quiet_stream_before_session_end(tmp_path: Path) -> None:
    batches: list[Sequence[RecordedEvent]] = []
    report, archive = captured_fixture(
        tmp_path,
        [book_frame("snapshot", 9)],
        budget=2**20,
        queue_size=16,
        flush_interval=0.005,
        on_commit=batches.append,
    )
    assert report.reason == "duration_limit"
    assert batches[0][-1].event.kind != "gap"
    assert batches[-1][-1].event.kind == "gap"
    assert [record for batch in batches for record in batch] == list(archive.records())


def test_capture_writes_quality_counts_and_deduplicates_news_after_restart(tmp_path: Path) -> None:
    result, archive = captured_fixture(
        tmp_path, [book_frame("snapshot", 9), trade_frame("BTCUSDT")], budget=2**20, queue_size=16
    )
    assert result.reason == "duration_limit" and result.symbols_with_snapshots == ("BTCUSDT",)
    assert result.received_counts["BTCUSDT.trade"] == result.received_counts["announcement"] == 1
    assert result.recorded_events == 6 and len(list(archive.announcement_versions())) == 1
    assert json.loads((tmp_path / "capture-status.json").read_text())["recorded_events"] == 6

    resumed, archive = captured_fixture(
        tmp_path, [book_frame("delta", 10), book_frame("snapshot", 11)], budget=2**20, queue_size=16
    )
    assert resumed.symbols_with_snapshots == ("BTCUSDT",)
    assert "announcement" not in resumed.received_counts
    assert len(list(archive.announcement_versions())) == 1


def test_capture_marks_queue_loss_and_disk_limit(tmp_path: Path) -> None:
    overflow, archive = captured_fixture(
        tmp_path / "overflow",
        [trade_frame("BTCUSDT", str(i)) for i in range(5)],
        budget=2**20,
        queue_size=1,
    )
    assert overflow.reason == "queue_overflow"
    last = list(archive.records())[-1].event
    assert isinstance(last, Gap) and last.reason == "queue_overflow"

    limit, archive = captured_fixture(
        tmp_path / "limited", [book_frame("snapshot", 9)], budget=100, queue_size=8
    )
    assert limit.reason == "disk_limit" and limit.recorded_events == 0
    assert list(archive.records()) == []
    assert (
        json.loads((archive.directory / "capture-status.json").read_text())["reason"]
        == "disk_limit"
    )
