from decimal import Decimal
from pathlib import Path

import pytest
from test_paper_replay import SYMBOL, at, book, delisting, inputs, instrument, mark

from exec_backtest.announcement_study import StudyReport, main, study
from exec_backtest.bybit import Disconnect
from exec_backtest.market_archive import EventArchive, Gap


def test_listing_observations_on_both_clocks_with_delayed_activation() -> None:
    news = delisting(f"New {SYMBOL} Perpetual Contract.", 1000).model_copy(
        update={"category": "new_crypto", "scheduled_at": at(62_000), "published_at": at(0)}
    )
    records = inputs(
        news,
        book(61_000, 1, "1.01", "1.03"),  # Metadata has not arrived.
        instrument().model_copy(update={"received_at": at(61_500)}),
        book(61_600, 2, "1.01", "1.03"),  # News horizon, before the schedule.
        book(62_000, 3, "1.02", "1.04", size="0.5"),  # Too little depth.
        book(62_100, 4, "1.02", "1.04"),
        book(120_000, 5, "1.04", "1.06"),  # Earlier than the first executable horizon.
        book(122_100, 6, "1.05", "1.07"),
        book(301_000, 7, "1.12", "1.14"),
        book(362_100, 8, "1.20", "1.22"),
        book(601_000, 9, "1.18", "1.20"),
        book(662_100, 10, "1.10", "1.12"),
    )
    report = study(records)
    assert report == study(records)
    result = report.reactions[0]
    assert result.received_at == at(1000)
    assert result.published_at == at(0)
    assert result.instrument_confirmed_at == at(61_500)
    receipt = result.from_receipt
    assert receipt is not None and receipt.baseline is not None
    assert receipt.baseline.missing == "no_quote_in_window"
    point = receipt.horizons_minutes[1]
    assert point.quote is not None and point.quote.ordinal == 4
    assert point.mid_return_bps is None
    executable = result.from_executable_book
    assert executable is not None and executable.baseline is not None
    assert executable.anchor_at == at(62_100)
    assert executable.baseline.quote is not None
    assert executable.baseline.quote.bid_notional == Decimal(102)
    assert [executable.horizons_minutes[m].mid_return_bps for m in (1, 5, 10)] == [
        (mid / Decimal("1.03") - 1) * 10_000 for mid in map(Decimal, ("1.06", "1.21", "1.11"))
    ]


def test_title_matching_duplicates_revisions_and_market_gaps() -> None:
    first = delisting(f"{SYMBOL} perpetual", 20).model_copy(
        update={"category": "new_crypto", "scheduled_at": at(100)}
    )
    revision = first.model_copy(
        update={"first_received_at": at(40), "version": "revised", "scheduled_at": at(200)}
    )
    report = study(
        inputs(
            instrument(),
            book(10, 1, "1", "1.02"),
            first,
            first,
            revision,
            Gap(scope="announcements", received_at=at(50), reason="poll failed"),
            book(100, 2, "1", "1.02"),
            book(200, 3, "1", "1.02"),
            Disconnect(topics=(f"orderbook.50.{SYMBOL}",), received_at=at(300), reason="closed"),
            book(60_040, 4, "1.5", "1.6"),
            delisting(f"Spot delisting {SYMBOL}", 61_000, ["Derivatives"]),
            delisting("Derivative change", 61_100, ["Derivatives"]),
            delisting("X-DEMOUSDT2 perpetual", 61_200),
            delisting("UNSEENUSDT perpetual", 61_300),
        )
    )
    assert report.announcement_gaps == 1
    original, changed, spot, unnamed, partial, unknown = report.reactions
    assert original.from_executable_book is not None
    assert original.from_executable_book.missing == "superseded"
    assert changed.from_executable_book is not None
    assert changed.from_executable_book.anchor_at == at(200)
    assert changed.from_executable_book.horizons_minutes[1].missing == "market_gap"
    assert changed.from_receipt is not None and changed.from_receipt.baseline is not None
    assert changed.from_receipt.baseline.quote is not None
    assert changed.from_receipt.baseline.quote.ordinal == 7
    assert spot.skipped == "derivative_scope_unconfirmed"
    assert unnamed.skipped == partial.skipped == "no_exact_symbol"
    assert unknown.from_receipt is not None
    assert unknown.from_receipt.missing == "instrument_unconfirmed"


def test_delisting_stop_and_archived_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    archive = EventArchive(tmp_path, max_bytes=2**20, batch_size=3)
    for record in inputs(
        instrument(),
        delisting(f"Delisting {SYMBOL}", 50, ["Derivatives"]).model_copy(
            update={"scheduled_at": at(70_000)}
        ),
        book(100, 1, "1", "1.02"),
        book(60_050, 2, "1.03", "1.05"),
        book(70_000, 3, "1.1", "1.12"),
        book(300_050, 4, "1.2", "1.22"),
    ):
        archive.append(record.event)
    archive.flush()
    monkeypatch.setattr("sys.argv", ["announcement_study", "--directory", str(tmp_path)])
    assert main() == 0
    report = StudyReport.model_validate_json(capsys.readouterr().out)
    assert report == study(archive.records())
    assert len(report.archive_sha256) == 64
    row = report.reactions[0]
    assert row.from_receipt is not None
    assert (
        row.from_receipt.horizons_minutes[1].mid_return_bps
        == (Decimal("1.04") / Decimal("1.01") - 1) * 10_000
    )
    assert row.from_receipt.horizons_minutes[5].missing == "trading_ended"
    assert row.from_executable_book is not None
    assert row.from_executable_book.horizons_minutes[1].missing == "no_quote_in_window"
    monkeypatch.setattr(
        "sys.argv", ["announcement_study", "--directory", str(tmp_path / "does_not_exist")]
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "No archived Parquet events" in capsys.readouterr().err


def test_gap_and_expired_windows_distinguish_missing_quotes_from_archive_end() -> None:
    news = delisting(f"{SYMBOL} perpetual", 100)
    invalid = book(61_000, 2, "2", "1")
    report = study(
        inputs(instrument(), news, book(101, 1, "1", "1.01"), invalid, mark(65_000, "1")),
        max_quote_delay_ms=200,
    )
    row = report.reactions[0]
    assert row.from_receipt is not None
    assert row.from_receipt.horizons_minutes[1].missing == "no_quote_in_window"
    assert row.from_receipt.horizons_minutes[5].missing == "market_gap"
    row = study(inputs(instrument(), news, mark(101, "1"))).reactions[0]
    assert row.from_receipt is not None and row.from_receipt.baseline is not None
    assert row.from_receipt.baseline.missing == "archive_ended"
    assert row.from_executable_book is not None
    assert row.from_executable_book.missing == "archive_ended"
    row = study(inputs(instrument(), news, mark(901_000, "1"))).reactions[0]
    assert row.from_executable_book is not None
    assert row.from_executable_book.missing == "no_executable_book_in_window"
    with pytest.raises(ValueError, match="positive"):
        study([], max_quote_delay_ms=0)
    with pytest.raises(ValueError, match="arrival sequence"):
        study(inputs(instrument(), news)[1:])
