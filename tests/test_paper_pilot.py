import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest
from test_paper_replay import at, book, inputs, instrument, mark, trade

from exec_backtest.market_archive import EventArchive, Gap
from exec_backtest.paper_journal import JournalConflictError, PaperJournal
from exec_backtest.paper_pilot import PaperPilot, PilotCheckpointError
from exec_backtest.paper_replay import PaperSettings, replay


def test_restart_recovers_execution_after_archive_commit(tmp_path: Path) -> None:
    directory = tmp_path / "market"
    archive = EventArchive(directory, max_bytes=2**20)
    journal = PaperJournal(tmp_path / "paper.sqlite")
    settings = PaperSettings(
        run_id="pilot",
        strategy="price_volume",
        signal_window_ms=500,
        min_trade_notional=Decimal(10),
    )
    tape = inputs(
        instrument("0.1"),
        mark(0, "100"),
        book(0, 10, "100", "100.001"),
        trade(200, "Sell"),
        mark(490, "101"),
        book(510, 11, "101", "101.001"),
        book(640, 12, "101", "101.001"),
    )
    archive.on_commit = PaperPilot(archive, journal, settings).commit
    for record in tape[:-1]:
        archive.append(record.event)
    archive.flush()

    with closing(sqlite3.connect(journal.path)) as connection, connection:
        connection.execute(
            """CREATE TRIGGER reject_fill BEFORE INSERT ON business_events WHEN NEW.kind = 'fill'
            BEGIN SELECT RAISE(ABORT, 'fixture interruption'); END"""
        )
    archive.append(tape[-1].event)
    with pytest.raises(PilotCheckpointError, match="fixture interruption"):
        archive.flush()
    assert archive.committed_ordinal == 7
    assert journal.load("pilot").last_ordinal == 6
    assert journal.load("pilot").open_quantity == 0
    with closing(sqlite3.connect(journal.path)) as connection, connection:
        connection.execute("DROP TRIGGER reject_fill")

    resumed = EventArchive(directory, max_bytes=2**20)
    resumed.on_commit = PaperPilot(resumed, journal, settings).commit
    assert journal.load("pilot").open_quantity > 0
    resumed.append(Gap(reason="capture_started", received_at=at(700)))
    resumed.flush()
    PaperPilot(resumed, journal, settings)
    result = journal.load("pilot")
    assert result == replay(resumed.records(), (), settings)
    assert len([event for event in result.events if event.kind == "fill"]) == 1
    assert not result.equity_observed


def test_resume_rejects_a_changed_archive_prefix(tmp_path: Path) -> None:
    archive = EventArchive(tmp_path / "original", max_bytes=2**20)
    journal = PaperJournal(tmp_path / "paper.sqlite")
    settings = PaperSettings(run_id="pilot", strategy="price_flow")
    archive.on_commit = PaperPilot(archive, journal, settings).commit
    archive.append(Gap(reason="first", received_at=at(0)))
    archive.flush()

    changed = EventArchive(tmp_path / "changed", max_bytes=2**20)
    changed.append(Gap(reason="replacement", received_at=at(0)))
    changed.flush()
    with pytest.raises(JournalConflictError, match="archive prefix"):
        PaperPilot(changed, journal, settings)
    assert journal.load("pilot").events[0].details["reason"] == "first"
