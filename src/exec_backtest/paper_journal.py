"""Persist completed paper replays in SQLite and export them atomically."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path

import xlsxwriter

from exec_backtest.market_archive import atomic_bytes
from exec_backtest.paper_replay import PaperResult


class JournalConflictError(ValueError):
    """A run ID already denotes a different replay."""


class PaperJournal:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(sqlite3.connect(path)) as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS runs(
                    run_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS business_events(
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    event_index INTEGER NOT NULL,
                    ordinal INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY(run_id, event_index)
                );
                CREATE TABLE IF NOT EXISTS live_runs(
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id)
                );
                """)

    def save(self, result: PaperResult) -> None:
        """Commit complete results once so a repeat can recover a failed export."""
        run_id = result.settings.run_id
        state = result.model_dump_json(exclude={"events"})
        payloads = [event.model_dump_json() for event in result.events]
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT state FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if existing is not None:
                rows = connection.execute(
                    "SELECT payload FROM business_events WHERE run_id = ? ORDER BY event_index",
                    (run_id,),
                )
                if existing[0] != state or [row[0] for row in rows] != payloads:
                    raise JournalConflictError(
                        f"Run {run_id!r} already has different input or results"
                    )
                return
            connection.execute("INSERT INTO runs VALUES (?, ?)", (run_id, state))
            self._append(connection, result, 0)

    @staticmethod
    def _append(connection: sqlite3.Connection, result: PaperResult, offset: int) -> None:
        connection.executemany(
            "INSERT INTO business_events VALUES (?, ?, ?, ?, ?)",
            (
                (result.settings.run_id, index, event.ordinal, event.kind, event.model_dump_json())
                for index, event in enumerate(result.events, offset)
            ),
        )

    def live_state(self, run_id: str) -> PaperResult | None:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                "SELECT state FROM runs JOIN live_runs USING(run_id) WHERE run_id = ?", (run_id,)
            ).fetchone()
        return PaperResult.model_validate({**json.loads(row[0]), "events": []}) if row else None

    def checkpoint(self, result: PaperResult, previous: PaperResult | None) -> None:
        """Append a committed batch to a live run with an optimistic cursor check."""
        run_id = result.settings.run_id
        state = result.model_dump_json(exclude={"events"})
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if previous is None:
                exists = connection.execute(
                    "SELECT 1 FROM runs WHERE run_id = ?", (run_id,)
                ).fetchone()
                if exists:
                    raise JournalConflictError(f"Run {run_id!r} already exists")
                connection.execute("INSERT INTO runs VALUES (?, ?)", (run_id, state))
                connection.execute("INSERT INTO live_runs VALUES (?)", (run_id,))
                offset = 0
            else:
                if (
                    result.settings != previous.settings
                    or result.last_ordinal <= previous.last_ordinal
                ):
                    raise JournalConflictError(f"Invalid checkpoint for run {run_id!r}")
                updated = connection.execute(
                    "UPDATE runs SET state = ? WHERE run_id = ? AND state = ? "
                    "AND run_id IN (SELECT run_id FROM live_runs)",
                    (state, run_id, previous.model_dump_json(exclude={"events"})),
                )
                if updated.rowcount != 1:
                    raise JournalConflictError(f"Checkpoint changed for run {run_id!r}")
                (offset,) = connection.execute(
                    "SELECT COALESCE(MAX(event_index) + 1, 0) FROM business_events WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
            self._append(connection, result, offset)

    def load(self, run_id: str) -> PaperResult:
        with closing(sqlite3.connect(self.path)) as connection:
            connection.execute("BEGIN")
            row = connection.execute(
                "SELECT state FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if row is None:
                raise KeyError(run_id)
            result = json.loads(row[0])
            rows = connection.execute(
                "SELECT payload FROM business_events WHERE run_id = ? ORDER BY event_index",
                (run_id,),
            )
            result["events"] = [json.loads(event[0]) for event in rows]
        return PaperResult.model_validate(result)


def export_excel(result: PaperResult, target: Path) -> None:
    """Replace the workbook only once a complete Excel file has been generated."""
    content = BytesIO()
    with xlsxwriter.Workbook(
        content, {"strings_to_formulas": False, "strings_to_urls": False}
    ) as book:
        header = book.add_format({"bold": True, "bg_color": "#E4ECF4"})
        summary = book.add_worksheet("Эксперименты")
        summary.set_column("A:A", 28)
        summary.set_column("B:B", 72)
        summary.write_row(0, 0, ["Параметр", "Значение"], header)
        for row, values in enumerate(
            [
                ("Прогон", result.settings.run_id),
                ("Начальный баланс, USDT", float(result.settings.initial_cash)),
                ("Баланс, USDT", float(result.cash)),
                ("Equity, USDT", float(result.equity)),
                ("Пик equity, USDT", float(result.peak_equity)),
                ("Открытый объём", float(result.open_quantity)),
                ("Актуальная оценка equity", result.equity_observed),
                ("Остановка по просадке", result.stopped),
                ("Первое достижение цели", str(result.first_target_at or "")),
                ("SHA-256 событий", result.archive_sha256),
                ("SHA-256 заявок", result.orders_sha256),
                ("Конфигурация", result.settings.model_dump_json()),
            ],
            1,
        ):
            summary.write_row(row, 0, values)

        groups = {
            "Сделки": {"fill", "funding", "liquidated"},
            "Решения": {"candidate", "approved", "order", "rejected", "cancelled", "drawdown_stop"},
            "Equity": {"equity", "target_reached"},
            "События рынка": {"announcement", "delisted"},
            "Качество данных": {"data_gap", "news_gap", "book_ready"},
        }
        for name, kinds in groups.items():
            sheet = book.add_worksheet(name)
            sheet.freeze_panes(1, 0)
            sheet.set_column("A:A", 11)
            sheet.set_column("B:D", 24)
            sheet.set_column("E:E", 88)
            sheet.write_row(0, 0, ["Событие", "Доступно UTC", "Тип", "Символ", "Данные"], header)
            events = (event for event in result.events if event.kind in kinds)
            for row, event in enumerate(events, 1):
                sheet.write_row(
                    row,
                    0,
                    [
                        event.ordinal,
                        event.at.isoformat(),
                        event.kind,
                        event.symbol or "",
                        json.dumps(event.details, ensure_ascii=False),
                    ],
                )
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(target, content.getvalue())
