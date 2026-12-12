"""Run a virtual portfolio alongside public Bybit capture."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock
from filelock import Timeout as LockTimeout

from exec_backtest.bybit import DEFAULT_SYMBOLS
from exec_backtest.market_archive import (
    ArchiveObserverError,
    EventArchive,
    RecordedEvent,
    atomic_bytes,
)
from exec_backtest.market_capture import CaptureReport, capture_bybit
from exec_backtest.paper_journal import JournalConflictError, PaperJournal, export_excel
from exec_backtest.paper_replay import MARKET_STRATEGIES, PaperReplay, PaperResult, PaperSettings


class PilotCheckpointError(ArchiveObserverError):
    """The pilot must be restarted from its durable archive."""


class PaperPilot:
    def __init__(
        self, archive: EventArchive, journal: PaperJournal, settings: PaperSettings
    ) -> None:
        if settings.strategy == "scripted":
            raise ValueError("The live pilot requires a market strategy")
        self.journal = journal
        self.replay = PaperReplay(settings)
        self.digest = hashlib.sha256()
        self.failed = False
        saved = journal.live_state(settings.run_id)
        if saved is None:
            if archive.committed_ordinal:
                raise JournalConflictError("Use a fresh directory for a new pilot run")
            saved = self._result()
            journal.checkpoint(saved, None)
            self.previous = saved
            return

        if saved.settings != settings or saved.last_ordinal > archive.committed_ordinal:
            raise JournalConflictError(
                "Pilot settings or committed archive do not match the journal"
            )
        self.previous = saved
        if saved.last_ordinal == 0 and self._result() != saved:
            raise JournalConflictError("The initial checkpoint does not match the pilot")
        for record in archive.records():
            self._apply(record)
            if record.ordinal <= saved.last_ordinal:
                self.replay.events.clear()
            if self.replay.ordinal == saved.last_ordinal and self._result() != saved:
                raise JournalConflictError(
                    "The archive prefix does not reproduce the saved checkpoint"
                )
        if self.replay.ordinal > saved.last_ordinal:
            self._checkpoint()

    def _apply(self, record: RecordedEvent) -> None:
        self.replay.process(record)
        self.replay.decide(record)
        self.digest.update(record.digest_bytes())

    def _result(self) -> PaperResult:
        return self.replay.result().model_copy(
            update={
                "archive_sha256": self.digest.hexdigest(),
                "orders_sha256": hashlib.sha256().hexdigest(),
            }
        )

    def _checkpoint(self) -> None:
        result = self._result()
        self.journal.checkpoint(result, self.previous)
        self.previous = result.model_copy(update={"events": []})
        self.replay.events.clear()

    def commit(self, records: Sequence[RecordedEvent]) -> None:
        if self.failed:
            raise PilotCheckpointError("Restart the pilot to recover the unprocessed archive")
        try:
            for record in records:
                self._apply(record)
            self._checkpoint()
        except Exception as exc:
            self.failed = True
            raise PilotCheckpointError(f"Paper checkpoint failed: {exc}") from exc


async def run(
    directory: Path,
    settings: PaperSettings,
    symbols: tuple[str, ...],
    *,
    seconds: float | None,
    max_bytes: int,
    excel: bool = False,
) -> CaptureReport:
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / "capture.lock"), timeout=0):
        manifest = directory / "pilot-config.json"
        identity = {"run_id": settings.run_id, "symbols": list(dict.fromkeys(symbols))}
        if manifest.exists():
            if json.loads(manifest.read_bytes()) != identity:
                raise JournalConflictError("Pilot directory belongs to another run or symbol list")
        else:
            atomic_bytes(manifest, json.dumps(identity).encode())
        archive = EventArchive(directory, max_bytes=max_bytes)
        journal = PaperJournal(directory / "paper.sqlite")
        pilot = PaperPilot(archive, journal, settings)
        archive.on_commit = pilot.commit
        try:
            return await capture_bybit(archive, symbols, seconds=seconds, flush_interval=1)
        finally:
            if excel:
                try:
                    export_excel(journal.load(settings.run_id), directory / "paper.xlsx")
                except OSError as exc:
                    print(
                        f"Excel export failed. The SQLite journal is intact: {exc}", file=sys.stderr
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--strategy", choices=MARKET_STRATEGIES, default="price_flow")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--max-mib", type=int, default=1024)
    parser.add_argument("--excel", action="store_true", help="Export the saved journal on exit.")
    args = parser.parse_args()
    try:
        report = asyncio.run(
            run(
                args.directory,
                PaperSettings(run_id=args.run_id, strategy=args.strategy),
                tuple(args.symbols),
                seconds=args.seconds,
                max_bytes=args.max_mib * 2**20,
                excel=args.excel,
            )
        )
    except KeyboardInterrupt:
        return 130
    except (LockTimeout, ValueError, PilotCheckpointError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Pilot stopped: {exc}\n")
    print(json.dumps(asdict(report), indent=2))
    return 0 if report.reason == "duration_limit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
