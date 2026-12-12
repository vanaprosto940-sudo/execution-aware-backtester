"""Offline, single-pass strategy comparison on a completed public market archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from exec_backtest.market_archive import EventArchive, RecordedEvent, atomic_bytes
from exec_backtest.paper_execution import ZERO
from exec_backtest.paper_replay import (
    REENTRY_PAUSE,
    BusinessEvent,
    PaperResult,
    PaperSettings,
    ReplayGroup,
)

D = Decimal


def scenarios() -> list[PaperSettings]:
    """Fixed in advance. Each portfolio gets independent cash, margin and orders."""
    return [
        PaperSettings(run_id="baseline", strategy="price_flow"),
        PaperSettings(run_id="volume", strategy="price_volume"),
        PaperSettings(run_id="pause", strategy="flow_pause"),
        PaperSettings(run_id="cost", strategy="flow_cost"),
        PaperSettings(run_id="selective", strategy="flow_selective"),
        PaperSettings(run_id="leverage_only", strategy="price_flow", leverage=D(10)),
        PaperSettings(
            run_id="larger_size", strategy="price_flow", leverage=D(10), risk_fraction=D("0.03")
        ),
        PaperSettings(
            run_id="selective_larger",
            strategy="flow_selective",
            leverage=D(10),
            risk_fraction=D("0.03"),
        ),
    ]


def compare(records: Iterable[RecordedEvent]) -> list[PaperResult]:
    group = ReplayGroup(scenarios())
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.digest_bytes())
        group.step(record)
        if record.ordinal % 100_000 == 0:
            print(f"Processed {record.ordinal:,} events", file=sys.stderr, flush=True)
    if not group.runs[0].ordinal:
        raise ValueError("Empty event archive")
    hashes = {"archive_sha256": digest.hexdigest(), "orders_sha256": hashlib.sha256().hexdigest()}
    return [run.result().model_copy(update=hashes) for run in group.runs]


def summarize(result: PaperResult) -> dict[str, Any]:
    """Group fills through flat, including multi-level entries and partial exits."""
    closed = winners = gross_winners = liquidations = 0
    gross = fees = all_fees = funding = max_dd = ZERO
    qty = trade_gross = trade_fees = open_value = ZERO
    entries: set[str] = set()
    for event in result.events:
        info = event.details
        if event.kind == "equity":
            max_dd = max(max_dd, 1 - D(info["equity"]) / D(info["peak"]))
        elif event.kind == "funding":
            funding += D(info["cash_change"])
        elif event.kind == "liquidated":
            liquidations += 1
            qty = trade_gross = trade_fees = ZERO
        elif event.kind == "fill":
            size = D(info["quantity"])
            value = size * D(info["price"])
            all_fees += D(info["fee"])
            trade_fees += D(info["fee"])
            trade_gross += value if info["side"] == "Sell" else -value
            if info["action"] == "open":
                entries.add(info["order_id"])
                open_value += value
                qty += size
            else:
                qty -= size
                if qty == 0:
                    closed += 1
                    gross += trade_gross
                    fees += trade_fees
                    gross_winners += int(trade_gross > 0)
                    winners += int(trade_gross > trade_fees)
                    trade_gross = trade_fees = ZERO
    if qty != result.open_quantity:
        raise ValueError("Fill quantities do not reconcile with final position")
    start = result.settings.initial_cash
    return {
        "settings": result.settings.model_dump(mode="json"),
        "entries": len(entries),
        "mean_entry_usdt": open_value / len(entries) if entries else None,
        "closed": closed,
        "gross_winners": gross_winners,
        "winners_after_fees": winners,
        "closed_gross": gross,
        "closed_fees": fees,
        "closed_after_fees": gross - fees,
        "all_fill_fees": all_fees,
        "recorded_funding": funding,
        "liquidations": liquidations,
        "drawdown_stop": result.stopped,
        "max_drawdown_pct": max_dd * 100,
        "open_quantity": qty,
        "cash_change": result.cash - start,
        "last_equity": result.equity,
        "equity_observed": result.equity_observed,
        "end_return_pct": 100 * (result.equity / start - 1) if result.equity_observed else None,
    }


def check_pilot(path: Path, baseline: PaperResult) -> str:
    """Compare the default flow control to the pilot without editing its database."""
    if not path.is_file():
        return "no_journal"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT state FROM runs").fetchall()
        if len(rows) != 1:
            return "multiple_or_missing_runs"
        saved = PaperResult.model_validate({**json.loads(rows[0][0]), "events": []})
        run_id = saved.settings.run_id
        control = baseline.settings.model_copy(update={"run_id": run_id})
        if saved.settings != control:
            return "different_settings"
        state = baseline.model_copy(update={"settings": control, "events": []})
        if saved != state:
            return "state_or_archive_mismatch"
        old = [
            BusinessEvent.model_validate_json(payload)
            for (payload,) in db.execute(
                "SELECT payload FROM business_events WHERE run_id=? AND kind='fill' "
                "ORDER BY event_index",
                (run_id,),
            )
        ]
        new = [
            event.model_copy(update={"run_id": run_id})
            for event in baseline.events
            if event.kind == "fill"
        ]
        return "matched" if old == new else "fill_mismatch"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if not directory.is_dir():
        parser.error(f"Missing capture directory: {directory}")
    archive = EventArchive(directory, max_bytes=1)
    print(f"Reading {archive.committed_ordinal:,} events", file=sys.stderr, flush=True)
    results = compare(archive.records())
    baseline = results[0]
    if baseline.last_ordinal != archive.committed_ordinal:
        raise ValueError("Archive changed during replay. Stop capture and retry.")
    check = check_pilot(directory / "paper.sqlite", baseline)
    summaries = {run.settings.run_id: summarize(run) for run in results}
    report = {
        "pilot_check": check,
        "archive_sha256": baseline.archive_sha256,
        "events": baseline.last_ordinal,
        "pause_seconds": int(REENTRY_PAUSE.total_seconds()),
        "runs": summaries,
    }
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    output = directory.parent / f"comparison-{stamp}.json"
    atomic_bytes(output, json.dumps(report, indent=2, default=str).encode())
    print(f"Pilot check: {check}")
    print("Scenario             Closed   After fees    Max DD   Liquidations   Open qty")
    for name, row in summaries.items():
        print(
            f"{name:20} {row['closed']:6} {row['closed_after_fees']:12.5f} "
            f"{row['max_drawdown_pct']:8.2f}% {row['liquidations']:14} {row['open_quantity']:10}"
        )
    print("After fees covers completed trades only. Check funding, open risk and liquidations.")
    print(f"Saved {output}")
    if check.endswith("mismatch"):
        print("Baseline mismatch. Investigate before interpreting results.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
