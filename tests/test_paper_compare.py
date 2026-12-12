"""Offline strategy controls, position lifecycle and reconciliation."""

import json
import sqlite3
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from test_paper_replay import SYMBOL, at, book, inputs, instrument, mark, order, trade

from exec_backtest.market_archive import EventArchive, Gap, RecordedEvent
from exec_backtest.momentum import TradeWindow
from exec_backtest.paper_compare import check_pilot, compare, main, summarize
from exec_backtest.paper_journal import PaperJournal
from exec_backtest.paper_replay import PaperResult, PaperSettings, replay

D = Decimal


def tape(price: str = "100.12", side: str = "Buy") -> list[RecordedEvent]:
    ask = str(D(price) + D("0.001"))
    flow = trade(29_900, "Buy" if side == "Buy" else "Sell").model_copy(update={"quantity": D(600)})
    return inputs(
        instrument("0.001"),
        book(0, 8, "100", "100.001"),
        book(29_850, 9, "100", "100.001"),
        flow,
        mark(29_990, price),
        book(30_000, 11, price, ask),
        book(30_120, 12, price, ask),
        Gap(received_at=at(30_500), reason="end"),
    )


def test_expiration_includes_boundary_and_clears_signed_volume() -> None:
    window = TradeWindow()
    window.append(at(0), D(-10))
    window.append(at(1), D(5))
    window.expire(at(0))
    assert window.gross == 15 and window.signed == -5
    window.expire(at(1))
    assert window.gross == window.signed == 5
    window.expire(at(2))
    assert window.gross == window.signed == 0


@pytest.mark.parametrize(("price", "side"), [("100.12", "Buy"), ("99.88", "Sell")])
def test_filter_both_directions_and_isolate_leverage(price: str, side: str) -> None:
    records = tape(price, side)
    results = compare(iter(records))
    assert len({r.archive_sha256 for r in results}) == 1
    for result in results:
        assert result == replay(records, (), result.settings)
    base, volume, pause, cost, combined, leverage, larger, filtered_larger = results
    assert base.open_quantity == volume.open_quantity == pause.open_quantity > 0
    assert cost.open_quantity == combined.open_quantity == filtered_larger.open_quantity == 0
    assert base.open_quantity == leverage.open_quantity < larger.open_quantity
    assert summarize(base)["end_return_pct"] is None
    assert summarize(base)["closed_fees"] == 0 < summarize(base)["all_fill_fees"]
    assert summarize(cost)["mean_entry_usdt"] is None
    assert summarize(cost)["end_return_pct"] == 0


def test_fee_hurdle_depends_on_actual_settings_and_keeps_flow_confirmation() -> None:
    records = tape("100.20")
    settings = PaperSettings(run_id="filter", strategy="flow_cost")
    assert replay(records, (), settings).open_quantity > 0
    expensive = settings.model_copy(update={"taker_fee": D("0.001")})
    assert replay(records, (), expensive).open_quantity == 0
    assert replay(tape("100.20", "Sell"), (), settings).open_quantity == 0


def test_pause_after_complete_fill_across_symbols_then_resume_at_boundary() -> None:
    events = [r.event for r in tape("100.30")[:-1]]
    events.extend(
        [
            mark(31_150, "100.30"),
            book(31_150, 13, "100.30", "100.301"),
            book(31_280, 14, "100.30", "100.301", size="0.1"),
            book(32_200, 15, "100.30", "100.301"),
            book(32_330, 16, "100.30", "100.301"),
        ]
    )
    other = "OTHERUSDT"
    extra = [
        instrument("0.001"),
        book(32_400, 20, "100", "100.001"),
        book(62_330, 25, "100", "100.001"),
        book(91_900, 26, "100", "100.001"),
        trade(92_320, "Buy").model_copy(update={"quantity": D(600)}),
        mark(92_325, "101"),
        book(92_329, 27, "101", "101.001"),
        book(92_330, 28, "101", "101.001"),
        book(92_450, 29, "101", "101.001"),
    ]
    events.extend(e.model_copy(update={"symbol": other}) for e in extra)
    result = replay(
        inputs(*events),
        (),
        PaperSettings(run_id="pause", strategy="flow_selective", hold_seconds=1),
    )
    opens = [e for e in result.events if e.kind == "candidate" and e.details["action"] == "open"]
    assert [(e.symbol, e.at) for e in opens] == [(SYMBOL, at(30_000)), (other, at(92_330))]
    row = summarize(result)
    assert row["closed"] == 1 and row["entries"] == 2
    assert row["closed_gross"] < 0 and row["closed_after_fees"] < row["closed_gross"]
    assert row["closed_fees"] < row["all_fill_fees"]


def test_summary_aggregates_multiple_levels_and_short_pnl() -> None:
    entry = book(120, 11, "1", "1.001").model_copy(
        update={"data": {"u": 11, "b": [["1", "10"], ["0.999", "10"]], "a": [["1.001", "40"]]}}
    )
    result = replay(
        inputs(
            instrument(),
            mark(0, "1"),
            book(0, 10, "1", "1.001"),
            entry,
            book(250, 12, "0.989", "0.99"),
        ),
        [
            order("short", 3, "Sell", "0.999", "20", "1.007"),
            order("exit", 4, "Buy", "0.99", "20", None, closing=True),
        ],
        PaperSettings(run_id="multi"),
    )
    row = summarize(result)
    assert row["mean_entry_usdt"] == D("19.99")
    assert row["closed"] == row["entries"] == row["winners_after_fees"] == 1
    assert row["closed_gross"] == D("0.19")
    assert row["closed_after_fees"] == row["cash_change"] > 0


def test_liquidation_is_separate_from_completed_trades() -> None:
    result = replay(
        inputs(*[r.event for r in tape()[:-1]], mark(30_200, "50")),
        (),
        PaperSettings(run_id="liq", strategy="price_flow", leverage=D(10)),
    )
    row = summarize(result)
    assert row["liquidations"] == 1 and row["closed"] == 0 and row["cash_change"] < 0
    assert row["open_quantity"] == 0 and row["max_drawdown_pct"] > 0


def test_cli_checks_pilot_without_altering_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "pilot"
    path = directory / "paper.sqlite"
    archive = EventArchive(directory, max_bytes=2**20)
    for record in tape("100.20"):
        archive.append(record.event)
    archive.flush()
    result = replay(archive.records(), (), PaperSettings(run_id="pilot", strategy="price_flow"))
    assert check_pilot(path, result) == "no_journal"
    PaperJournal(path).save(result)
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["compare", "--directory", str(directory)])
    assert main() == 0
    assert path.read_bytes() == before
    report = json.loads(next(tmp_path.glob("comparison-*.json")).read_bytes())
    assert report["pilot_check"] == "matched"
    assert report["archive_sha256"] == result.archive_sha256
    assert len(report["runs"]) == 8
    assert (
        check_pilot(path, result.model_copy(update={"cash": D(0)})) == "state_or_archive_mismatch"
    )
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM business_events WHERE kind='fill'")
    assert main() == 1


def test_empty_and_inconsistent_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="Empty"):
        compare([])
    invalid = PaperResult.model_validate(
        {**replay(tape(), (), PaperSettings(run_id="test")).model_dump(), "open_quantity": "1"}
    )
    with pytest.raises(ValueError, match="quantities"):
        summarize(invalid)


def test_group_matches_independent_replays_on_reset_bad_book_and_partial_exit() -> None:
    events = [r.event for r in tape("100.30")[:-1]]
    events.extend(
        [
            book(30_150, 12, "100.30", "100.301", update_type="delta"),
            book(30_300, 1, "100", "100.001"),
            mark(30_400, "100"),
            book(30_450, 2, "101", "99"),
            book(30_500, 3, "100", "100.001", update_type="delta"),
            mark(31_150, "99"),
            book(31_200, 4, "99", "99.001"),
            book(31_310, 5, "99", "99.001", size="0.2"),
            book(32_220, 6, "99", "99.001"),
            book(32_340, 7, "99", "99.001"),
        ]
    )
    records = inputs(*events)
    for result in compare(records):
        assert result == replay(records, (), result.settings)
        assert summarize(result)["closed"] == 1
        assert sum(e.kind == "data_gap" for e in result.events) == 2


def test_group_requires_matching_data_windows() -> None:
    from exec_backtest.paper_replay import ReplayGroup

    with pytest.raises(ValueError, match="identical"):
        ReplayGroup(
            [
                PaperSettings(run_id="a", strategy="price_volume"),
                PaperSettings(run_id="b", strategy="price_flow", signal_window_ms=1),
            ]
        )
