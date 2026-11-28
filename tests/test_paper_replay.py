"""Deterministic settlement and risk tests for archived paper replay."""

import sqlite3
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import pytest
from test_bybit import NOW

from exec_backtest.bybit import Announcement, Instrument, MarketUpdate, Trade
from exec_backtest.market_archive import Event, EventArchive, FundingSettlement, Gap, RecordedEvent
from exec_backtest.market_book import OrderBooks
from exec_backtest.paper_execution import IsolatedAccount, Side, execute_ioc
from exec_backtest.paper_journal import JournalConflictError, PaperJournal, export_excel
from exec_backtest.paper_replay import PaperOrder, PaperReplay, PaperSettings, replay

SYMBOL = "DEMOUSDT"
D = Decimal


def instrument(step: str = "1") -> Instrument:
    return Instrument(
        symbol=SYMBOL,
        tick_size=D("0.001"),
        qty_step=D(step),
        min_qty=D(step),
        min_notional=D(1),
        max_market_qty=D(1000),
        min_leverage=D(1),
        max_leverage=D(100),
        leverage_step=D("0.01"),
        funding_interval_minutes=480,
        lower_funding_rate=None,
        upper_funding_rate=None,
        received_at=NOW,
        raw={},
    )


def at(milliseconds: int) -> datetime:
    return NOW + timedelta(milliseconds=milliseconds)


def mark(milliseconds: int, price: str) -> MarketUpdate:
    return MarketUpdate(
        kind="ticker",
        symbol=SYMBOL,
        topic=f"tickers.{SYMBOL}",
        update_type="delta",
        exchange_at=at(milliseconds),
        matching_at=None,
        sequence=None,
        received_at=at(milliseconds),
        data={"markPrice": price},
    )


def book(
    milliseconds: int,
    uid: int,
    bid: str,
    ask: str,
    *,
    size: str = "100",
    update_type: str = "snapshot",
) -> MarketUpdate:
    return MarketUpdate.model_validate(
        {
            "kind": "orderbook",
            "symbol": SYMBOL,
            "topic": f"orderbook.50.{SYMBOL}",
            "update_type": update_type,
            "exchange_at": at(milliseconds),
            "matching_at": None,
            "sequence": uid + 20,
            "received_at": at(milliseconds),
            "data": {"u": uid, "b": [[bid, size]], "a": [[ask, size]]},
        }
    )


def order(
    oid: str,
    ordinal: int,
    side: Side = "Buy",
    limit: str = "1",
    quantity: str = "40",
    stress: str | None = "0.993",
    *,
    closing: bool = False,
) -> PaperOrder:
    return PaperOrder(
        order_id=oid,
        after_ordinal=ordinal,
        symbol=SYMBOL,
        action="close" if closing else "open",
        side=side,
        limit=D(limit),
        quantity=D(quantity),
        stress_exit=D(stress) if stress else None,
    )


def inputs(*events: Event) -> list[RecordedEvent]:
    return [RecordedEvent(i, event) for i, event in enumerate(events, 1)]


def test_spec_scenario_matches_exact_equity_and_replays_identically(tmp_path: Path) -> None:
    archive = EventArchive(tmp_path, max_bytes=2**22, batch_size=3)
    events = [
        instrument(),
        mark(0, "1"),
        book(0, 10, "0.999", "1"),
        book(50, 11, "0.998", "1"),
        book(150, 12, "0.999", "1"),
        mark(300_150, "1.008"),
        book(300_150, 13, "1.008", "1.009"),
        book(300_260, 14, "1.008", "1.009"),
    ]
    for event in events:
        archive.append(event)
    archive.flush()
    plan = [order("entry", 3), order("exit", 7, "Sell", "1.008", stress=None, closing=True)]
    settings = PaperSettings(run_id="case-1")
    result = replay(archive.records(), plan, settings)
    assert result == replay(archive.records(), plan, settings)
    assert result.cash == result.equity == D("40.275824")
    assert result.open_quantity == 0 and result.equity_observed
    fills = [event for event in result.events if event.kind == "fill"]
    assert [fill.ordinal for fill in fills] == [5, 8]
    assert [D(f.details["fee"]) for f in fills] == [D("0.022000"), D("0.022176")]
    assert replay(archive.records(), (), PaperSettings(run_id="control")).equity == D(40)
    journal = PaperJournal(tmp_path / "paper.sqlite")
    journal.save(result)
    journal.save(result)
    restored = PaperJournal(tmp_path / "paper.sqlite").load("case-1")
    assert restored == result
    assert restored.peak_equity == D("40.298")
    assert len(restored.archive_sha256) == 64 and len(restored.orders_sha256) == 64
    workbook = tmp_path / "reports" / "case-1.xlsx"
    export_excel(restored, workbook)
    with ZipFile(workbook) as xlsx:
        assert b"40.275824" in xlsx.read("xl/worksheets/sheet1.xml")
        assert "Качество данных".encode() in xlsx.read("xl/workbook.xml")
    with pytest.raises(JournalConflictError, match="different input"):
        journal.save(replay(archive.records(), (), settings))


def test_replay_commit_rolls_back_a_partial_write(tmp_path: Path) -> None:
    path = tmp_path / "paper.sqlite"
    journal = PaperJournal(path)
    result = replay(
        inputs(Gap(reason="test", received_at=NOW)), (), PaperSettings(run_id="recovery")
    )
    with sqlite3.connect(path) as connection:
        connection.execute("""CREATE TRIGGER reject_event BEFORE INSERT ON business_events
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="simulated write failure"):
        journal.save(result)
    with pytest.raises(KeyError, match="recovery"):
        journal.load("recovery")
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER reject_event")
    journal.save(result)
    workbook = tmp_path / "blocked.xlsx"
    workbook.mkdir()
    with pytest.raises(OSError):
        export_excel(journal.load("recovery"), workbook)
    assert journal.load("recovery") == result
    workbook.rmdir()
    export_excel(journal.load("recovery"), workbook)
    assert workbook.is_file()


def test_ioc_walks_prices_and_cancels_rest_after_rounding() -> None:
    update = book(0, 1, "0.99", "1").model_copy(
        update={
            "data": {
                "u": 1,
                "b": [["0.99", "6"]],
                "a": [["1", "2.7"], ["1.02", "3.2"], ["1.05", "10"]],
            }
        }
    )
    depth = OrderBooks().update(update)
    assert depth is not None
    filled = execute_ioc(depth, "Buy", D("9.9"), D("1.02"), D(1), D("0.001"))
    assert [(f.price, f.quantity, f.fee) for f in filled] == [
        (D(1), D(2), D("0.002")),
        (D("1.02"), D(3), D("0.00306")),
    ]
    assert execute_ioc(depth, "Sell", D(1), D(1), D(1), D("0.001")) == ()


def test_gap_and_old_approval_block_entry_until_fresh_book_and_mark() -> None:
    records = inputs(
        instrument(),
        mark(0, "1"),
        book(0, 10, "0.999", "1"),
        Gap(symbols=(SYMBOL,), reason="queue_overflow", received_at=at(80)),
        book(140, 11, "0.999", "1", update_type="delta"),
        book(400, 1, "0.999", "1"),
        mark(410, "1"),
        book(3000, 2, "0.999", "1"),
        mark(3100, "1"),
        book(3230, 3, "0.999", "1"),
    )
    plan = [
        order("before-gap", 3),
        order("during-gap", 5),
        order("without-mark", 6),
        order("expires-too-soon", 7),
        order("valid", 9),
        order("valid", 9),
    ]
    result = replay(records, plan, PaperSettings(run_id="gaps"))
    assert [e.details["reason"] for e in result.events if e.kind == "rejected"] == [
        "book_unavailable",
        "position_or_mark_unavailable",
    ]
    assert [e.details["reason"] for e in result.events if e.kind == "cancelled"] == [
        "data_gap",
        "expired",
    ]
    assert [e.details["order_id"] for e in result.events if e.kind == "fill"] == ["valid"]
    assert result.open_quantity == 40


@pytest.mark.parametrize(
    ("high", "stop_mark", "expected_peak", "threshold"),
    [
        ("100", "50", "40", "20"),
        ("200", "100", "80", "40"),
    ],
)
def test_drawdown_preserves_peak_and_reduces_only_actual_position(
    high: str, stop_mark: str, expected_peak: str, threshold: str
) -> None:
    result = replay(
        inputs(
            instrument("0.1"),
            mark(0, "100"),
            book(0, 10, "99", "100"),
            book(120, 11, "99", "100"),
            mark(300, high),
            mark(600, stop_mark),
            book(800, 12, stop_mark, str(D(stop_mark) + 1), size="0.2"),
            book(900, 13, stop_mark, str(D(stop_mark) + 1), size="1"),
            mark(920, stop_mark),
        ),
        [order("entry", 3, limit="100", quantity="0.4", stress="99"), order("after-stop", 9)],
        PaperSettings(run_id="loss", leverage=D(1), taker_fee=D(0)),
    )
    event = next(item for item in result.events if item.kind == "drawdown_stop")
    assert D(event.details["equity"]) == D(threshold) and result.peak_equity == D(expected_peak)
    fills = [
        event
        for event in result.events
        if event.kind == "fill" and event.details["reason"] == "drawdown"
    ]
    assert [D(fill.details["quantity"]) for fill in fills] == [D("0.2"), D("0.2")]
    assert result.stopped and result.equity == D(threshold) and result.open_quantity == 0
    assert any(
        e.kind == "rejected" and e.details["reason"] == "entries_blocked" for e in result.events
    )


def test_funding_is_signed_deduplicated_and_applies_to_position_at_settlement() -> None:
    funding = FundingSettlement(
        source="fixture",
        symbol=SYMBOL,
        settled_at=at(180),
        received_at=at(450),
        rate=D("0.001"),
        mark=D("1"),
    )
    records = inputs(
        instrument(),
        mark(0, "1"),
        book(0, 10, "1", "1.001"),
        book(120, 11, "1", "1.001"),
        book(220, 12, "0.999", "1"),
        funding,
        funding,
    )
    plan = [
        order("short", 3, "Sell", "1", "20", "1.007"),
        order("cover", 4, "Buy", "1", "99", None, closing=True),
    ]
    result = replay(records, plan, PaperSettings(run_id="short"))
    assert result.cash == D("39.998") and result.open_quantity == 0
    applied = [event for event in result.events if event.kind == "funding"]
    assert len(applied) == 1 and D(applied[0].details["cash_change"]) == D("0.020")
    ledger = IsolatedAccount(D(40))
    assert ledger.apply_funding("Buy", D(40), D("0.001"), D(1)) == D("-0.04")
    assert ledger.apply_funding("Buy", D(40), D("-0.001"), D(1)) == D("0.04")


@pytest.mark.parametrize(
    ("side", "bid", "ask", "stress", "bad_mark"),
    [
        ("Buy", "99", "100", "99", "89"),
        ("Sell", "100", "101", "101", "111"),
    ],
)
def test_liquidation_uses_mark_even_without_a_book(
    side: Side, bid: str, ask: str, stress: str, bad_mark: str
) -> None:
    result = replay(
        inputs(
            instrument("0.1"),
            mark(0, "100"),
            book(0, 10, bid, ask),
            book(120, 11, bid, ask),
            Gap(reason="transport", received_at=at(150)),
            mark(200, bad_mark),
        ),
        [order("entry", 3, side, "100", "1", stress)],
        PaperSettings(run_id="liq", leverage=D(10), risk_fraction=D("0.1"), taker_fee=D(0)),
    )
    assert result.open_quantity == 0 and result.cash == D(30)
    assert any(
        event.kind == "liquidated" and event.details["mark"] == bad_mark for event in result.events
    )


def delisting(title: str, ms: int, tags: list[str] | None = None) -> Announcement:
    return Announcement(
        title=title,
        description="",
        category="delistings",
        url="https://announcements.bybit.com/example",
        tags=tags or [],
        version=title,
        announcement_at=None,
        published_at=None,
        scheduled_at=None,
        first_received_at=at(ms),
        raw={},
    )


def test_perpetual_delisting_blocks_new_entry_and_exits_open_position() -> None:
    records = inputs(
        instrument(),
        mark(0, "1"),
        book(0, 10, "0.999", "1"),
        delisting("Spot Delisting DEMOUSDT", 30),
        book(150, 11, "0.999", "1"),
        delisting("XDEMOUSDT Perpetual", 160),
        delisting("Delisting DEMOUSDT Perpetual", 180),
        book(300, 12, "0.999", "1"),
    )
    plan = [order("first", 3), order("reopen", 8)]
    result = replay(records, plan, PaperSettings(run_id="delist"))
    assert result.open_quantity == 0
    assert [e.ordinal for e in result.events if e.kind == "delisted"] == [7]
    assert any(e.kind == "fill" and e.details["reason"] == "delisting" for e in result.events)
    assert any(
        e.kind == "rejected" and e.details["reason"] == "entries_blocked" for e in result.events
    )


def test_replay_rejects_missing_records_and_reports_unobserved_equity() -> None:
    settings = PaperSettings(run_id="bounds")
    with pytest.raises(ValueError, match="complete original arrival sequence"):
        PaperReplay(settings).process(RecordedEvent(5, instrument()))
    with pytest.raises(ValueError, match="unavailable records"):
        replay(inputs(instrument()), [order("missing", 7)], settings)
    result = replay(
        inputs(
            instrument(),
            mark(0, "1"),
            book(0, 10, "0.999", "1"),
            book(120, 11, "0.999", "1"),
            Gap(reason="paused", received_at=at(150)),
        ),
        [order("open", 3)],
        settings,
    )
    assert not result.equity_observed and result.open_quantity == 40


def trade(milliseconds: int, side: Side, *, block: bool = False) -> Trade:
    return Trade(
        symbol=SYMBOL,
        trade_id=str(milliseconds),
        side=side,
        price=D(100),
        quantity=D(3),
        block_trade=block,
        rpi=False,
        sequence=1,
        exchange_at=at(milliseconds),
        message_at=at(milliseconds),
        received_at=at(milliseconds),
        raw={},
    )


def test_control_and_flow_use_the_same_past_data_with_distinct_rule(tmp_path: Path) -> None:
    tape = inputs(
        instrument("0.1"),
        mark(0, "100"),
        book(0, 10, "100", "100.001"),
        trade(200, "Sell"),
        trade(300, "Buy", block=True),
        mark(490, "101"),
        book(510, 11, "101", "101.001"),
        book(640, 12, "101", "101.001"),
        mark(1750, "101.005"),
        book(1800, 13, "101.005", "101.006"),
        book(1920, 14, "101.005", "101.006"),
    )
    options = {"signal_window_ms": 500, "min_trade_notional": D(10), "hold_seconds": 1}
    control = replay(tape, (), PaperSettings(run_id="volume", strategy="price_volume", **options))
    flow = replay(tape, (), PaperSettings(run_id="flow", strategy="price_flow", **options))
    assert [e.ordinal for e in control.events if e.kind == "fill"] == [8, 11]
    assert any("holding_time" in e.details["order_id"] for e in control.events if e.kind == "fill")
    assert not any(e.kind == "fill" for e in flow.events)
    assert control.archive_sha256 == flow.archive_sha256 and flow.equity == D(40)
    journal = PaperJournal(tmp_path / "paper.sqlite")
    journal.save(control)
    journal.save(flow)
    assert journal.load("volume") == control and journal.load("flow") == flow


def test_flow_rewarms_after_gap_and_ignores_pre_restart_trades() -> None:
    tape = inputs(
        instrument("0.1"),
        mark(0, "100"),
        book(0, 10, "100", "100.001"),
        trade(250, "Buy"),
        Gap(reason="queue_overflow", received_at=at(400)),
        book(600, 1, "101", "101.001"),
        mark(650, "101"),
        book(1150, 2, "102", "102.001"),
        trade(1180, "Buy"),
        mark(1250, "102"),
        book(1260, 3, "102", "102.001"),
        book(1380, 4, "102", "102.001"),
    )
    settings = PaperSettings(
        run_id="flow-gap", strategy="price_flow", signal_window_ms=500, min_trade_notional=D(10)
    )
    result = replay(tape, (), settings)
    assert [e.ordinal for e in result.events if e.kind == "candidate"] == [11]
    assert [e.ordinal for e in result.events if e.kind == "fill"] == [12]
