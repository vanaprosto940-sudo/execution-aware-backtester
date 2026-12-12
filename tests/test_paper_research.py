"""Research uses the original arrival sequence, delayed execution and trading costs."""

import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from test_paper_compare import tape
from test_paper_replay import SYMBOL, at, book, inputs, instrument, mark, trade

from exec_backtest.market_archive import EventArchive, Gap
from exec_backtest.market_book import OrderBooks
from exec_backtest.paper_execution import Position
from exec_backtest.paper_journal import PaperJournal
from exec_backtest.paper_replay import PaperSettings, ReplayGroup, replay
from exec_backtest.paper_research import (
    HORIZONS,
    ResearchReplay,
    aligned_depth,
    exit_bps,
    main,
    research,
    scenarios,
)

D = Decimal


def test_controls_preserve_original_fills_and_gap_censors_probes(tmp_path: Path) -> None:
    records = tape("100.23")
    group = ReplayGroup(scenarios(), run_type=ResearchReplay)
    for record in records:
        group.step(record)
    for run in group.runs[:3]:
        expected = replay(records, (), run.settings)
        assert run.events == expected.events
        assert run.account.cash == expected.cash
    report = research(records, tmp_path / "absent.sqlite")
    assert report["pilot_check"] == "no_journal"
    for study in report["entry_studies"].values():
        assert study["paired_entries"] == 0
        assert len(study["observations"]) == len(HORIZONS)
        assert all(i["status"] == "gap" for i in study["observations"])
    assert report["runs"]["pause_depth"]["net_per_close"] is None


def test_horizon_uses_later_book_and_charges_both_fees(tmp_path: Path) -> None:
    events = [r.event for r in tape()[:-1]]
    for n in range(1, 902):
        ms = 30_120 + n * 1000
        events.append(book(ms, 20 + n * 2, "100.50", "100.501"))
        if n in HORIZONS:
            events.append(book(ms + 100, 21 + n * 2, "100.49", "100.491"))
    report = research(inputs(*events), tmp_path / "absent")
    for study in report["entry_studies"].values():
        assert study["paired_entries"] == 1
        expected = (D("100.49") - D("100.121") - D("0.00055") * D("200.611")) * 10000 / D("100.121")
        for horizon in HORIZONS:
            row = study["horizons_seconds"][horizon]
            assert row["counts"] == {"filled": 1}
            assert row["median_net_bps"] == row["paired_mean_net_bps"] == expected


@pytest.mark.parametrize(("size", "price"), [("0.01", "100.50"), ("100", "100.44")])
def test_probe_rejects_insufficient_depth_or_price_outside_limit(
    tmp_path: Path, size: str, price: str
) -> None:
    events = [r.event for r in tape()[:-1]]
    events.extend(book(30_120 + n * 1000, 20 + n, "100.50", "100.501") for n in range(1, 31))
    events.extend([book(60_219, 55, "101", "101.01"), book(60_220, 56, price, "100.51", size=size)])
    study = research(inputs(*events), tmp_path / "none")["entry_studies"]["baseline"]
    assert study["horizons_seconds"][30]["counts"] == {"not_fully_filled": 1}
    assert study["horizons_seconds"][60]["counts"] == {"end_of_archive": 1}
    assert study["horizons_seconds"][30]["mean_net_bps"] is None


def test_short_walks_asks_and_requires_all_levels() -> None:
    update = book(20, 1, "98", "99")
    update.data["a"] = [["99", "1"], ["99.50", "1"]]
    depth = OrderBooks().update(update)
    assert depth is not None
    short = Position(SYMBOL, "Sell", D(2), D(100), D(3), at(0), D(100), D("0.00055"))
    assert exit_bps(short, depth, D("99.49"), D(1)) is None
    assert exit_bps(short, depth, D("99.5"), D(1)) == (D("1.5") - D("398.5") * D("0.00055")) * 50


def test_trend_excludes_signal_window_and_resets_after_gap(tmp_path: Path) -> None:
    events = [instrument("0.001")]
    for n in range(150):
        price = "100" if n < 120 else "100.1"
        events.append(book(1000 * n, n + 10, price, str(D(price) + D("0.001"))))
    flow = trade(149900, "Buy").model_copy(update={"quantity": D(600)})
    signal = book(150000, 160, "100.30", "100.301")
    signal.data["b"] = [[str(D("100.30") - D("0.001") * i), "2"] for i in range(5)]
    signal.data["a"] = [[str(D("100.301") + D("0.001") * i), "1"] for i in range(5)]
    depth = OrderBooks().update(signal)
    assert depth and aligned_depth(depth, 1) and not aligned_depth(depth, -1)
    events.extend([flow, mark(149990, "100.3"), signal, book(150120, 161, "100.3", "100.301")])
    assert research(inputs(*events), tmp_path / "none")["runs"]["pause_both"]["entries"] == 1
    events[121] = book(120000, 130, "100", "100.001")
    assert research(inputs(*events), tmp_path / "none")["runs"]["pause_both"]["entries"] == 0
    events[121] = book(120000, 130, "100.10", "100.101")
    events.insert(50, Gap(received_at=at(48500), reason="reset"))
    rows = research(inputs(*events), tmp_path / "none")["runs"]
    assert rows["pause_depth"]["entries"] == 1 and rows["pause_trend"]["entries"] == 0


def test_profit_trigger_is_only_an_order_and_trail_waits_for_reversal(tmp_path: Path) -> None:
    events = [r.event for r in tape()[:-1]]
    events.append(book(31_200, 15, "100.40", "100.401"))
    early = research(inputs(*events), tmp_path / "none")["runs"]
    assert early["pause_target"]["closed"] == early["pause_trail"]["closed"] == 0
    events.extend(
        [
            book(31_300, 16, "100.39", "100.391"),
            book(31_500, 17, "100.32", "100.321"),
            book(31_600, 18, "100.31", "100.311"),
        ]
    )
    late = research(inputs(*events), tmp_path / "none")["runs"]
    assert late["pause_target"]["exit_orders_filled"] == {"net_target": 1}
    assert late["pause_trail"]["exit_orders_filled"] == {"net_trail": 1}
    assert late["pause_target"]["closed_after_fees"] > late["pause_trail"]["closed_after_fees"] > 0
    assert late["pause"]["closed"] == 0


def test_target_retries_after_partial_fill_and_can_lose(tmp_path: Path) -> None:
    events = [r.event for r in tape()[:-1]]
    events.extend(
        [
            book(31_200, 15, "100.40", "100.401"),
            book(31_300, 16, "100.39", "100.391", size="0.05"),
            book(32_300, 17, "100.05", "100.051"),
            book(32_410, 18, "100.05", "100.051"),
        ]
    )
    row = research(inputs(*events), tmp_path / "none")["runs"]["pause_target"]
    assert row["closed"] == 1 and row["closed_after_fees"] < 0
    assert row["exit_orders_filled"] == {"net_target": 2}


def test_cli_read_only_reconciliation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    directory = tmp_path / "pilot-8h"
    monkeypatch.setattr(sys, "argv", ["research", "--directory", str(directory)])
    with pytest.raises(SystemExit):
        main()
    archive = EventArchive(directory, max_bytes=2**20)
    with pytest.raises(ValueError, match="Empty"):
        main()
    for rec in tape():
        archive.append(rec.event)
    archive.flush()
    assert main() == 1
    path = directory / "paper.sqlite"
    control = replay(archive.records(), (), PaperSettings(run_id="pilot", strategy="price_flow"))
    PaperJournal(path).save(control)
    before = path.read_bytes()
    assert main() == 0 and path.read_bytes() == before
    report = json.loads(sorted(tmp_path.glob("research-*.json"))[-1].read_bytes())
    assert report["pilot_check"] == "matched"
    assert report["archive_sha256"] == control.archive_sha256
    assert len(report["runs"]) == 9
