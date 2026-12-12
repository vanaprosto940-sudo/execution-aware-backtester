"""Deterministic USDT paper replay over committed market observations."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, TypeAdapter

from exec_backtest.bybit import Announcement, Disconnect, Instrument, MarketUpdate
from exec_backtest.market_archive import EventArchive, FundingSettlement, Gap, RecordedEvent
from exec_backtest.market_book import Book, BookError, OrderBooks
from exec_backtest.momentum import Features, MomentumWindow
from exec_backtest.paper_execution import (
    ZERO,
    IsolatedAccount,
    Side,
    execute_ioc,
    floor_step,
    opposite,
)

Strategy = Literal[
    "scripted", "price_volume", "price_flow", "flow_pause", "flow_cost", "flow_selective"
]
MARKET_STRATEGIES = tuple(name for name in get_args(Strategy) if name != "scripted")
REENTRY_PAUSE = timedelta(seconds=60)


class PaperSettings(BaseModel):
    run_id: str = Field(min_length=1)
    strategy: Strategy = "scripted"
    initial_cash: Decimal = Field(default=Decimal(40), gt=0)
    leverage: Decimal = Field(default=Decimal(3), ge=1)
    taker_fee: Decimal = Field(default=Decimal("0.00055"), ge=0, lt=1)
    maintenance_rate: Decimal = Field(default=Decimal("0.005"), ge=0, lt=1)
    maintenance_deduction: Decimal = Field(default=ZERO, ge=0)
    risk_fraction: Decimal = Field(default=Decimal("0.01"), gt=0, le=1)
    drawdown_limit: Decimal = Field(default=Decimal("0.5"), gt=0, lt=1)
    max_quote_age_ms: int = Field(default=2000, gt=0)
    latency_ms: int = Field(default=100, ge=0)
    approval_lifetime_ms: int = Field(default=2000, gt=0)
    target_equity: Decimal = Field(default=Decimal(400), gt=0)
    signal_window_ms: int = Field(default=30_000, gt=0)
    decision_interval_ms: int = Field(default=1000, gt=0)
    min_return_bps: Decimal = Field(default=Decimal(10), gt=0)
    min_trade_notional: Decimal = Field(default=Decimal(50_000), gt=0)
    min_flow_fraction: Decimal = Field(default=Decimal("0.2"), gt=0, le=1)
    max_spread_bps: Decimal = Field(default=Decimal(15), gt=0)
    order_slippage_bps: Decimal = Field(default=Decimal(2), ge=0, lt=10_000)
    stop_fraction: Decimal = Field(default=Decimal("0.007"), gt=0, lt=1)
    hold_seconds: int = Field(default=300, gt=0)


class PaperOrder(BaseModel):
    order_id: str = Field(min_length=1)
    after_ordinal: int = Field(gt=0)
    symbol: str = Field(min_length=1)
    action: Literal["open", "close"]
    side: Side
    quantity: Decimal = Field(gt=0)
    limit: Decimal = Field(gt=0)
    stress_exit: Decimal | None = Field(default=None, gt=0)
    features: dict[str, str] = Field(default_factory=dict)


class BusinessEvent(BaseModel):
    run_id: str
    ordinal: int
    at: datetime
    kind: str
    symbol: str | None
    details: dict[str, str]


class PaperResult(BaseModel):
    settings: PaperSettings
    archive_sha256: str = ""
    orders_sha256: str = ""
    last_ordinal: int
    cash: Decimal
    equity: Decimal
    peak_equity: Decimal
    open_quantity: Decimal
    equity_observed: bool
    stopped: bool
    first_target_at: datetime | None
    events: list[BusinessEvent]


@dataclass(frozen=True, slots=True)
class Approval:
    order: PaperOrder
    quantity: Decimal
    limit: Decimal
    ready_at: datetime
    expires_at: datetime


class PaperReplay:
    """Apply one available event at a time and journal all paper decisions."""

    def __init__(self, settings: PaperSettings) -> None:
        self.settings = settings
        self.account = IsolatedAccount(settings.initial_cash)
        self.peak = settings.initial_cash
        self.books = OrderBooks()
        self.instruments: dict[str, Instrument] = {}
        self.marks: dict[str, tuple[Decimal, datetime]] = {}
        self.delisted: dict[str, tuple[int, datetime]] = {}
        self.pending: Approval | None = None
        self.seen_orders: set[str] = set()
        self.funding_seen: set[tuple[str, datetime]] = set()
        self.exposures: dict[str, list[tuple[datetime, Side, Decimal]]] = defaultdict(list)
        self.stop_ordinal: int | None = None
        self.stop_at: datetime | None = None
        self.first_target_at: datetime | None = None
        self.ordinal = 0
        self.now: datetime | None = None
        self.events: list[BusinessEvent] = []
        self.last_flat_at: datetime | None = None
        self.last_decision: dict[str, datetime] = {}
        self.momentum = (
            MomentumWindow(timedelta(milliseconds=settings.signal_window_ms))
            if settings.strategy != "scripted"
            else None
        )

    @property
    def when(self) -> datetime:
        if self.now is None:
            raise ValueError("No market events are available")
        return self.now

    def emit(self, kind: str, symbol: str | None = None, **details: object) -> None:
        self.events.append(
            BusinessEvent(
                run_id=self.settings.run_id,
                ordinal=self.ordinal,
                at=self.when,
                kind=kind,
                symbol=symbol,
                details={name: str(value) for name, value in details.items()},
            )
        )

    def _cancel(self, reason: str) -> None:
        if self.pending is not None:
            order = self.pending.order
            self.emit("cancelled", order.symbol, order_id=order.order_id, reason=reason)
            self.pending = None

    def _gap(self, symbols: tuple[str, ...], reason: str) -> None:
        self.books.invalidate(symbols)
        for symbol in symbols or tuple(self.marks):
            self.marks.pop(symbol, None)
        if self.pending and (not symbols or self.pending.order.symbol in symbols):
            self._cancel("data_gap")
        self.emit("data_gap", reason=reason, symbols=",".join(symbols))

    def _risk_snapshot(self) -> None:
        equity = self.account.equity
        self.peak = max(self.peak, equity)
        self.emit("equity", equity=equity, cash=self.account.cash, peak=self.peak)
        if self.first_target_at is None and equity >= self.settings.target_equity:
            self.first_target_at = self.when
            self.emit("target_reached", equity=equity)
        if self.stop_ordinal is None and equity <= self.peak * (1 - self.settings.drawdown_limit):
            self.stop_ordinal, self.stop_at = self.ordinal, self.when
            self._cancel("drawdown_limit")
            self.emit("drawdown_stop", equity=equity, peak=self.peak)

    def _record_exposure(self, symbol: str, side: Side) -> None:
        position = self.account.position
        qty = position.quantity if position is not None else ZERO
        if position is None:
            self.last_flat_at = self.when
        self.exposures[symbol].append((self.when, side, qty))

    def _ticker(self, event: MarketUpdate) -> None:
        value = event.data.get("markPrice")
        if value in (None, ""):
            return
        try:
            mark = Decimal(str(value))
            if not mark.is_finite() or mark <= 0:
                raise ValueError("non-positive or non-finite mark")
        except (ValueError, InvalidOperation):
            self._gap((event.symbol,), "invalid_mark")
            return
        self.marks[event.symbol] = (mark, event.received_at)
        position = self.account.position
        if position is not None and position.symbol == event.symbol:
            position.mark = mark
            loss = self.account.liquidate_if_needed(
                self.settings.maintenance_rate, self.settings.maintenance_deduction
            )
            if loss is not None:
                self._cancel("liquidation")
                self._record_exposure(position.symbol, position.side)
                self.emit("liquidated", position.symbol, mark=mark, isolated_loss=loss)
            self._risk_snapshot()

    def _fund(self, event: FundingSettlement) -> None:
        key = (event.symbol, event.settled_at)
        if key in self.funding_seen or event.settled_at > self.when:
            return
        self.funding_seen.add(key)
        for at, side, qty in reversed(self.exposures[event.symbol]):
            if at <= event.settled_at:
                amount = self.account.apply_funding(side, qty, event.rate, event.mark)
                if amount:
                    self.emit("funding", event.symbol, cash_change=amount, rate=event.rate)
                    self._risk_snapshot()
                break

    def _announce(self, event: Announcement) -> None:
        self.emit(
            "announcement",
            url=event.url,
            title=event.title,
            category=event.category,
            version=event.version,
            scheduled_at=event.scheduled_at,
        )
        if event.category != "delistings":
            return
        text = f"{event.title} {event.description}".upper()
        if "PERPETUAL" not in text and not any("derivativ" in tag.lower() for tag in event.tags):
            return
        words = set(text.replace("/", " ").replace("-", " ").split())
        for symbol in sorted(self.instruments.keys() - self.delisted.keys()):
            if not any(word.strip(".,:;()[]") == symbol for word in words):
                continue
            self.delisted[symbol] = (self.ordinal, self.when)
            if (
                self.pending
                and self.pending.order.symbol == symbol
                and self.pending.order.action == "open"
            ):
                self._cancel("delisting")
            self.emit("delisted", symbol, url=event.url, version=event.version)

    def _valid_book(self, symbol: str) -> Book | None:
        book = self.books.books.get(symbol)
        max_age = timedelta(milliseconds=self.settings.max_quote_age_ms)
        return book if book is not None and book.fresh(self.when, max_age) else None

    def _mark(self, symbol: str) -> Decimal | None:
        item = self.marks.get(symbol)
        max_age = timedelta(milliseconds=self.settings.max_quote_age_ms)
        if item is not None and timedelta() <= self.when - item[1] <= max_age:
            return item[0]
        return None

    def _open_size(
        self, order: PaperOrder, book: Book, info: Instrument, limit: Decimal
    ) -> Decimal:
        settings = self.settings
        stress = order.stress_exit
        if (
            stress is None
            or (order.side == "Buy" and stress >= limit)
            or (order.side == "Sell" and stress <= limit)
        ):
            return ZERO
        leverage = settings.leverage
        if (
            not info.min_leverage <= leverage <= info.max_leverage
            or info.leverage_step <= 0
            or (leverage - info.min_leverage) % info.leverage_step != 0
        ):
            return ZERO
        best_price = book.asks[0][0] if order.side == "Buy" else book.bids[0][0]
        maximum_price = max(best_price, limit)
        loss_per_unit = abs(limit - stress) + (maximum_price + stress) * settings.taker_fee
        exit_reserve = maximum_price * (
            1 - 1 / leverage if order.side == "Buy" else 1 + 1 / leverage
        )
        margin_per_unit = (
            maximum_price / leverage + (maximum_price + exit_reserve) * settings.taker_fee
        )
        quantity = floor_step(
            max(
                ZERO,
                min(
                    order.quantity,
                    info.max_market_qty or order.quantity,
                    self.account.equity * settings.risk_fraction / loss_per_unit,
                    self.account.free_cash / margin_per_unit,
                ),
            ),
            info.qty_step,
        )
        return (
            quantity if quantity >= info.min_qty and quantity * limit >= info.min_notional else ZERO
        )

    def submit(self, order: PaperOrder) -> None:
        if order.after_ordinal != self.ordinal:
            raise ValueError("Order was submitted outside its declared observation")
        if order.order_id in self.seen_orders:
            return
        self.seen_orders.add(order.order_id)
        self.emit(
            "candidate",
            order.symbol,
            order_id=order.order_id,
            side=order.side,
            action=order.action,
            requested=order.quantity,
            limit=order.limit,
            stress_exit=order.stress_exit,
            features=order.features,
        )
        book, info = self._valid_book(order.symbol), self.instruments.get(order.symbol)
        position = self.account.position
        reason = "size_or_contract"
        quantity = ZERO
        limit = order.limit
        if self.pending is not None:
            reason = "pending_order"
        elif book is None:
            reason = "book_unavailable"
        elif info is not None and info.qty_step > 0 and info.tick_size > 0:
            limit = floor_step(limit, info.tick_size)
            if order.side == "Sell" and limit < order.limit:
                limit += info.tick_size
            if order.action == "close":
                if (
                    position is not None
                    and position.symbol == order.symbol
                    and order.side == opposite(position.side)
                ):
                    quantity = floor_step(min(order.quantity, position.quantity), info.qty_step)
                else:
                    reason = "reduce_only"
            elif self.stop_ordinal is not None or order.symbol in self.delisted:
                reason = "entries_blocked"
            elif position is not None or self._mark(order.symbol) is None:
                reason = "position_or_mark_unavailable"
            elif limit > 0:
                quantity = self._open_size(order, book, info, limit)
        if quantity <= 0 or limit <= 0:
            self.emit("rejected", order.symbol, order_id=order.order_id, reason=reason)
            return
        self.pending = Approval(
            order,
            quantity,
            limit,
            self.when + timedelta(milliseconds=self.settings.latency_ms),
            self.when + timedelta(milliseconds=self.settings.approval_lifetime_ms),
        )
        self.emit(
            "approved",
            order.symbol,
            order_id=order.order_id,
            quantity=quantity,
            limit=limit,
            ready_at=self.pending.ready_at.isoformat(),
            expires_at=self.pending.expires_at.isoformat(),
        )

    def _match(
        self, book: Book, order: PaperOrder, quantity: Decimal, limit: Decimal, reason: str = "ioc"
    ) -> None:
        info = self.instruments[book.symbol]
        position = self.account.position
        if order.action == "open":
            mark = self._mark(order.symbol)
            if (
                mark is None
                or self.stop_ordinal is not None
                or position is not None
                or order.symbol in self.delisted
            ):
                self.emit(
                    "cancelled", order.symbol, order_id=order.order_id, reason="entry_recheck"
                )
                return
            quantity = min(quantity, self._open_size(order, book, info, limit))
        else:
            mark = ZERO
            if (
                position is None
                or position.symbol != order.symbol
                or order.side != opposite(position.side)
            ):
                return
            quantity = min(quantity, position.quantity)
        if quantity <= 0:
            self.emit("cancelled", order.symbol, order_id=order.order_id, reason="size_recheck")
            return
        self.emit(
            "order",
            order.symbol,
            order_id=order.order_id,
            source_ordinal=order.after_ordinal,
            quantity=quantity,
            limit=limit,
            book_update_id=book.update_id,
            reason=reason,
        )
        fills = execute_ioc(
            book, order.side, quantity, limit, info.qty_step, self.settings.taker_fee
        )
        assert mark is not None
        filled = sum((item.quantity for item in fills), ZERO)
        if fills:
            if order.action == "open":
                self.account.enter(
                    order.symbol,
                    order.side,
                    fills,
                    self.settings.leverage,
                    self.when,
                    mark,
                    self.settings.taker_fee,
                )
            else:
                assert position is not None
                self.account.exit(fills)
            side = order.side if position is None else position.side
            self._record_exposure(order.symbol, side)
            for fill in fills:
                self.emit(
                    "fill",
                    order.symbol,
                    order_id=order.order_id,
                    action=order.action,
                    side=order.side,
                    price=fill.price,
                    quantity=fill.quantity,
                    fee=fill.fee,
                    book_update_id=book.update_id,
                    reason=reason,
                )
            self._risk_snapshot()
        if filled < quantity:
            self.emit(
                "cancelled",
                order.symbol,
                order_id=order.order_id,
                remaining=quantity - filled,
                reason=reason,
            )

    def _on_book(self, book: Book) -> None:
        if self._valid_book(book.symbol) is None:
            return
        position = self.account.position
        basis = self.delisted.get(book.symbol)
        reason = "delisting"
        if self.stop_ordinal is not None and self.stop_at is not None:
            basis, reason = (self.stop_ordinal, self.stop_at), "drawdown"
        if (
            position is not None
            and position.symbol == book.symbol
            and basis is not None
            and self.ordinal > basis[0]
            and self.when >= basis[1] + timedelta(milliseconds=self.settings.latency_ms)
        ):
            side = opposite(position.side)
            limit = book.asks[-1][0] if side == "Buy" else book.bids[-1][0]
            order = PaperOrder(
                order_id=f"{reason}-{basis[0]}-{self.ordinal}",
                after_ordinal=self.ordinal,
                symbol=book.symbol,
                action="close",
                side=side,
                quantity=position.quantity,
                limit=limit,
            )
            self._cancel("forced_exit")
            self._match(book, order, position.quantity, limit, reason)
            return
        pending = self.pending
        if (
            pending is not None
            and self.when >= pending.ready_at
            and pending.order.symbol == book.symbol
        ):
            self.pending = None
            self._match(book, pending.order, pending.quantity, pending.limit)

    def _advance(self, record: RecordedEvent) -> None:
        if record.ordinal != self.ordinal + 1:
            raise ValueError("Replay requires the complete original arrival sequence")
        self.ordinal = record.ordinal
        self.now = max(self.now or record.received_at, record.received_at)
        if self.pending is not None and self.when > self.pending.expires_at:
            self._cancel("expired")

    def process(self, record: RecordedEvent) -> None:
        self._advance(record)
        event = record.event
        if isinstance(event, Gap):
            if event.scope == "market":
                self._gap(event.symbols, event.reason)
            else:
                self.emit("news_gap", reason=event.reason)
        elif isinstance(event, Disconnect):
            self._gap(
                tuple(sorted({topic.rsplit(".", 1)[1] for topic in event.topics})), event.reason
            )
        elif isinstance(event, Instrument):
            self.instruments[event.symbol] = event
        elif isinstance(event, Announcement):
            self._announce(event)
        elif isinstance(event, FundingSettlement):
            self._fund(event)
        elif isinstance(event, MarketUpdate):
            if event.kind == "ticker":
                self._ticker(event)
                return
            self._update_book(event, (self,))

    def _update_book(self, event: MarketUpdate, runs: tuple[PaperReplay, ...]) -> None:
        # Synchronized replays share immutable L2 snapshots, never orders or balances.
        ready_before = self._valid_book(event.symbol) is not None
        if ready_before and event.update_type == "snapshot" and event.data.get("u") == 1:
            for run in runs:
                run._gap((event.symbol,), "exchange_book_reset")
            ready_before = False
        try:
            book = self.books.update(event)
        except BookError as exc:
            for run in runs:
                run._gap((event.symbol,), str(exc))
            return
        if book is not None:
            became_ready = not ready_before and self._valid_book(event.symbol) is not None
            for run in runs:
                run.books.books[event.symbol] = book
                if became_ready:
                    run.emit("book_ready", event.symbol, update_id=book.update_id)
                run._on_book(book)

    def decide(self, record: RecordedEvent) -> None:
        self._decide_group(record, (self,))

    def _decide_group(self, record: RecordedEvent, runs: tuple[PaperReplay, ...]) -> None:
        if self.momentum is None:
            return
        event = record.event
        book = self._valid_book(event.symbol) if isinstance(event, MarketUpdate) else None
        features = self.momentum.observe(record, self.when, book)
        if book is not None and isinstance(event, MarketUpdate) and event.kind == "orderbook":
            for run in runs:
                run._consider(book, features)

    def _consider(self, book: Book, features: Features | None) -> None:
        if self.pending or self.stop_ordinal is not None or self.delisted.get(book.symbol):
            return
        if not self._decision_due(book.symbol):
            return
        candidate = (
            self._position_exit(book, features)
            if self.account.position
            else self._entry(book, features)
        )
        if candidate:
            self.last_decision[book.symbol] = self.when
            self.submit(candidate)

    def _decision_due(self, symbol: str) -> bool:
        previous = self.last_decision.get(symbol)
        return previous is None or self.when - previous >= timedelta(
            milliseconds=self.settings.decision_interval_ms
        )

    def _limit(self, book: Book, side: Side) -> Decimal:
        slip = self.settings.order_slippage_bps / 10_000
        return book.asks[0][0] * (1 + slip) if side == "Buy" else book.bids[0][0] * (1 - slip)

    def _entry(self, book: Book, features: Features | None) -> PaperOrder | None:
        settings = self.settings
        if (
            features is None
            or abs(features.return_bps) < settings.min_return_bps
            or features.gross_notional < settings.min_trade_notional
            or features.spread_bps > settings.max_spread_bps
        ):
            return None
        direction = 1 if features.return_bps > 0 else -1
        if (
            settings.strategy != "price_volume"
            and direction * features.signed_fraction < settings.min_flow_fraction
        ):
            return None
        if (
            settings.strategy in ("flow_pause", "flow_selective")
            and self.last_flat_at is not None
            and self.when - self.last_flat_at < REENTRY_PAUSE
        ):
            return None
        # A filter on the *past* move, never an estimate of the next return.
        if settings.strategy in ("flow_cost", "flow_selective"):
            hurdle = (
                20_000 * settings.taker_fee + features.spread_bps + 2 * settings.order_slippage_bps
            )
            if abs(features.return_bps) <= hurdle:
                return None
        side: Side = "Buy" if direction == 1 else "Sell"
        limit = self._limit(book, side)
        return PaperOrder(
            order_id=f"{settings.strategy}-{self.ordinal}-{book.symbol}",
            after_ordinal=self.ordinal,
            symbol=book.symbol,
            action="open",
            side=side,
            quantity=self.account.equity * settings.leverage / limit,
            limit=limit,
            stress_exit=limit * (1 - direction * settings.stop_fraction),
            features={
                "from_ordinal": str(features.first_ordinal),
                "through_ordinal": str(features.last_ordinal),
                "price_return_bps": str(features.return_bps),
                "spread_bps": str(features.spread_bps),
                "trade_notional": str(features.gross_notional),
                "signed_fraction": str(features.signed_fraction),
            },
        )

    def _position_exit(self, book: Book, features: Features | None) -> PaperOrder | None:
        position = self.account.position
        if position is None or position.symbol != book.symbol:
            return None
        side = opposite(position.side)
        direction = 1 if position.side == "Buy" else -1
        settings = self.settings
        limit = self._limit(book, side)
        reason = ""
        if direction * (limit / position.entry_price - 1) <= -settings.stop_fraction:
            reason = "protective_exit"
        elif self.when - position.opened_at >= timedelta(seconds=settings.hold_seconds):
            reason = "holding_time"
        elif features is not None and features.return_bps * direction <= -settings.min_return_bps:
            reason = "momentum_reversal"
        if not reason:
            return None
        return PaperOrder(
            order_id=f"{reason}-{self.ordinal}-{book.symbol}",
            after_ordinal=self.ordinal,
            symbol=book.symbol,
            action="close",
            side=side,
            quantity=position.quantity,
            limit=limit,
            features={"exit_reason": reason},
        )

    def result(self) -> PaperResult:
        position = self.account.position
        return PaperResult(
            settings=self.settings,
            last_ordinal=self.ordinal,
            cash=self.account.cash,
            equity=self.account.equity,
            peak_equity=self.peak,
            open_quantity=position.quantity if position else ZERO,
            equity_observed=position is None or self._mark(position.symbol) is not None,
            stopped=self.stop_ordinal is not None,
            first_target_at=self.first_target_at,
            events=self.events,
        )


class ReplayGroup:
    """Advance market strategies with identical data windows over one stream."""

    def __init__(
        self, settings: Iterable[PaperSettings], *, run_type: type[PaperReplay] = PaperReplay
    ) -> None:
        self.runs = tuple(run_type(item) for item in settings)
        windows = {(r.settings.signal_window_ms, r.settings.max_quote_age_ms) for r in self.runs}
        if len(windows) != 1 or any(r.momentum is None for r in self.runs):
            raise ValueError("Group requires market strategies with identical data windows")

    def step(self, record: RecordedEvent) -> None:
        first = self.runs[0]
        event = record.event
        if isinstance(event, MarketUpdate) and event.kind == "orderbook":
            for run in self.runs:
                run._advance(record)
            first._update_book(event, self.runs)
        else:
            for run in self.runs:
                run.process(record)
        first._decide_group(record, self.runs)


def replay(
    records: Iterable[RecordedEvent], orders: Iterable[PaperOrder], settings: PaperSettings
) -> PaperResult:
    plan: dict[int, list[PaperOrder]] = defaultdict(list)
    order_hash = hashlib.sha256()
    for order in orders:
        plan[order.after_ordinal].append(order)
        order_hash.update(order.model_dump_json().encode() + b"\n")
    data_hash = hashlib.sha256()
    run = PaperReplay(settings)
    for record in records:
        data_hash.update(record.digest_bytes())
        run.process(record)
        run.decide(record)
        for order in plan.pop(record.ordinal, ()):
            run.submit(order)
    if plan:
        raise ValueError(f"Order plan refers to unavailable records: {sorted(plan)}")
    return run.result().model_copy(
        update={"archive_sha256": data_hash.hexdigest(), "orders_sha256": order_hash.hexdigest()}
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--strategy", choices=get_args(Strategy), default="scripted")
    parser.add_argument(
        "--orders", type=Path, help="JSON array of paper orders keyed by observation."
    )
    parser.add_argument(
        "--journal", type=Path, help="Save the completed run transactionally in SQLite."
    )
    parser.add_argument("--excel", type=Path, help="Export a workbook from the saved run.")
    args = parser.parse_args()
    if args.excel and not args.journal:
        parser.error("--excel requires --journal")
    archive = EventArchive(args.directory, max_bytes=1)
    orders = (
        TypeAdapter(list[PaperOrder]).validate_json(args.orders.read_bytes()) if args.orders else []
    )
    if orders and args.strategy != "scripted":
        parser.error("--orders requires the scripted strategy")
    result = replay(
        archive.records(), orders, PaperSettings(run_id=args.run_id, strategy=args.strategy)
    )
    if args.journal:
        from exec_backtest.paper_journal import PaperJournal, export_excel

        journal = PaperJournal(args.journal)
        journal.save(result)
        if args.excel:
            try:
                export_excel(journal.load(result.settings.run_id), args.excel)
            except PermissionError as exc:
                parser.exit(
                    1, f"Journal saved. Excel export could not replace the workbook: {exc}\n"
                )
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
