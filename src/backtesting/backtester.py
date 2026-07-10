"""Main event loop coordinating data, strategies, risk, execution and reports."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import pandas as pd

from src.backtesting.execution_simulator import ExecutionSimulator
from src.backtesting.metrics import PerformanceReport, annual_to_periodic_rate, calculate_performance
from src.backtesting.reporter import BacktestReporter
from src.config import AppConfig
from src.data.data_loader import DataLoader
from src.data.market_data_handler import MarketDataHandler
from src.events.events import FillEvent, MarketDataEvent, OrderEvent, OrderSide, SignalDirection, SignalEvent
from src.portfolio.portfolio import Portfolio
from src.portfolio_selection.signal_ranker import RankedSignal, SignalRanker
from src.risk.market_filter import MarketRiskFilter, MarketRiskState
from src.risk.risk_manager import RiskManager
from src.strategies.strategy_router import StrategyRouter
from src.backtesting.replacement_manager import PositionReplacementManager
from src.backtesting.execution_manager import ExecutionManager
from src.portfolio_selection.entry_validator import EntryValidator

logger = logging.getLogger(__name__)

class HistoryLoader(Protocol):
    def load_history(self, symbols: list[str], start_date: str, end_date: str, timeframe: str) -> dict[str, pd.DataFrame]: ...

class Backtester:
    """Coordinate data, signals, risk, execution, portfolio state and reports."""

    def __init__(self, config: AppConfig, data_loader: HistoryLoader | None = None, reports_dir: str | Path = "reports/backtest") -> None:
        self.config = config
        self.data_loader = data_loader or DataLoader()

        if not config.regime_detection.enabled:
            raise ValueError("Regime mode requires regime_detection.enabled=true.")
        
        self.strategy = StrategyRouter(config)
        self.portfolio = Portfolio(initial_cash=config.initial_cash)
        self.risk_manager = RiskManager(config.risk, config.asset_class_by_symbol, risk_group_by_symbol=config.risk_group_by_symbol)
        self.execution_simulator = ExecutionSimulator(config.execution)
        self.signal_ranker = SignalRanker(config.portfolio_selection)
        self.market_filter = MarketRiskFilter(config.market_filter, config.symbols)
        self.reports_dir = Path(reports_dir)
        self.market_prices: dict[str, float] = {}
        self.last_events_by_symbol: dict[str, MarketDataEvent] = {}
        self.pending_orders: list[OrderEvent] = []
        self.consecutive_data_errors = 0
        self.performance_start = pd.Timestamp(config.start_date)
        self.entry_validator = EntryValidator(config=self.config, portfolio=self.portfolio, market_filter=self.market_filter, risk_manager=self.risk_manager)
        self.replacement_manager = PositionReplacementManager(config=self.config, portfolio=self.portfolio, risk_manager=self.risk_manager, 
                                                              market_prices=self.market_prices, queue_order_callback=self.queue_order, last_events_by_symbol=self.last_events_by_symbol)
        self.execution_manager = ExecutionManager(config=self.config, portfolio=self.portfolio, market_filter=self.market_filter, risk_manager=self.risk_manager, 
                                                  replacement_manager=self.replacement_manager, strategy=self.strategy, queue_order_callback=self.queue_order)
        self._orders_created_during_execution: list[OrderEvent] = []
        self._market_state_at_day_start: MarketRiskState | None = None
        self._daily_open_by_symbol: dict[str, float] = {}
        self._benchmark_open_gap_risk_off = False
        self._benchmark_open_gap_details = ""

    def run(self) -> PerformanceReport:
        """Execute the configured event loop and write all reports."""
        logger.info("Backtest started")
        logger.info("Assets: %s", self.config.symbols)
        logger.info("Data period: %s to %s", self.config.data_start_date, self.config.end_date)
        logger.info("Performance/report period starts at: %s", self.config.start_date)
        logger.info("Timeframe: %s", self.config.default_timeframe)
        logger.info("Strategy: %s", self.config.selected_strategy_name)
        logger.info("Execution model: execute_signals_on=%s commission_pct=%.6f slippage_pct=%.6f spread_pct=%.6f", self.config.execution.execute_signals_on, 
                    self.config.execution.commission_pct, self.config.execution.slippage_pct, self.config.execution.spread_pct)
        data = self.data_loader.load_history(symbols=self.config.symbols, start_date=self.config.data_start_date, end_date=self.config.end_date, timeframe=self.config.default_timeframe)
        logger.info("Loaded usable assets: %s", sorted(data.keys()))
        missing_assets = sorted(set(self.config.symbols) - set(data.keys()))

        if missing_assets:
            logger.warning("Some configured assets had no usable data and were skipped: %s", missing_assets)

        self.ensure_data(data)
        market_data_handler = MarketDataHandler(data, self.config.default_timeframe)
        event_count = 0
        warmup_event_count = 0

        for timestamp, events in market_data_handler.stream_batches():
            if pd.Timestamp(timestamp) < self.performance_start:
                for event in events:
                    event_count += 1
                    warmup_event_count += 1
                    self.on_warmup_market_data(event)
            else:
                self.start_day(pd.Timestamp(timestamp).to_pydatetime(), events)
                daily_signals: list[tuple[SignalEvent, MarketDataEvent]] = []

                for event in events:
                    event_count += 1
                    signal = self.on_market_data(event)

                    if signal is not None:
                        daily_signals.append((signal, event))

                self.process_signals(pd.Timestamp(timestamp).to_pydatetime(), daily_signals)

            if self.risk_manager.kill_switch_active:
                logger.error("Backtest stopped early because kill switch is active: %s", self.risk_manager.kill_switch_reason)
                break

        self.reject_unfilled()
        self.close_positions()

        reporter = BacktestReporter(self.config, self.reports_dir, self.performance_start)
        equity = self.portfolio.equity_frame()
        trades = self.portfolio.trades_frame()

        if not trades.empty and "order_reason" in trades.columns:
            trades["is_forced_end_liquidation"] = trades["order_reason"].astype(str).eq("backtest_end_liquidation")
            
        rejected_frames = [self.risk_manager.rejected_orders_frame(), self.strategy.blocked_signals_frame()]
        rejected_frames = [frame for frame in rejected_frames if not frame.empty]
        rejected_orders = reporter.filter_period(pd.concat(rejected_frames, ignore_index=True)
                                                 if rejected_frames
                                                 else self.risk_manager.rejected_orders_frame())
        regime_history = reporter.filter_period(self.strategy.regime_history_frame())
        benchmark_curves, benchmark_results = reporter.benchmark_data(data)
        signal_decisions = reporter.filter_period(self.signal_ranker.decisions_frame())
        missed_opportunities = reporter.missed_opportunities_frame(data, signal_decisions)
        blocked_by_slot = reporter.blocked_by_slot_frame(self.replacement_manager.blocked_by_slot_records, data)
        replacement_decisions = reporter.replacement_decisions_frame(self.replacement_manager.decision_records, data)
        risk_cap_blocked = reporter.risk_cap_blocked_frame(self.replacement_manager.risk_cap_blocked_records, data)
        market_risk_history = reporter.filter_period(self.market_filter.history_frame())
        
        report = calculate_performance(equity_curve=equity, trades=trades, risk_free_rate=self.config.risk_free_rate, periods_per_year=self.config.periods_per_year,
                                       rejected_orders=rejected_orders, regime_history=regime_history, benchmark_results=benchmark_results)
        reporter.write_reports(report, equity, trades, rejected_orders, regime_history, benchmark_curves, benchmark_results, signal_decisions, 
                               missed_opportunities, market_risk_history, blocked_by_slot, replacement_decisions, risk_cap_blocked)
        logger.info("Backtest finished after %s market data events (%s warmup events)", event_count, warmup_event_count)
        logger.info("Final metrics: %s", report.as_dict())
        return report

    def ensure_data(self, data: dict[str, pd.DataFrame]) -> None:
        has_report_data = any(not frame.empty and (pd.to_datetime(frame.index) >= self.performance_start).any() for frame in data.values())

        if has_report_data:
            return
        
        first_dates = [pd.Timestamp(frame.index.min()) for frame in data.values() if not frame.empty]

        if not first_dates:
            return
        
        fallback_start = min(first_dates)
        logger.warning("No loaded candles are at or after configured start_date=%s. Using first available data timestamp %s as report start. "
                       "This is mainly useful for deterministic test fixtures; real research configs should align dates explicitly.",
                       self.config.start_date, fallback_start)
        self.performance_start = fallback_start

    def start_day(self, timestamp, events: list[MarketDataEvent]) -> None:
        """Capture information available before the current session closes."""
        self._market_state_at_day_start = self.market_filter.state()
        self._daily_open_by_symbol = {event.symbol: float(event.open) for event in events}
        self._benchmark_open_gap_risk_off = False
        self._benchmark_open_gap_details = ""

        if not self.config.execution_safety.cancel_pending_buys_if_benchmark_open_gap_down:
            return
        
        gap_details: list[str] = []
        
        for symbol in self.config.execution_safety.benchmark_open_gap_symbols:
            open_price = self._daily_open_by_symbol.get(symbol)
            previous_close = self.market_prices.get(symbol)
        
            if open_price is None or previous_close is None or previous_close <= 0:
                continue

            gap = open_price / previous_close - 1.0

            if gap <= self.config.execution_safety.benchmark_open_gap_threshold_pct:
                gap_details.append(f"{symbol}:{gap:.4f}")

        if gap_details:
            self._benchmark_open_gap_risk_off = True
            self._benchmark_open_gap_details = ",".join(gap_details)
            logger.info("Execution safety open-gap risk-off active: timestamp=%s details=%s", timestamp, self._benchmark_open_gap_details)

    def on_warmup_market_data(self, event: MarketDataEvent) -> None:
        if not event.has_valid_ohlcv(min_price=self.config.risk.min_price):
            logger.debug("Skipping invalid warmup market data: symbol=%s timestamp=%s", event.symbol, event.timestamp)
            return
        
        self.market_prices[event.symbol] = event.close
        self.last_events_by_symbol[event.symbol] = event
        self.market_filter.on_market_data(event)
        self.strategy.on_market_data(event, self.portfolio, self.market_filter.state())

    def on_market_data(self, event: MarketDataEvent) -> SignalEvent | None:
        self.last_events_by_symbol[event.symbol] = event

        if not event.has_valid_ohlcv(min_price=self.config.risk.min_price):
            self.consecutive_data_errors += 1
            logger.warning("Skipping invalid market data event: symbol=%s timestamp=%s consecutive_data_errors=%s", event.symbol, event.timestamp, self.consecutive_data_errors)

            if self.consecutive_data_errors >= self.config.risk.max_consecutive_data_errors:
                self.risk_manager.activate_kill_switch("max_consecutive_data_errors_exceeded", event.timestamp)

            return None
        
        self.consecutive_data_errors = 0
        self.risk_manager.on_market_data(event)
        self.execute_pending(event)
        self.market_prices[event.symbol] = event.close
        self.market_filter.on_market_data(event)
        portfolio_update = self.portfolio.update_equity_curve(event.timestamp, self.market_prices)
        self.risk_manager.update_risk_state(event.timestamp, portfolio_update.equity)
        signal = self.strategy.on_market_data(event, self.portfolio, self.market_filter.state())
        self.execution_manager.update_trailing_stop(event)
        stop_order = self.risk_manager.create_stop_exit(event, self.portfolio)
        self.queue_order(stop_order)

        if signal is not None:
            logger.info("Signal generated: strategy=%s symbol=%s direction=%s reason=%s timestamp=%s", signal.strategy_name, 
                        signal.symbol, signal.direction.value, signal.reason, signal.timestamp)
            
        return signal

    def process_signals(self, timestamp: object, signals: list[tuple[SignalEvent, MarketDataEvent]]) -> None:
        """Rank same-day signals before allocating limited portfolio slots."""
        self.execution_manager.derisk_positions(pd.Timestamp(timestamp).to_pydatetime(), self.market_prices, self.last_events_by_symbol)
        
        if not signals:
            return

        for signal, event in signals:
            if signal.direction != SignalDirection.EXIT:
                continue

            order = self.risk_manager.evaluate_signal(signal, self.portfolio, event, self.market_prices)
            self.queue_order(order)

        entries = [(signal, event) for signal, event in signals if signal.direction == SignalDirection.LONG]

        if not entries:
            return

        if not self.config.portfolio_selection.enabled:
            for signal, event in entries:
                order = self.risk_manager.evaluate_signal(signal, self.portfolio, event, self.market_prices)
                self.queue_order(order)

            return

        entries = [(self.entry_validator.add_context(signal, self.market_prices), event) for signal, event in entries]
        ranked = self.signal_ranker.rank(pd.Timestamp(timestamp).to_pydatetime(), [signal for signal, _ in entries])
        event_by_signal_id = {signal.signal_id: event for signal, event in entries}
        market_state = self.market_filter.state()
        effective_max_positions = self.entry_validator.position_limit(market_state.state)
        available_slots = max(0, effective_max_positions - len(self.portfolio.positions) - sum(1 for pending in self.pending_orders if pending.side == OrderSide.BUY))

        if self.config.market_filter.enabled and market_state.state == "RISK_OFF":
            risk_off_slots = max(0, self.config.market_filter.risk_off_max_positions - len(self.portfolio.positions) - sum(1 for pending in self.pending_orders if pending.side == OrderSide.BUY))
            available_slots = min(available_slots, risk_off_slots)

        max_entries = self.entry_validator.entry_limit(market_state.state)
        max_entries = min(max_entries, available_slots)
        cadence_block_reason = self.entry_validator.cadence_block(pd.Timestamp(timestamp).to_pydatetime(), market_state.state)

        if cadence_block_reason is not None:
            max_entries = 0

        accepted_entries = 0

        for ranked_signal in ranked:
            signal = self.entry_validator.add_rank(ranked_signal.signal, ranked_signal.score, ranked_signal.rank)
            event = event_by_signal_id[signal.signal_id]

            if ranked_signal.score < self.config.portfolio_selection.min_entry_score:
                self.reject_ranked_entry(signal, event, ranked_signal, "entry_score_below_min_entry_score", "portfolio_selection.min_entry_score")
                continue

            entry_score_block = self.entry_validator.score_block(signal, ranked_signal.score)

            if entry_score_block is not None:
                self.reject_ranked_entry(signal, event, ranked_signal, entry_score_block, "portfolio_selection.score_thresholds")
                continue

            if cadence_block_reason is not None:
                self.reject_ranked_entry(signal, event, ranked_signal, cadence_block_reason, "portfolio_selection.entry_cadence_by_market_state")
                continue

            market_block_reason = self.entry_validator.market_block(signal)

            if market_block_reason is not None:
                self.reject_ranked_entry(signal, event, ranked_signal, market_block_reason, "market_filter")
                continue

            if accepted_entries >= max_entries:
                reason = "entry_not_selected_no_position_slot" if available_slots <= 0 else "entry_not_selected_daily_entry_limit"

                if available_slots <= 0:
                    replacement_queued = self.replacement_manager.queue_replacement(candidate=signal, event=event, score=ranked_signal.score, rank=ranked_signal.rank)
                    self.replacement_manager.record_slot_block(signal, event, ranked_signal.score, ranked_signal.rank, replacement_queued, reason)

                    if replacement_queued:
                        reason = "position_replacement_exit_queued_wait_for_next_signal"

                self.reject_ranked_entry(signal, event, ranked_signal, reason, "portfolio_selection.max_new_entries_per_day_or_max_positions")
                continue

            order = self.risk_manager.evaluate_signal(signal, self.portfolio, event, self.market_prices)
            queued = self.queue_order(order)

            if queued:
                accepted_entries += 1
                self.entry_validator.record_entry_period(pd.Timestamp(timestamp).to_pydatetime(), market_state.state)
                self.signal_ranker.record_decision(signal, event.timestamp, ranked_signal.score, ranked_signal.rank, True, "selected_and_queued")
            else:
                latest_reason = self.rejection_reason(signal.symbol)
                decision_reason = latest_reason or "risk_or_queue_rejected"

                if latest_reason and "max_positions" in latest_reason:
                    replacement_queued = self.replacement_manager.queue_replacement(candidate=signal, event=event, score=ranked_signal.score, rank=ranked_signal.rank, replacement_type="slot")
                    self.replacement_manager.record_slot_block(signal, event, ranked_signal.score, ranked_signal.rank, replacement_queued)

                    if replacement_queued:
                        decision_reason = "position_replacement_reserved_after_max_positions"
                elif latest_reason == "max_risk_group_pct_exceeded":
                    group = self.replacement_manager.rejected_risk_group(signal.symbol)
                    replacement_queued = False

                    if group:
                        replacement_queued = self.replacement_manager.queue_replacement(candidate=signal, event=event, score=ranked_signal.score, rank=ranked_signal.rank, same_risk_group=group, replacement_type="risk_group")

                    self.replacement_manager.record_risk_block(signal, event, ranked_signal.score, ranked_signal.rank, group, replacement_queued)

                    if replacement_queued:
                        decision_reason = "same_risk_group_replacement_reserved_after_risk_cap"

                self.signal_ranker.record_decision(signal, event.timestamp, ranked_signal.score, ranked_signal.rank, False, decision_reason)

    def reject_ranked_entry(self, signal: SignalEvent, event: MarketDataEvent, ranked_signal, reason: str, risk_limit: str) -> None:
        self.signal_ranker.record_decision(signal, event.timestamp, ranked_signal.score, ranked_signal.rank, False, reason)
        self.risk_manager.record_rejection(timestamp=signal.timestamp, symbol=signal.symbol, side="BUY", reason=reason, signal_type="RANKING_LONG", requested_quantity=None, relevant_risk_limit=risk_limit)

    def rejection_reason(self, symbol: str) -> str | None:
        if not self.risk_manager.rejections:
            return None
        
        latest = self.risk_manager.rejections[-1]

        if latest.symbol != symbol:
            return None
        
        return latest.reason

    def execute_pending(self, event: MarketDataEvent) -> None:
        """Execute queued orders against the matching symbol's next candle."""
        remaining_orders: list[OrderEvent] = []

        for order in self.pending_orders:
            if order.symbol != event.symbol:
                remaining_orders.append(order)
                continue

            if event.timestamp <= order.timestamp:
                remaining_orders.append(order)
                continue

            cancel_reason = self.execution_manager.buy_cancel_reason(order, event, self._market_state_at_day_start, self._benchmark_open_gap_risk_off, self._benchmark_open_gap_details)

            if cancel_reason is not None:
                self.risk_manager.record_rejection(timestamp=event.timestamp, symbol=order.symbol, side=order.side.value, reason=cancel_reason, 
                                                   signal_type="ORDER", requested_quantity=order.quantity, relevant_risk_limit="execution_safety")
                self.replacement_manager.cancel_pending_buy(order, cancel_reason)
                logger.info("Pending BUY cancelled before fill: symbol=%s qty=%s timestamp=%s reason=%s", order.symbol, order.quantity, event.timestamp, cancel_reason)
                continue

            fill = self.execution_simulator.execute(order, event)

            if fill is None:
                self.risk_manager.record_rejection(timestamp=event.timestamp, symbol=order.symbol, side=order.side.value, reason="execution_simulator_returned_no_fill",
                                                   signal_type="ORDER", requested_quantity=order.quantity, relevant_risk_limit="valid_next_candle_price")
                continue

            processed = self.portfolio.process_fill(fill)

            if processed:
                enriched_fill = self.enrich_fill(fill)
                self.risk_manager.on_fill(enriched_fill)
                self.strategy.on_fill(enriched_fill)

                if fill.side == OrderSide.SELL and fill.metadata.get("replacement_order"):
                    queued, order = self.replacement_manager.queue_reserved_buy(fill.symbol, fill.timestamp, self.rejection_reason)

                    if queued and order and self.pending_orders and self.pending_orders[-1] is order:
                        self.pending_orders.pop()
                        self._orders_created_during_execution.append(order)

            if not processed:
                self.risk_manager.record_rejection(timestamp=event.timestamp, symbol=order.symbol, side=order.side.value, reason="portfolio_rejected_fill",
                                                   signal_type="FILL", requested_quantity=order.quantity, relevant_risk_limit="cash_or_position_state")
                logger.warning("Fill was simulated but not processed by portfolio: symbol=%s side=%s qty=%s", fill.symbol, fill.side.value, fill.quantity)

        self.pending_orders = remaining_orders + self._orders_created_during_execution
        self._orders_created_during_execution = []

    def queue_order(self, order: OrderEvent | None) -> bool:
        """Queue a valid order while preventing duplicates and slot overflow."""
        if order is None:
            return False

        duplicate = any(pending.symbol == order.symbol and pending.side == order.side for pending in self.pending_orders)

        if duplicate:
            self.risk_manager.record_rejection(timestamp=order.timestamp, symbol=order.symbol, side=order.side.value,
                                               reason="duplicate_pending_order", signal_type="ORDER", requested_quantity=order.quantity)
            return False

        if order.side == OrderSide.BUY:
            pending_buys = sum(1 for pending in self.pending_orders if pending.side == OrderSide.BUY)
            market_state = str(order.metadata.get("market_risk_state", self.market_filter.state().state))
            max_positions = self.entry_validator.position_limit(market_state)
            effective_positions = len(self.portfolio.positions) + pending_buys

            if not order.metadata.get("replacement_order") and effective_positions >= max_positions:
                self.risk_manager.record_rejection(timestamp=order.timestamp, symbol=order.symbol, side=order.side.value, reason="max_positions_reached_including_pending",
                                                   signal_type="ORDER", requested_quantity=order.quantity, relevant_risk_limit="max_positions")
                return False

        self.pending_orders.append(order)
        logger.info("Order queued for next candle: side=%s symbol=%s qty=%s signal_timestamp=%s reason=%s",
                    order.side.value, order.symbol, order.quantity, order.timestamp, order.reason)
        return True

    def enrich_fill(self, fill: FillEvent) -> FillEvent:
        if not self.portfolio.trades:
            return fill
        
        latest = self.portfolio.trades[-1]

        if latest.asset != fill.symbol or latest.side != fill.side.value:
            return fill
        
        metadata = dict(fill.metadata)
        metadata["realized_pnl"] = latest.realized_pnl
        metadata["trade_return"] = latest.trade_return
        return replace(fill, metadata=metadata)
    
    def reject_unfilled(self) -> None:
        if not self.pending_orders:
            return
        
        logger.warning("Backtest ended with %s unfilled pending orders. Usually this means no next candle was available.", len(self.pending_orders))
        
        for order in self.pending_orders:
            logger.warning("Unfilled order: symbol=%s side=%s qty=%s signal_timestamp=%s reason=%s",
                           order.symbol, order.side.value, order.quantity, order.timestamp, order.reason)
            self.risk_manager.record_rejection(timestamp=order.timestamp, symbol=order.symbol, side=order.side.value, reason="no_next_candle_available_for_fill",
                                               signal_type="ORDER", requested_quantity=order.quantity, relevant_risk_limit="execute_signals_on_next_open")
            
        self.pending_orders = []

    def close_positions(self) -> None:
        if not self.config.backtest.close_open_positions_on_end:
            return
        
        if not self.portfolio.positions:
            return
        
        logger.info("Closing %s open positions at backtest end for trade-level analysis", len(self.portfolio.positions))

        for symbol, position in list(self.portfolio.positions.items()):
            market_event = self.last_events_by_symbol.get(symbol)
            
            if market_event is None or not market_event.has_valid_ohlcv(min_price=self.config.risk.min_price):
                self.risk_manager.record_rejection(timestamp=pd.Timestamp(self.config.end_date).to_pydatetime(), symbol=symbol, side=OrderSide.SELL.value,
                                                   reason="cannot_close_open_position_at_end_missing_valid_market_data", signal_type="END_LIQUIDATION", requested_quantity=position.quantity, relevant_risk_limit="valid_end_price")
                continue

            regime_metadata = self.regime_metadata(symbol)
            order = OrderEvent(timestamp=market_event.timestamp, symbol=symbol, side=OrderSide.SELL, quantity=position.quantity, reason="backtest_end_liquidation", signal_id=position.entry_signal_id,
                metadata={"signal_timestamp": market_event.timestamp.isoformat(), "strategy_name": position.strategy_name, "signal_reason": "backtest_end_liquidation", 
                          "exit_reason": "backtest_end_liquidation", "entry_regime": position.entry_regime or "", "entry_regime_confidence": position.entry_regime_confidence, **regime_metadata})
            
            if self.config.backtest.end_liquidation_price == "last_close":
                fill = self.execution_simulator.execute_at_price(order, market_event.timestamp, market_event.close)
            else:
                fill = self.execution_simulator.execute(order, market_event)

            if fill is None or not self.portfolio.process_fill(fill):
                self.risk_manager.record_rejection(timestamp=market_event.timestamp, symbol=symbol, side=OrderSide.SELL.value, reason="backtest_end_liquidation_failed", 
                                                   signal_type="END_LIQUIDATION", requested_quantity=position.quantity, relevant_risk_limit="portfolio_or_execution")
                continue

            enriched_fill = self.enrich_fill(fill)
            self.risk_manager.on_fill(enriched_fill)
            self.strategy.on_fill(enriched_fill)
            logger.info("Open position closed at backtest end: symbol=%s qty=%s", symbol, position.quantity)

        if self.last_events_by_symbol:
            last_timestamp = max(event.timestamp for event in self.last_events_by_symbol.values())
            self.portfolio.update_equity_curve(last_timestamp, self.market_prices)

    def regime_metadata(self, symbol: str) -> dict[str, object]:
        regime_event = self.strategy.latest_regime_event(symbol)

        if regime_event is None:
            return {}
        
        return {"exit_regime": regime_event.regime.value, "exit_regime_confidence": regime_event.confidence, "regime_exit_reason": "backtest_end_liquidation", "current_regime": regime_event.regime.value}