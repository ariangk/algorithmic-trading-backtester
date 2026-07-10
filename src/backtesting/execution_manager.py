"""Execution-side controls for trailing stops, de-risking and order cancellation."""

from __future__ import annotations

import logging
from typing import Callable

import pandas as pd

from src.config import AppConfig
from src.events.events import MarketDataEvent, OrderEvent, OrderSide, SignalDirection, SignalEvent
from src.portfolio.portfolio import Portfolio
from src.risk.market_filter import MarketRiskFilter, MarketRiskState
from src.risk.risk_manager import RiskManager
from src.backtesting.replacement_manager import PositionReplacementManager

logger = logging.getLogger(__name__)

class ExecutionManager:
    """Handles execution-specific logic such as trailing stops, gap risk, and crash derisking."""
    def __init__(self, config: AppConfig, portfolio: Portfolio, market_filter: MarketRiskFilter, risk_manager: RiskManager,
                 replacement_manager: PositionReplacementManager, strategy, queue_order_callback: Callable[[OrderEvent], bool]) -> None:
        self.config = config
        self.portfolio = portfolio
        self.market_filter = market_filter
        self.risk_manager = risk_manager
        self.replacement_manager = replacement_manager
        self.strategy = strategy
        self.queue_order_callback = queue_order_callback

    def update_trailing_stop(self, event: MarketDataEvent) -> None:
        """Raise an active trend position's ATR stop without loosening it."""
        if not self.config.strategy.use_atr_trailing_stop:
            return
        
        position = self.portfolio.get_position(event.symbol)

        if position is None or position.strategy_name != self.config.strategy.name:
            return
        
        atr = self.trend_atr(event.symbol)

        if atr is None or atr <= 0:
            return
        
        activation_atr = self.config.strategy.trailing_stop_activation_profit_atr
        profit_atr = (event.close - position.average_price) / atr

        if activation_atr > 0 and profit_atr < activation_atr:
            return
        
        trailing_multiplier = self.config.strategy.atr_trailing_stop_multiplier

        if(self.config.strategy.use_two_stage_trailing_stop and profit_atr >= self.config.strategy.trailing_stop_tighten_profit_atr):
            trailing_multiplier = self.config.strategy.atr_trailing_stop_multiplier_tight

        new_stop = max(0.0, event.close - trailing_multiplier * atr)
        self.portfolio.update_stop_price(event.symbol, new_stop, reason="atr_trailing_stop")

    def trend_atr(self, symbol: str) -> float | None:
        trend = getattr(self.strategy, "trend_strategy", None) or self.strategy
        latest_atr = getattr(trend, "latest_atr", None)

        if callable(latest_atr):
            return latest_atr(symbol)
        
        return None

    def derisk_positions(self, timestamp, market_prices: dict[str, float], last_events_by_symbol: dict[str, MarketDataEvent]) -> None:
        """Reduce the weakest equity position after sustained risk-off signals."""
        pass

    def buy_cancel_reason(self, order: OrderEvent, event: MarketDataEvent, market_state_at_day_start: MarketRiskState | None, benchmark_open_gap_risk_off: bool, benchmark_open_gap_details: str) -> str | None:
        """Explain why an overnight buy should be cancelled before execution."""
        if order.side != OrderSide.BUY:
            return None
        
        group = self.config.risk_group_by_symbol.get(order.symbol, "unknown")

        if group in set(self.config.execution_safety.allow_risk_off_buy_groups):
            return None
        
        start_state = market_state_at_day_start or self.market_filter.state()

        if(self.config.execution_safety.cancel_pending_buys_if_prior_market_state_risk_off and start_state.state == "RISK_OFF"):
            return "pending_buy_cancelled_start_day_risk_off"
        
        if benchmark_open_gap_risk_off:
            return f"pending_buy_cancelled_benchmark_open_gap_down:{benchmark_open_gap_details}"
        
        return None
