"""Position sizing, portfolio limits, stop exits and rejection tracking."""

from __future__ import annotations

import logging
import math
from datetime import date, datetime

import pandas as pd

from src.config import RiskConfig
from src.events.events import (FillEvent, MarketDataEvent, OrderEvent, OrderSide, RejectedOrderEvent, SignalDirection, SignalEvent)
from src.portfolio.portfolio import Portfolio

logger = logging.getLogger(__name__)

class RiskManager:
    """Convert signals into risk-checked orders and record rejections."""

    def __init__(self, config: RiskConfig, asset_class_by_symbol: dict[str, str], risk_group_by_symbol: dict[str, str] | None = None) -> None:
        self.config = config
        self.asset_class_by_symbol = asset_class_by_symbol
        self.risk_group_by_symbol = risk_group_by_symbol or dict(asset_class_by_symbol)
        self.peak_equity: float | None = None
        self.current_day: date | None = None
        self.day_start_equity: float | None = None
        self.kill_switch_active = False
        self.kill_switch_reason: str | None = None
        self.daily_loss_limit_active = False
        self.rejections: list[RejectedOrderEvent] = []
        self._last_total_drawdown_warning: float | None = None
        self.stop_loss_cooldown_remaining: dict[str, int] = {}



    def update_risk_state(self, timestamp: datetime, equity: float) -> None:
        """Track peak equity and activate daily or total loss protection."""
        if not math.isfinite(equity) or equity <= 0:
            self.activate_kill_switch("invalid_or_non_positive_equity", timestamp)
            return

        if self.peak_equity is None:
            self.peak_equity = equity

        self.peak_equity = max(self.peak_equity, equity)
        event_day = timestamp.date()

        if self.current_day != event_day:
            self.current_day = event_day
            self.day_start_equity = equity
            self.daily_loss_limit_active = False

        total_drawdown = self.current_total_drawdown(equity)
        daily_loss = 0.0

        if self.day_start_equity and self.day_start_equity > 0:
            daily_loss = (self.day_start_equity - equity) / self.day_start_equity

        if total_drawdown >= self.config.max_total_drawdown_pct:
            self.activate_kill_switch(f"max_total_drawdown_pct_exceeded:{total_drawdown:.6f}>={self.config.max_total_drawdown_pct:.6f}", timestamp)
        elif (self._last_total_drawdown_warning is None or abs(total_drawdown - self._last_total_drawdown_warning) > 0.05):
            self._last_total_drawdown_warning = total_drawdown
            logger.debug("Current total drawdown: %.4f", total_drawdown)

        if daily_loss >= self.config.max_daily_loss_pct:
            self.daily_loss_limit_active = True
            logger.warning("Daily loss limit active: %.2f%% >= %.2f%%. New entries are blocked for the day.", daily_loss * 100, self.config.max_daily_loss_pct * 100)

    def current_total_drawdown(self, equity: float) -> float:
        if self.peak_equity is None or self.peak_equity <= 0:
            return 0.0
        
        return max(0.0, (self.peak_equity - equity) / self.peak_equity)

    def activate_kill_switch(self, reason: str, timestamp: datetime | None = None) -> None:
        if not self.kill_switch_active:
            logger.error("Kill switch activated: reason=%s timestamp=%s", reason, timestamp)

        self.kill_switch_active = True
        self.kill_switch_reason = reason

    def on_market_data(self, event: MarketDataEvent) -> None:
        remaining = self.stop_loss_cooldown_remaining.get(event.symbol, 0)

        if remaining > 0:
            self.stop_loss_cooldown_remaining[event.symbol] = remaining - 1

    def on_fill(self, fill: FillEvent) -> None:
        if fill.side != OrderSide.SELL:
            return
        
        exit_reason = str(fill.metadata.get("exit_reason", fill.reason))

        if "risk_stop_exit" not in exit_reason:
            return
        
        realized_pnl = metadata_float(fill.metadata.get("realized_pnl"))
        trade_return = metadata_float(fill.metadata.get("trade_return"))
        is_unknown_pnl = realized_pnl is None and trade_return is None
        is_losing_stop = is_unknown_pnl or (realized_pnl is not None and realized_pnl < 0) or (trade_return is not None and trade_return < 0)
        bars = self.config.stop_loss_cooldown_bars if is_losing_stop else 0
        bars = int(getattr(self.config, "cooldown_after_losing_stop_bars", bars)) if is_losing_stop else int(getattr(self.config, "cooldown_after_profitable_stop_bars", 0))

        if bars > 0:
            self.stop_loss_cooldown_remaining[fill.symbol] = bars
            logger.info("Stop cooldown activated: symbol=%s bars=%s exit_reason=%s realized_pnl=%s trade_return=%s", fill.symbol, bars, exit_reason, realized_pnl, trade_return)

    def evaluate_signal(self, signal: SignalEvent, portfolio: Portfolio, market_event: MarketDataEvent, market_prices: dict[str, float]) -> OrderEvent | None:
        """Return an order when the signal passes every risk constraint."""
        logger.info("Signal received: strategy=%s symbol=%s direction=%s reason=%s timestamp=%s",
                    signal.strategy_name, signal.symbol, signal.direction.value, signal.reason, signal.timestamp)

        if not market_event.has_valid_ohlcv(min_price=self.config.min_price):
            return self.reject(signal, "invalid_market_data", "min_price")

        if signal.direction == SignalDirection.EXIT:
            return self.exit_order(signal, portfolio)

        if signal.direction == SignalDirection.LONG:
            return self.entry_order(signal, portfolio, market_event, market_prices)

        return self.reject(signal, f"unknown_signal_direction:{signal.direction}")

    def create_stop_exit(self, event: MarketDataEvent, portfolio: Portfolio) -> OrderEvent | None:
        position = portfolio.get_position(event.symbol)

        if position is None or position.stop_price is None:
            return None
        
        if not event.has_valid_ohlcv(min_price=self.config.min_price):
            logger.warning("Stop check skipped: invalid_market_data symbol=%s", event.symbol)
            return None

        if event.close <= position.stop_price:
            order = OrderEvent(timestamp=event.timestamp, symbol=event.symbol, side=OrderSide.SELL, quantity=position.quantity,
                               reason=f"risk_exit: close <= stop_price ({event.close:.2f} <= {position.stop_price:.2f})",
                               metadata={"signal_timestamp": event.timestamp.isoformat(), "risk_exit": True, "strategy_name": position.strategy_name, "signal_reason": "risk_stop_exit", "exit_reason": "risk_stop_exit"})
            logger.info("Stop exit accepted: symbol=%s qty=%s", order.symbol, order.quantity)
            return order
        
        return None

    def rejected_orders_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "asset", "side", "reason", "signal_type", "requested_quantity", "relevant_risk_limit"]

        if not self.rejections:
            return pd.DataFrame(columns=columns)
        
        rows = [{"timestamp": rejection.timestamp, "asset": rejection.symbol, "side": rejection.side, "reason": rejection.reason, "signal_type": rejection.signal_type, 
                 "requested_quantity": rejection.requested_quantity, "relevant_risk_limit": rejection.relevant_risk_limit} for rejection in self.rejections]
        return pd.DataFrame(rows, columns=columns)

    def record_rejection(self, timestamp: datetime, symbol: str, side: str, reason: str, signal_type: str = "ORDER", requested_quantity: int | None = None, relevant_risk_limit: str | None = None) -> None:
        """Store a rejected order for diagnostics and performance reports."""
        rejection = RejectedOrderEvent(timestamp=timestamp, symbol=symbol, side=side, reason=reason, signal_type=signal_type, requested_quantity=requested_quantity, relevant_risk_limit=relevant_risk_limit)
        self.rejections.append(rejection)
        logger.warning("Order rejected: symbol=%s side=%s reason=%s signal_type=%s requested_quantity=%s relevant_limit=%s", symbol, side, reason, signal_type, requested_quantity, relevant_risk_limit)

    def entry_order(self, signal: SignalEvent, portfolio: Portfolio, market_event: MarketDataEvent, market_prices: dict[str, float]) -> OrderEvent | None:
        if self.kill_switch_active:
            return self.reject(signal, f"kill_switch_active:{self.kill_switch_reason}", "kill_switch_enabled")
        
        if self.daily_loss_limit_active:
            return self.reject(signal, "daily_loss_limit_active", "max_daily_loss_pct")
        
        cooldown = self.stop_loss_cooldown_remaining.get(signal.symbol, 0)
        
        if cooldown > 0:
            return self.reject(signal, f"stop_loss_cooldown_active:{cooldown}_bars_remaining", "cooldown_after_stop_loss_bars")
        
        current_equity = portfolio.total_equity(market_prices)
        current_drawdown = self.current_total_drawdown(current_equity) if current_equity > 0 else 0.0
        
        if self.config.use_drawdown_derisking and current_drawdown >= self.config.stop_new_entries_at_drawdown_pct:
            return self.reject(signal, f"drawdown_control_stop_new_entries:{current_drawdown:.6f}", "stop_new_entries_at_drawdown_pct")

        if portfolio.has_position(signal.symbol):
            return self.reject(signal, "position_already_exists")
        
        market_state = str(signal.metadata.get("market_risk_state", "UNKNOWN"))
        max_positions = self.position_limit(market_state)

        if len(portfolio.positions) >= max_positions:
            return self.reject(signal, "max_positions_reached", f"max_positions:{market_state}:{max_positions}")
        
        if (signal.suggested_stop_price is None or not math.isfinite(signal.suggested_stop_price) or signal.suggested_stop_price <= 0):
            return self.reject(signal, "missing_or_invalid_stop_price")

        price = market_event.close
        
        if not self.is_valid_price(price):
            return self.reject(signal, "invalid_price", "min_price")
        
        if price <= signal.suggested_stop_price:
            return self.reject(signal, "stop_price_not_below_entry_price")

        volatility = signal.metadata.get("annualized_volatility")
        
        if volatility is not None:
            vol_value = float(volatility)
        
            if math.isfinite(vol_value) and vol_value > self.config.max_volatility_pct:
                return self.reject(signal, "max_volatility_pct_exceeded", "max_volatility_pct")

        equity = portfolio.total_equity(market_prices)
        
        if equity <= 0:
            return self.reject(signal, "non_positive_portfolio_equity")

        drawdown_multiplier = 1.0
        current_drawdown = self.current_total_drawdown(equity)
        
        if self.config.use_drawdown_derisking and current_drawdown >= self.config.reduce_position_size_at_drawdown_pct:
            drawdown_multiplier = self.config.position_size_multiplier_when_reduced

        max_position_pct = self.config.max_position_size_pct
        
        if self.config.use_volatility_targeting:
            vol_for_target = metadata_float(signal.metadata.get("annualized_volatility"))
        
            if vol_for_target is not None and vol_for_target > 0:
                target_vol = self.target_volatility(market_state)
                volatility_target_pct = target_vol / vol_for_target
                max_position_pct = min(self.config.max_position_size_pct, max(self.config.min_position_size_pct, volatility_target_pct))

        score_multiplier = metadata_float(signal.metadata.get("score_position_multiplier"))

        if score_multiplier is None:
            score_multiplier = 1.0

        score_multiplier = max(0.0, min(1.0, score_multiplier))
        max_position_value = equity * max_position_pct * drawdown_multiplier * score_multiplier
        risk_per_trade_pct = self.trade_risk(signal)
        risk_amount = equity * risk_per_trade_pct * drawdown_multiplier * score_multiplier
        stop_distance = price - signal.suggested_stop_price
        risk_based_quantity = int(risk_amount // stop_distance)
        allocation_based_quantity = int(max_position_value // price)
        estimated_cost_per_share = price * (1.0 + self.config.max_spread_pct / 2.0)
        cash_based_quantity = int((portfolio.cash * 0.98) // estimated_cost_per_share)
        quantity = min(risk_based_quantity, allocation_based_quantity, cash_based_quantity)

        if quantity <= 0:
            return self.reject(signal, "calculated_quantity_is_zero_or_cash_insufficient", "cash/max_risk_per_trade_pct")

        estimated_notional = quantity * price

        if estimated_notional > portfolio.cash * 1.01:
            return self.reject(signal, "insufficient_cash", "allow_leverage")

        asset_class_exposure = self.class_exposure(signal.symbol, estimated_notional, portfolio, market_prices)

        if asset_class_exposure > self.config.max_asset_class_pct:
            return self.reject(signal, "max_asset_class_pct_exceeded", "max_asset_class_pct")

        exposure_violation = self.exposure_violation(signal.symbol, estimated_notional, portfolio, market_prices, market_state)

        if exposure_violation is not None:
            group, exposure, limit = exposure_violation
            return self.reject(signal, "max_risk_group_pct_exceeded", f"max_risk_group_pct:{group}:{exposure:.6f}>{limit:.6f}")

        order = OrderEvent(timestamp=signal.timestamp, symbol=signal.symbol, side=OrderSide.BUY, quantity=quantity, reason=signal.reason, suggested_stop_price=signal.suggested_stop_price, signal_id=signal.signal_id,
                           metadata={**signal.metadata, "signal_timestamp": signal.timestamp.isoformat(), "strategy_name": signal.strategy_name, "signal_reason": signal.reason, "signal_id": signal.signal_id,
                                     "drawdown_multiplier": drawdown_multiplier, "effective_max_position_size_pct": max_position_pct, "portfolio_drawdown": current_drawdown, "score_position_multiplier": score_multiplier, "effective_max_risk_per_trade_pct": risk_per_trade_pct})
        logger.info("Order accepted: side=BUY symbol=%s qty=%s price=%.4f max_position_value=%.2f risk_amount=%.2f", order.symbol, order.quantity, price, max_position_value, risk_amount)
        return order

    def exit_order(self, signal: SignalEvent, portfolio: Portfolio) -> OrderEvent | None:
        position = portfolio.get_position(signal.symbol)

        if position is None or position.quantity <= 0:
            return self.reject(signal, "exit_signal_without_position")
        
        order = OrderEvent(timestamp=signal.timestamp, symbol=signal.symbol, side=OrderSide.SELL, quantity=position.quantity, reason=signal.reason, signal_id=signal.signal_id,
                           metadata={**signal.metadata, "signal_timestamp": signal.timestamp.isoformat(), "strategy_name": signal.strategy_name, "signal_reason": signal.reason, "signal_id": signal.signal_id})
        logger.info("Order accepted: side=SELL symbol=%s qty=%s", order.symbol, order.quantity)
        return order

    def class_exposure(self, symbol: str, new_order_value: float, portfolio: Portfolio, market_prices: dict[str, float]) -> float:
        target_class = self.asset_class_by_symbol.get(symbol, "unknown")
        equity = portfolio.total_equity(market_prices)

        if equity <= 0:
            return 1.0

        current_value = 0.0
        
        for pos_symbol, position in portfolio.positions.items():
            if self.asset_class_by_symbol.get(pos_symbol, "unknown") != target_class:
                continue
        
            price = market_prices.get(pos_symbol, position.average_price)
            current_value += position.quantity * price

        return (current_value + new_order_value) / equity

    def reject(self, signal: SignalEvent, reason: str, relevant_risk_limit: str | None = None, requested_quantity: int | None = None) -> None:
        side = "BUY" if signal.direction == SignalDirection.LONG else "SELL"
        self.record_rejection(timestamp=signal.timestamp, symbol=signal.symbol, side=side, reason=reason, signal_type=signal.direction.value, requested_quantity=requested_quantity, relevant_risk_limit=relevant_risk_limit)
        return None


    def exposure_violation(self, symbol: str, new_order_value: float, portfolio: Portfolio, market_prices: dict[str, float], market_state: str = "UNKNOWN") -> tuple[str, float, float] | None:
        equity = portfolio.total_equity(market_prices)

        if equity <= 0:
            return ("unknown", 1.0, 0.0)

        group_values: dict[str, float] = {}

        for pos_symbol, position in portfolio.positions.items():
            price = market_prices.get(pos_symbol, position.average_price)
            value = position.quantity * price

            for group, weight in self.exposure_weights(pos_symbol).items():
                group_values[group] = group_values.get(group, 0.0) + value * weight

        for group, weight in self.exposure_weights(symbol).items():
            group_values[group] = group_values.get(group, 0.0) + new_order_value * weight

        for group, value in group_values.items():
            limit = self.group_limit(group, market_state)

            if limit is None:
                continue

            exposure = value / equity

            if exposure > limit:
                return group, exposure, limit
            
        return None

    def trade_risk(self, signal: SignalEvent) -> float:
        configured = self.config.max_risk_per_trade_pct_by_market_stability

        if not configured:
            return self.config.max_risk_per_trade_pct
        
        key = "stable" if bool(signal.metadata.get("market_state_stable_for_entry", True)) else "unstable"
        value = configured.get(key, self.config.max_risk_per_trade_pct)
        value = float(value)

        if not math.isfinite(value) or value <= 0:
            return self.config.max_risk_per_trade_pct
        
        return min(value, self.config.max_risk_per_trade_pct)

    def position_limit(self, market_state: str) -> int:
        if market_state != "UNKNOWN" and market_state in self.config.max_positions_by_market_state:
            return max(0, int(self.config.max_positions_by_market_state[market_state]))
        
        return self.config.max_positions

    def group_limit(self, group: str, market_state: str) -> float | None:
        dynamic = self.config.max_risk_group_pct_by_market_state.get(market_state, {})

        if group in dynamic:
            return dynamic[group]
        
        return self.config.max_risk_group_pct.get(group)

    def target_volatility(self, market_state: str) -> float:
        dynamic = self.config.target_asset_volatility_pct_by_market_state

        if self.config.volatility_targeting_mode == "adaptive" and market_state in dynamic:
            return dynamic[market_state]
        
        return self.config.target_asset_volatility_pct

    def exposure_weights(self, symbol: str) -> dict[str, float]:
        configured = self.config.risk_exposure_map.get(symbol)

        if configured:
            return configured
        
        return {self.risk_group_by_symbol.get(symbol, self.asset_class_by_symbol.get(symbol, "unknown")): 1.0}

    def is_valid_price(self, price: float) -> bool:
        return math.isfinite(price) and price >= self.config.min_price

def metadata_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    
    result = float(value)
    return result if math.isfinite(result) else None