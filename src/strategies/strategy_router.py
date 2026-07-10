"""Regime-based routing between trend and mean-reversion strategies."""

from __future__ import annotations

import logging

import pandas as pd

from src.config import AppConfig
from src.events.events import (FillEvent, MarketDataEvent, Regime, RegimeEvent, RejectedOrderEvent, SignalDirection, SignalEvent)
from src.portfolio.portfolio import Portfolio
from src.strategies.regime_detection import RegimeDetector
from src.strategies.trend_following import TrendFollowingStrategy

logger = logging.getLogger(__name__)

class StrategyRouter:
    """Route entries by regime while preserving position ownership for exits."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.detector = RegimeDetector(config.regime_detection)
        self.trend_strategy = TrendFollowingStrategy(config.strategy)
        self.blocked_signals: list[RejectedOrderEvent] = []
        self.last_regime_by_symbol: dict[str, RegimeEvent] = {}

    def on_market_data(self, event: MarketDataEvent, portfolio: Portfolio | None = None, market_risk_state: object | None = None) -> SignalEvent | None:
        """Route entries by regime while preserving owner-driven exits."""
        regime_event = self.detector.on_market_data(event)
        self.last_regime_by_symbol[event.symbol] = regime_event
        trend_signal = self.trend_strategy.on_market_data(event, regime_event)
        candidates = [signal for signal in [trend_signal] if signal is not None]
        position = portfolio.get_position(event.symbol) if portfolio is not None else None

        if position is not None and position.quantity > 0:
            owner_exit = self.owner_exit_signal(candidates, position.strategy_name)
            
            for signal in candidates:
                if signal is not owner_exit and signal.direction == SignalDirection.LONG:
                    self.record_blocked_signal(signal, f"entry_blocked_existing_position_owned_by:{position.strategy_name}", regime_event)

            return owner_exit

        market_state_name = str(getattr(market_risk_state, "state", "UNKNOWN"))
        allowed_strategy = self.allowed_entry_strategy(regime_event.regime, market_state_name)

        if allowed_strategy is None:
            for signal in candidates:
                if signal.direction == SignalDirection.LONG:
                    self.record_blocked_signal(signal, f"entry_blocked_by_regime:{regime_event.regime.value}", regime_event)
            return None

        selected: SignalEvent | None = None

        for signal in candidates:
            if signal.direction != SignalDirection.LONG:
                self.record_blocked_signal(signal, "exit_signal_without_position_blocked_by_router", regime_event)
                continue

            if signal.strategy_name == allowed_strategy:
                if selected is None:
                    selected = self.with_regime_metadata(signal, regime_event, entry=True)
                else:
                    self.record_blocked_signal(signal, "conflicting_allowed_entry_signal", regime_event)
            else:
                self.record_blocked_signal(signal, f"entry_blocked_strategy_not_allowed_in_regime:{regime_event.regime.value}", regime_event)

        if selected is not None:
            logger.info("StrategyRouter selected signal: symbol=%s strategy=%s regime=%s confidence=%.3f direction=%s reason=%s",
                        selected.symbol, selected.strategy_name, regime_event.regime.value, regime_event.confidence, selected.direction.value, selected.reason)
            
        return selected

    def on_fill(self, fill: FillEvent) -> None:
        self.trend_strategy.on_fill(fill)

    def regime_history_frame(self) -> pd.DataFrame:
        return self.detector.regime_history_frame()

    def blocked_signals_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "asset", "side", "reason", "signal_type", "requested_quantity", "relevant_risk_limit"]

        if not self.blocked_signals:
            return pd.DataFrame(columns=columns)
        
        rows = [{"timestamp": rejection.timestamp, "asset": rejection.symbol, "side": rejection.side, "reason": rejection.reason, "signal_type": rejection.signal_type, "requested_quantity": rejection.requested_quantity, "relevant_risk_limit": rejection.relevant_risk_limit} for rejection in self.blocked_signals]
        return pd.DataFrame(rows, columns=columns)

    def latest_regime_event(self, symbol: str) -> RegimeEvent | None:
        return self.last_regime_by_symbol.get(symbol)

    def allowed_entry_strategy(self, regime: Regime, market_state_name: str = "UNKNOWN") -> str | None:
        if regime in {Regime.UP_TRENDING, Regime.TRENDING}:
            return self.config.strategy.name
        
        if regime == Regime.DOWN_TRENDING:
            return None
        
        if regime == Regime.SIDEWAYS:
            if(self.config.regime_detection.allow_trend_entries_in_sideways and market_state_name in ("RISK_ON", "RISK_RECOVERY")):
                return self.config.strategy.name
            
            return None
        
        if(regime == Regime.CHAOTIC and self.config.regime_detection.allow_high_score_entries_in_chaotic_when_market_risk_on and market_state_name in ("RISK_ON", "RISK_RECOVERY")):
            return self.config.strategy.name
        
        return None

    def owner_exit_signal(self, candidates: list[SignalEvent], owner_strategy: str) -> SignalEvent | None:
        for signal in candidates:
            if signal.strategy_name == owner_strategy and signal.direction == SignalDirection.EXIT:
                regime_event = self.last_regime_by_symbol.get(signal.symbol)

                if regime_event is not None:
                    return self.with_regime_metadata(signal, regime_event, entry=False)
                return signal
        return None


    def with_regime_metadata(self, signal: SignalEvent, regime_event: RegimeEvent, entry: bool) -> SignalEvent:
        metadata = dict(signal.metadata)
        metadata.update(
            {"current_regime": regime_event.regime.value, "regime_confidence": regime_event.confidence, "regime_reason": regime_event.reason, "ma_slope": regime_event.metadata.get("ma_slope"),
             "momentum": regime_event.metadata.get("momentum"), "regime_volatility": regime_event.metadata.get("volatility"), "range_width": regime_event.metadata.get("range_width"), "trend_direction": regime_event.metadata.get("trend_direction")})
        
        if entry:
            metadata.update({"entry_regime": regime_event.regime.value, "entry_regime_confidence": regime_event.confidence})
        else:
            metadata.update({"exit_regime": regime_event.regime.value, "exit_regime_confidence": regime_event.confidence})

        return SignalEvent(timestamp=signal.timestamp, symbol=signal.symbol, direction=signal.direction, reason=signal.reason, suggested_stop_price=signal.suggested_stop_price, strength=signal.strength, metadata=metadata, strategy_name=signal.strategy_name, signal_id=signal.signal_id)

    def record_blocked_signal(self, signal: SignalEvent, reason: str, regime_event: RegimeEvent) -> None:
        side = "BUY" if signal.direction == SignalDirection.LONG else "SELL"
        rejection = RejectedOrderEvent(timestamp=signal.timestamp, symbol=signal.symbol, side=side, reason=reason, signal_type=f"REGIME_{signal.direction.value}", requested_quantity=None, relevant_risk_limit="regime_detection",
                                       metadata={"strategy_name": signal.strategy_name, "signal_reason": signal.reason, "regime": regime_event.regime.value, "confidence": regime_event.confidence})
        self.blocked_signals.append(rejection)
        logger.info("Signal blocked by StrategyRouter: symbol=%s strategy=%s direction=%s regime=%s confidence=%.3f reason=%s signal_reason=%s",
                    signal.symbol, signal.strategy_name, signal.direction.value, regime_event.regime.value, regime_event.confidence, reason, signal.reason)
