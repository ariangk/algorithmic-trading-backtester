"""Per-asset regime classification with confirmation and cooldown rules."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import RegimeDetectionConfig
from src.events.events import MarketDataEvent, Regime, RegimeEvent
from src.strategies.indicators import annualized_volatility, ma_slope, momentum

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class RegimeCandle:
    high: float
    low: float
    close: float

@dataclass
class RegimeState:
    current_regime: Regime
    pending_regime: Regime | None = None
    pending_regime_count: int = 0
    regime_confidence: float = 0.0
    bars_since_regime_change: int = 0

class RegimeDetector:
    """Classify per-asset regimes with confirmation and cooldown."""

    def __init__(self, config: RegimeDetectionConfig) -> None:
        self.config = config
        self.default_regime = to_regime(config.default_regime)
        maxlen = max(config.required_history_bars * 3, config.regime_lookback * 3)
        self.history: dict[str, deque[RegimeCandle]] = defaultdict(lambda: deque(maxlen=maxlen))
        self.states: dict[str, RegimeState] = defaultdict(lambda: RegimeState(current_regime=self.default_regime))
        self.events: list[RegimeEvent] = []

    def on_market_data(self, event: MarketDataEvent) -> RegimeEvent:
        """Classify and confirm the symbol's regime after a new candle."""
        self.history[event.symbol].append(RegimeCandle(event.high, event.low, event.close))
        raw_regime, confidence, reason, metadata = self.classify(event.symbol)
        state = self.states[event.symbol]
        previous_regime = state.current_regime
        accepted_regime, confirmation_reason = self.apply_whipsaw_protection(state, raw_regime, confidence, event.timestamp)
        state.regime_confidence = confidence
        metadata.update({"raw_regime": raw_regime.value, "pending_regime": state.pending_regime.value if state.pending_regime else "", "pending_regime_count": state.pending_regime_count,
                         "bars_since_regime_change": state.bars_since_regime_change, "confirmation_status": confirmation_reason, "thresholds": self.threshold_metadata()})
        regime_event = RegimeEvent(timestamp=event.timestamp, symbol=event.symbol, regime=accepted_regime, previous_regime=previous_regime, confidence=confidence, reason=f"{reason}; {confirmation_reason}", metadata=metadata)
        self.events.append(regime_event)

        if regime_event.regime != regime_event.previous_regime:
            logger.info("Regime changed: symbol=%s previous=%s new=%s confidence=%.3f reason=%s", event.symbol, regime_event.previous_regime.value, regime_event.regime.value, regime_event.confidence, regime_event.reason)
        else:
            logger.debug("Regime detected: symbol=%s regime=%s raw=%s confidence=%.3f pending=%s pending_count=%s reason=%s", 
                         event.symbol, regime_event.regime.value, raw_regime.value, regime_event.confidence, metadata["pending_regime"], metadata["pending_regime_count"], regime_event.reason)
        return regime_event

    def regime_history_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "asset", "regime", "previous_regime", "confidence", "reason", "ma_slope", "momentum", "volatility",
                   "range_width", "trend_direction", "pending_regime", "pending_regime_count", "bars_since_regime_change"]
        
        if not self.events:
            return pd.DataFrame(columns=columns)
        
        rows = []

        for event in self.events:
            rows.append({"timestamp": event.timestamp, "asset": event.symbol, "regime": event.regime.value, "previous_regime": event.previous_regime.value, "confidence": event.confidence, "reason": event.reason, "ma_slope": event.metadata.get("ma_slope"), 
                         "momentum": event.metadata.get("momentum"), "volatility": event.metadata.get("volatility"), "range_width": event.metadata.get("range_width"), "trend_direction": event.metadata.get("trend_direction", ""), 
                         "pending_regime": event.metadata.get("pending_regime", ""), "pending_regime_count": event.metadata.get("pending_regime_count", 0), "bars_since_regime_change": event.metadata.get("bars_since_regime_change", 0)})
        return pd.DataFrame(rows, columns=columns)

    def classify(self, symbol: str) -> tuple[Regime, float, str, dict[str, float | str]]:
        candles = list(self.history[symbol])

        if len(candles) < self.config.required_history_bars:
            return (self.default_regime, 0.0, "insufficient_history_default_regime", {"ma_slope": np.nan, "momentum": np.nan, "volatility": np.nan, "range_width": np.nan, "history_bars": len(candles)})

        closes = np.array([c.close for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        ma_slope = self.calculate_ma_slope(closes, self.config.trend_ma_lookback)
        momentum = self.calculate_momentum(closes, self.config.momentum_lookback)
        volatility = self.calculate_annualized_volatility(closes, self.config.volatility_lookback)
        range_width = self.calculate_range_width(highs, lows, closes, self.config.range_lookback)
        metadata = {"ma_slope": ma_slope, "momentum": momentum, "volatility": volatility, "range_width": range_width, "history_bars": len(candles),
                    "trend_direction": "UP" if ma_slope > 0 and momentum > 0 else "DOWN" if ma_slope < 0 and momentum < 0 else "MIXED"}
        
        if not all_finite(ma_slope, momentum, volatility, range_width):
            return self.default_regime, 0.0, "indicator_not_finite", metadata

        if volatility > self.config.max_trade_volatility_pct:
            confidence = min(1.0, volatility / max(self.config.max_trade_volatility_pct, 1e-12))
            return Regime.CHAOTIC, confidence, "volatility_above_max_trade_volatility", metadata

        trending_score = self.trend_score(ma_slope, momentum, volatility)
        sideways_score = self.sideways_score(ma_slope, volatility, range_width)

        if(ma_slope > self.config.trend_slope_threshold and momentum > self.config.momentum_threshold and trending_score >= sideways_score):
            metadata["trend_direction"] = "UP"
            return Regime.UP_TRENDING, trending_score, "uptrend_slope_and_momentum_confirmed", metadata

        if(ma_slope < -self.config.trend_slope_threshold and momentum < -self.config.momentum_threshold and trending_score >= sideways_score):
            metadata["trend_direction"] = "DOWN"
            return Regime.DOWN_TRENDING, trending_score, "downtrend_slope_and_momentum_confirmed", metadata

        if(abs(ma_slope) <= self.config.sideways_slope_threshold and self.config.min_sideways_volatility_pct <= volatility <= self.config.max_sideways_volatility_pct and range_width <= self.config.max_range_width_pct):
            return Regime.SIDEWAYS, sideways_score, "flat_slope_volatility_and_range_confirmed", metadata

        confidence = max(trending_score, sideways_score) * 0.75
        return Regime.CHAOTIC, confidence, "mixed_or_conflicting_indicators", metadata

    def apply_whipsaw_protection(self, state: RegimeState, raw_regime: Regime, confidence: float, timestamp: datetime) -> tuple[Regime, str]:
        state.bars_since_regime_change += 1

        if raw_regime == state.current_regime:
            state.pending_regime = None
            state.pending_regime_count = 0
            return state.current_regime, "current_regime_confirmed"

        if state.bars_since_regime_change <= self.config.regime_switch_cooldown_bars:
            state.pending_regime = raw_regime
            state.pending_regime_count = max(1, state.pending_regime_count)
            return state.current_regime, "switch_cooldown_active"

        if state.pending_regime == raw_regime:
            state.pending_regime_count += 1
        else:
            state.pending_regime = raw_regime
            state.pending_regime_count = 1

        if state.pending_regime_count >= self.config.regime_confirmation_bars:
            old = state.current_regime
            state.current_regime = raw_regime
            state.pending_regime = None
            state.pending_regime_count = 0
            state.bars_since_regime_change = 0
            return state.current_regime, f"regime_switch_confirmed:{old.value}->{state.current_regime.value}"

        return state.current_regime, "pending_regime_waiting_for_confirmation"

    def trend_score(self, ma_slope: float, momentum: float, volatility: float) -> float:
        slope_score = min(1.0, abs(ma_slope) / max(self.config.trend_slope_threshold * 2.0, 1e-12))
        momentum_score = min(1.0, abs(momentum) / max(self.config.momentum_threshold * 2.0, 1e-12))
        volatility_penalty = min(1.0, volatility / max(self.config.max_trade_volatility_pct, 1e-12))
        return float(max(0.0, min(1.0, 0.45 * slope_score + 0.45 * momentum_score + 0.10 * (1.0 - volatility_penalty))))

    def sideways_score(self, ma_slope: float, volatility: float, range_width: float) -> float:
        slope_score = max(0.0, 1.0 - abs(ma_slope) / max(self.config.sideways_slope_threshold, 1e-12))
        
        if self.config.min_sideways_volatility_pct <= volatility <= self.config.max_sideways_volatility_pct:
            volatility_score = 1.0
        else:
            distance = min(abs(volatility - self.config.min_sideways_volatility_pct), abs(volatility - self.config.max_sideways_volatility_pct))
            volatility_score = max(0.0, 1.0 - distance / max(self.config.max_sideways_volatility_pct, 1e-12))

        range_score = max(0.0, 1.0 - range_width / max(self.config.max_range_width_pct, 1e-12))
        return float(max(0.0, min(1.0, 0.40 * slope_score + 0.35 * volatility_score + 0.25 * range_score)))

    def threshold_metadata(self) -> dict[str, float | int | str]:
        return {"trend_slope_threshold": self.config.trend_slope_threshold, "sideways_slope_threshold": self.config.sideways_slope_threshold, "momentum_threshold": self.config.momentum_threshold, "min_sideways_volatility_pct": self.config.min_sideways_volatility_pct,
                "max_sideways_volatility_pct": self.config.max_sideways_volatility_pct, "max_trade_volatility_pct": self.config.max_trade_volatility_pct, "max_range_width_pct": self.config.max_range_width_pct,
                "regime_confirmation_bars": self.config.regime_confirmation_bars, "regime_switch_cooldown_bars": self.config.regime_switch_cooldown_bars, "min_regime_confidence": self.config.min_regime_confidence}

    calculate_ma_slope = staticmethod(ma_slope)
    calculate_momentum = staticmethod(momentum)
    calculate_annualized_volatility = staticmethod(annualized_volatility)

    @staticmethod
    def calculate_range_width(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, lookback: int) -> float:
        if len(closes) < lookback or closes[-1] <= 0:
            return float("nan")
        
        high = float(np.max(highs[-lookback:]))
        low = float(np.min(lows[-lookback:]))
        return float((high - low) / closes[-1])


def to_regime(value: str | Regime) -> Regime:
    if isinstance(value, Regime):
        return value
    
    if value == "NO_TRADE":
        return Regime.CHAOTIC
    
    return Regime(value)


def all_finite(*values: float) -> bool:
    return all(np.isfinite(value) for value in values)
