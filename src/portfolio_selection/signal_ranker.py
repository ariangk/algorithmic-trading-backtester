"""Cross-sectional scoring and ranking of simultaneous entry signals."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import pandas as pd

from src.config import PortfolioSelectionConfig
from src.events.events import SignalDirection, SignalEvent

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class RankedSignal:
    signal: SignalEvent
    score: float
    rank: int

class SignalRanker:
    """Ranks same-day entry signals before RiskManager consumes position slots.

    This avoids first-come-first-serve bias from alphabetical asset iteration.
    The ranking uses only metadata available at the signal timestamp. Future
    returns are calculated later only for diagnostic missed-opportunity reports.
    """
    def __init__(self, config: PortfolioSelectionConfig) -> None:
        self.config = config
        self.records: list[dict[str, object]] = []

    def rank(self, timestamp: datetime, signals: Iterable[SignalEvent]) -> list[RankedSignal]:
        """Score simultaneous entries and return them from strongest to weakest."""
        signal_list = list(signals)
        cross_sectional_scores = self.cross_sectional_scores(signal_list)
        ranked: list[tuple[SignalEvent, float]] = []

        for signal in signal_list:
            score = self.score_signal(signal)

            if self.config.use_cross_sectional_rank:
                score += self.config.cross_sectional_weight * cross_sectional_scores.get(signal.signal_id, 0.0)
                signal = self.add_cross_section(signal, cross_sectional_scores.get(signal.signal_id, 0.0))

            ranked.append((signal, score))

        ranked.sort(key=lambda item: item[1], reverse=True)
        result = [RankedSignal(signal=signal, score=score, rank=idx + 1) for idx, (signal, score) in enumerate(ranked)]
        logger.debug("Ranked %s entry signals for timestamp=%s: %s", len(result), timestamp, [(item.signal.symbol, round(item.score, 4), item.rank) for item in result])
        return result

    def cross_sectional_scores(self, signals: list[SignalEvent]) -> dict[str, float]:
        if not signals:
            return {}
        
        momentum_values: list[tuple[str, float]] = []

        for signal in signals:
            metadata = signal.metadata or {}
            momentum = safe_float(metadata.get("cross_sectional_momentum"), metadata.get("momentum"), 0.0)
            momentum_values.append((signal.signal_id, momentum))

        if len(momentum_values) == 1:
            return {momentum_values[0][0]: 1.0}
        
        momentum_values.sort(key=lambda item: item[1])
        denominator = max(len(momentum_values) - 1, 1)
        return {signal_id: rank / denominator for rank, (signal_id, _value) in enumerate(momentum_values)}

    @staticmethod
    def add_cross_section(signal: SignalEvent, cross_sectional_score: float) -> SignalEvent:
        metadata = dict(signal.metadata)
        metadata["cross_sectional_score"] = float(cross_sectional_score)
        return SignalEvent(timestamp=signal.timestamp, symbol=signal.symbol, direction=signal.direction, reason=signal.reason, suggested_stop_price=signal.suggested_stop_price, 
                           strength=signal.strength, metadata=metadata, strategy_name=signal.strategy_name, signal_id=signal.signal_id)

    def score_signal(self, signal: SignalEvent) -> float:
        metadata = signal.metadata or {}
        momentum = safe_float(metadata.get("momentum"), 0.0)
        ma_slope = safe_float(metadata.get("ma_slope"), metadata.get("trend_strength"), 0.0)
        regime_confidence = safe_float(metadata.get("regime_confidence"), metadata.get("entry_regime_confidence"), 0.5)
        volatility = safe_float(metadata.get("annualized_volatility"), metadata.get("volatility"), 0.0)
        strength = safe_float(signal.strength, 1.0)
        market_risk_state = str(metadata.get("market_risk_state", "UNKNOWN"))
        market_risk_penalty = 1.0 if market_risk_state == "RISK_OFF" else 0.4 if market_risk_state == "RISK_RECOVERY" else 0.0
        drawdown_penalty = clip(safe_float(metadata.get("portfolio_drawdown"), 0.0) / 0.20, 0.0, 1.0)
        concentration_penalty = clip(safe_float(metadata.get("current_positions_count"), 0.0) / 10.0, 0.0, 1.0)
        momentum_component = clip(momentum / self.config.momentum_normalizer, -1.0, 1.5)
        slope_component = clip(abs(ma_slope) / self.config.ma_slope_normalizer, 0.0, 1.5)
        regime_component = clip(regime_confidence, 0.0, 1.0)
        volatility_component = clip(volatility / self.config.volatility_normalizer, 0.0, 2.0)
        score = (self.config.momentum_weight * momentum_component + self.config.ma_slope_weight * slope_component + self.config.regime_confidence_weight * regime_component + self.config.signal_strength_weight * strength
                 - self.config.volatility_penalty_weight * volatility_component - self.config.market_risk_penalty_weight * market_risk_penalty - self.config.drawdown_penalty_weight * drawdown_penalty - self.config.concentration_penalty_weight * concentration_penalty)
        return float(score)

    def record_decision(self, signal: SignalEvent, timestamp: datetime, score: float, rank: int, selected: bool, decision_reason: str) -> None:
        metadata = signal.metadata or {}
        self.records.append({"timestamp": timestamp, "asset": signal.symbol, "side": "BUY" if signal.direction == SignalDirection.LONG else "SELL", "strategy_name": signal.strategy_name,
                             "signal_id": signal.signal_id, "signal_reason": signal.reason, "score": float(score), "rank": int(rank), "selected": bool(selected), "decision_reason": decision_reason,
                             "momentum": metadata.get("momentum"), "ma_slope": metadata.get("ma_slope", metadata.get("trend_strength")), "regime": metadata.get("current_regime", metadata.get("entry_regime")),
                             "regime_confidence": metadata.get("regime_confidence", metadata.get("entry_regime_confidence")), "annualized_volatility": metadata.get("annualized_volatility", metadata.get("volatility")), 
                             "market_risk_state": metadata.get("market_risk_state"), "market_breadth": metadata.get("market_breadth"), "portfolio_drawdown": metadata.get("portfolio_drawdown"),
                             "risk_group": metadata.get("risk_group"), "cross_sectional_score": metadata.get("cross_sectional_score"), "entry_score_position_multiplier": metadata.get("score_position_multiplier")})

    def decisions_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "asset", "side", "strategy_name", "signal_id", "signal_reason", "score", "rank", "selected", "decision_reason", "momentum", "ma_slope", "regime", 
                   "regime_confidence", "annualized_volatility", "market_risk_state", "market_breadth", "portfolio_drawdown", "risk_group", "cross_sectional_score", "entry_score_position_multiplier"]
       
        if not self.records:
            return pd.DataFrame(columns=columns)
        
        return pd.DataFrame(self.records).reindex(columns=columns)

def safe_float(*values: object) -> float:
    for value in values:
        if value is None or value == "":
            continue

        result = float(value)

        if math.isfinite(result):
            return result
        
    return 0.0

def clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
