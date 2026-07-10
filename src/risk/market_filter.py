"""Broad-market risk state classification and crash protection."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from src.config import MarketFilterConfig
from src.events.events import MarketDataEvent

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class MarketRiskState:
    timestamp: datetime | None
    state: str
    is_risk_on: bool
    is_ready: bool
    breadth: float
    benchmark_above_sma_ratio: float
    reason: str
    benchmark_above_short_sma_ratio: float = 0.0
    benchmark_short_momentum: float = 0.0
    state_run_bars: int = 0

    def as_metadata(self) -> dict[str, object]:
        return {"market_risk_state": self.state, "market_risk_on": self.is_risk_on, "market_risk_ready": self.is_ready, "market_breadth": self.breadth, "benchmark_above_sma_ratio": self.benchmark_above_sma_ratio,
                "benchmark_above_short_sma_ratio": self.benchmark_above_short_sma_ratio, "benchmark_short_momentum": self.benchmark_short_momentum, "market_state_run_bars": self.state_run_bars, "market_risk_reason": self.reason}


class MarketRiskFilter:
    """Global risk-on / recovery / risk-off filter for a long-only system.

    The filter uses only candles observed so far. It adds a faster crash brake
    to the slower 200-SMA/breadth filter so early risk-off transitions are not
    detected only after a long bear phase. RISK_RECOVERY allows controlled
    re-entry instead of keeping the bot fully blocked after large drawdowns.
    """

    def __init__(self, config: MarketFilterConfig, symbols: list[str]) -> None:
        self.config = config
        maxlen = max(config.long_sma_period, config.short_sma_period, config.breadth_sma_period, config.short_momentum_lookback + 1) * 3
        self.symbols = symbols
        self.history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=maxlen))
        self.current_state = MarketRiskState(timestamp=None, state="UNKNOWN", is_risk_on=True, is_ready=False, breadth=0.0, benchmark_above_sma_ratio=0.0, reason="not_initialized")
        self.records: list[dict[str, object]] = []
        self._candidate_state: str | None = None
        self._candidate_state_streak = 0
        self._last_state_update_timestamp: datetime | None = None
        self._previous_breadth: float | None = None
        self._state_run_state: str | None = None
        self._state_run_bars = 0
        self._last_state_run_timestamp: datetime | None = None

    def on_market_data(self, event: MarketDataEvent) -> MarketRiskState:
        """Update the broad-market state from the latest completed candle."""
        self.history[event.symbol].append(float(event.close))
        classified_state = self.classify(event.timestamp)
        self.current_state = self.with_state_run_bars(classified_state, event.timestamp)
        self.records.append({"timestamp": event.timestamp, **self.current_state.as_metadata()})
        logger.debug("Market risk filter: timestamp=%s state=%s ready=%s breadth=%.3f benchmark_long=%.3f benchmark_short=%.3f short_mom=%.4f reason=%s",
                     event.timestamp, self.current_state.state, self.current_state.is_ready, self.current_state.breadth, self.current_state.benchmark_above_sma_ratio, 
                     self.current_state.benchmark_above_short_sma_ratio, self.current_state.benchmark_short_momentum, self.current_state.reason)
        return self.current_state

    def state(self) -> MarketRiskState:
        return self.current_state

    def history_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "market_risk_state", "market_risk_on", "market_risk_ready", "market_breadth", "benchmark_above_sma_ratio",
                   "benchmark_above_short_sma_ratio", "benchmark_short_momentum", "market_state_run_bars", "market_risk_reason"]
        
        if not self.records:
            return pd.DataFrame(columns=columns)
        
        return pd.DataFrame(self.records).drop_duplicates(subset=["timestamp"], keep="last").reindex(columns=columns)

    def with_state_run_bars(self, state: MarketRiskState, timestamp: datetime) -> MarketRiskState:
        if self._last_state_run_timestamp != timestamp:
            self._last_state_run_timestamp = timestamp
        
            if self._state_run_state == state.state:
                self._state_run_bars += 1
            else:
                self._state_run_state = state.state
                self._state_run_bars = 1
        elif self._state_run_state != state.state:
            
            self._state_run_state = state.state
            self._state_run_bars = 1

        return MarketRiskState(timestamp=state.timestamp, state=state.state, is_risk_on=state.is_risk_on, is_ready=state.is_ready, breadth=state.breadth, benchmark_above_sma_ratio=state.benchmark_above_sma_ratio, 
                               reason=state.reason, benchmark_above_short_sma_ratio=state.benchmark_above_short_sma_ratio, benchmark_short_momentum=state.benchmark_short_momentum, state_run_bars=self._state_run_bars)

    def candidate_confirmed(self, state: str, timestamp: datetime, confirmation_bars: int) -> bool:
        if self._last_state_update_timestamp != timestamp:
            self._last_state_update_timestamp = timestamp

            if self._candidate_state == state:
                self._candidate_state_streak += 1
            else:
                self._candidate_state = state
                self._candidate_state_streak = 1

        if confirmation_bars <= 1:
            return True
        
        return self._candidate_state == state and self._candidate_state_streak >= confirmation_bars

    def classify(self, timestamp: datetime) -> MarketRiskState:
        if not self.config.enabled:
            return MarketRiskState(timestamp, "DISABLED", True, True, 1.0, 1.0, "market_filter_disabled", 1.0, 0.0)

        benchmark_long_ready: list[bool] = []
        benchmark_long_above: list[bool] = []
        benchmark_short_ready: list[bool] = []
        benchmark_short_above: list[bool] = []
        benchmark_momentum_values: list[float] = []

        for symbol in self.config.benchmark_symbols:
            values = list(self.history.get(symbol, []))

            if len(values) >= self.config.long_sma_period:
                benchmark_long_ready.append(True)
                long_sma = float(np.mean(values[-self.config.long_sma_period :]))
                benchmark_long_above.append(values[-1] > long_sma if long_sma > 0 else False)
            else:
                benchmark_long_ready.append(False)

            short_needed = max(self.config.short_sma_period, self.config.short_momentum_lookback + 1)

            if len(values) >= short_needed:
                benchmark_short_ready.append(True)
                short_sma = float(np.mean(values[-self.config.short_sma_period :]))
                benchmark_short_above.append(values[-1] > short_sma if short_sma > 0 else False)
                previous = values[-self.config.short_momentum_lookback - 1]

                if previous > 0:
                    benchmark_momentum_values.append(float(values[-1] / previous - 1.0))
            else:
                benchmark_short_ready.append(False)

        breadth_values = []

        for symbol in self.symbols:
            values = list(self.history.get(symbol, []))

            if len(values) < self.config.breadth_sma_period:
                continue

            sma = float(np.mean(values[-self.config.breadth_sma_period :]))

            if sma > 0:
                breadth_values.append(values[-1] > sma)

        ready = bool(benchmark_long_ready and all(benchmark_long_ready) and breadth_values)
        short_ready = bool(benchmark_short_ready and all(benchmark_short_ready))

        if not ready:
            allow = True
            return MarketRiskState(timestamp, "UNKNOWN", allow, False, 0.0, 0.0, "insufficient_market_filter_history")

        breadth = float(sum(breadth_values) / len(breadth_values)) if breadth_values else 0.0
        previous_breadth = self._previous_breadth
        breadth_improving = previous_breadth is None or breadth >= previous_breadth
        self._previous_breadth = breadth
        benchmark_long_ratio = float(sum(benchmark_long_above) / len(benchmark_long_above)) if benchmark_long_above else 0.0
        benchmark_short_ratio = float(sum(benchmark_short_above) / len(benchmark_short_above)) if benchmark_short_above else 0.0
        min_short_momentum = float(min(benchmark_momentum_values)) if benchmark_momentum_values else 0.0
        crash_by_momentum = (self.config.use_short_term_crash_brake and short_ready and benchmark_momentum_values and min_short_momentum <= self.config.short_momentum_threshold)
        crash_by_short_sma = (self.config.use_short_term_crash_brake and self.config.benchmark_50sma_required and short_ready and benchmark_short_ratio < 0.5)
        
        if crash_by_momentum or crash_by_short_sma:
            reason = "short_term_crash_brake"
            
            if crash_by_momentum:
                reason += f":momentum={min_short_momentum:.4f}"
            
            if crash_by_short_sma:
                reason += f":short_sma_ratio={benchmark_short_ratio:.3f}"
            
            self.candidate_confirmed("RISK_OFF", timestamp, 0)
            return MarketRiskState(timestamp, "RISK_OFF", False, True, breadth, benchmark_long_ratio, reason, benchmark_short_ratio, min_short_momentum)

        risk_on = benchmark_long_ratio >= 0.5 and breadth >= self.config.min_breadth_for_risk_on

        if risk_on:
            self.candidate_confirmed("RISK_ON", timestamp, 0)
            return MarketRiskState(timestamp, "RISK_ON", True, True, breadth, benchmark_long_ratio, "benchmarks_and_breadth_risk_on", benchmark_short_ratio, min_short_momentum)

        recovery_candidate = self.config.use_recovery_state and (benchmark_long_ratio >= 0.5 or breadth >= self.config.recovery_breadth_threshold or benchmark_short_ratio >= 0.5)
        
        if recovery_candidate and self.config.recovery_requires_positive_short_momentum:
            recovery_candidate = min_short_momentum >= self.config.recovery_min_benchmark_short_momentum
        
        if recovery_candidate and self.config.recovery_requires_improving_breadth:
            recovery_candidate = breadth_improving

        if recovery_candidate:
            confirmed = self.candidate_confirmed("RISK_RECOVERY", timestamp, self.config.recovery_confirmation_bars)
            state_name = "RISK_RECOVERY" if confirmed else "RISK_OFF"
            reason = "confirmed_recovery" if confirmed else "recovery_candidate_waiting_for_confirmation"
            return MarketRiskState(timestamp, state_name, False, True, breadth, benchmark_long_ratio, reason, benchmark_short_ratio,min_short_momentum)

        self.candidate_confirmed("RISK_OFF", timestamp, 0)
        
        return MarketRiskState(timestamp, "RISK_OFF", False, True, breadth, benchmark_long_ratio, "benchmarks_and_breadth_risk_off", benchmark_short_ratio,
            min_short_momentum)
