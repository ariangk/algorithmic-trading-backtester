"""Long-only trend signals based on moving averages, momentum and ATR."""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from src.config import StrategyConfig
from src.events.events import MarketDataEvent, Regime, RegimeEvent, SignalDirection, SignalEvent
from src.strategies.indicators import annualized_volatility, momentum

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class Candle:
    open: float
    high: float
    low: float
    close: float
    volume: float

class TrendFollowingStrategy:
    """Long-only SMA/momentum trend strategy with ATR protection."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        maxlen = max(config.min_history_bars * 2, config.long_sma_period * 2)
        self.history: dict[str, deque[Candle]] = defaultdict(lambda: deque(maxlen=maxlen))

    def on_market_data(self, event: MarketDataEvent, regime_event: RegimeEvent | None = None) -> SignalEvent | None:
        """Generate trend entries, exits and ATR stop suggestions."""
        self.history[event.symbol].append(Candle(open=event.open, high=event.high, low=event.low, close=event.close, volume=event.volume))
        candles = list(self.history[event.symbol])

        if len(candles) < self.config.min_history_bars:
            return None

        closes = np.array([c.close for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        close = float(closes[-1])
        short_period = self.config.short_sma_period
        long_period = self.config.long_sma_period
        stop_multiplier = self.config.atr_stop_multiplier

        if regime_event is not None:
            if regime_event.regime == Regime.UP_TRENDING:
                short_period = int(self.config.short_sma_period * 1.5)
                long_period = int(self.config.long_sma_period * 1.5)
                stop_multiplier = self.config.atr_stop_multiplier * 1.2
            elif regime_event.regime in (Regime.DOWN_TRENDING, Regime.CHAOTIC):
                short_period = max(5, int(self.config.short_sma_period * 0.5))
                long_period = max(15, int(self.config.long_sma_period * 0.5))
                stop_multiplier = self.config.atr_stop_multiplier * 0.7

        long_sma = float(np.mean(closes[-long_period :]))
        short_sma = float(np.mean(closes[-short_period :]))
        momentum = self.momentum(closes, self.config.momentum_period)
        atr = self.atr(highs, lows, closes, self.config.atr_period)
        volatility = self.annualized_volatility(closes, self.config.volatility_lookback)
        ma_slope = (short_sma / long_sma - 1.0) if long_sma > 0 else float("nan")
        price_to_long_sma = (close / long_sma - 1.0) if long_sma > 0 else float("nan")
        metadata = {"close": close, "short_sma": short_sma, "long_sma": long_sma, "momentum": momentum, "atr": atr, "annualized_volatility": volatility,
                    "ma_slope": ma_slope, "trend_strength": ma_slope, "price_to_long_sma": price_to_long_sma, "adaptive_short_period": short_period, "adaptive_long_period": long_period, "adaptive_stop_multiplier": stop_multiplier}

        if not np.isfinite(atr) or atr <= 0:
            return None
        
        if not np.isfinite(volatility):
            return None

        entry_condition = (close > long_sma and short_sma > long_sma and momentum > 0 and volatility <= self.config.max_annualized_volatility)
        exit_condition = close < long_sma or momentum < 0

        if entry_condition:
            stop_price = max(0.0, close - stop_multiplier * atr)
            return SignalEvent(timestamp=event.timestamp, symbol=event.symbol, direction=SignalDirection.LONG, reason="trend_entry: close>long_sma, short_sma>long_sma, momentum>0, volatility_ok",
                               strategy_name=self.config.name, suggested_stop_price=stop_price, metadata=metadata)

        if exit_condition:
            return SignalEvent(timestamp=event.timestamp, symbol=event.symbol, direction=SignalDirection.EXIT, reason="trend_exit: close<long_sma or momentum<0", strategy_name=self.config.name, metadata=metadata)
        
        return None

    momentum = staticmethod(momentum)
    annualized_volatility = staticmethod(annualized_volatility)

    @staticmethod
    def atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
        if len(closes) <= period:
            return float("nan")

        true_ranges = []

        for idx in range(len(closes) - period, len(closes)):
            previous_close = closes[idx - 1]
            true_range = max(highs[idx] - lows[idx], abs(highs[idx] - previous_close), abs(lows[idx] - previous_close))
            true_ranges.append(true_range)

        return float(np.mean(true_ranges))

    def latest_atr(self, symbol: str) -> float | None:
        candles = list(self.history.get(symbol, []))
        
        if len(candles) <= self.config.atr_period:
            return None
        
        closes = np.array([c.close for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        atr = self.atr(highs, lows, closes, self.config.atr_period)
        
        if not np.isfinite(atr) or atr <= 0:
            return None
        
        return float(atr)

    def on_fill(self, fill: object) -> None:
        """Trend-following currently keeps no fill-based internal state."""
        return None
