"""Shared momentum, volatility and moving-average calculations."""

from __future__ import annotations

import numpy as np

def momentum(closes: np.ndarray, period: int) -> float:
    if len(closes) <= period or closes[-period - 1] <= 0:
        return float("nan")
    
    return float(closes[-1] / closes[-period - 1] - 1.0)

def annualized_volatility(closes: np.ndarray, lookback: int, periods_per_year: int = 252) -> float:
    if len(closes) <= lookback:
        return float("nan")
    
    window = closes[-(lookback + 1) :]
    previous = window[:-1]

    if np.any(previous <= 0):
        return float("nan")
    
    returns = np.diff(window) / previous

    if len(returns) < 2:
        return float("nan")
    
    return float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))


def ma_slope(closes: np.ndarray, lookback: int) -> float:
    if len(closes) < lookback * 2:
        return float("nan")
    
    current_ma = float(np.mean(closes[-lookback:]))
    previous_ma = float(np.mean(closes[-lookback * 2 : -lookback]))

    if previous_ma <= 0 or not np.isfinite(previous_ma):
        return float("nan")
    
    return float(current_ma / previous_ma - 1.0)