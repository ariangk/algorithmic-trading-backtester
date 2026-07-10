"""Position state held by the simulated portfolio."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Position:
    symbol: str
    quantity: int
    average_price: float
    stop_price: float | None = None
    entry_commission: float = 0.0
    strategy_name: str = "unknown"
    entry_timestamp: str | None = None
    entry_signal_id: str | None = None
    entry_regime: str | None = None
    entry_regime_confidence: float | None = None
    entry_reason: str | None = None
    entry_score: float | None = None

    def market_value(self, price: float) -> float:
        return self.quantity * price
