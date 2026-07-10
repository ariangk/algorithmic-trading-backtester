"""Immutable event types exchanged by strategies and backtesting components."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    MARKET_DATA = "MARKET_DATA"
    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"
    RISK = "RISK"
    PORTFOLIO_UPDATE = "PORTFOLIO_UPDATE"
    REJECTED_ORDER = "REJECTED_ORDER"
    REGIME = "REGIME"


class SignalDirection(StrEnum):
    LONG = "LONG"
    EXIT = "EXIT"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class Regime(StrEnum):
    UP_TRENDING = "UP_TRENDING"
    DOWN_TRENDING = "DOWN_TRENDING"
    TRENDING = "TRENDING"
    SIDEWAYS = "SIDEWAYS"
    CHAOTIC = "CHAOTIC"
    NO_TRADE = "NO_TRADE"

@dataclass(frozen=True)
class Event:
    timestamp: datetime
    event_type: EventType = field(init=False)

@dataclass(frozen=True)
class MarketDataEvent(Event):
    event_type: EventType = field(init=False, default=EventType.MARKET_DATA)
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    timeframe: str

    def __post_init__(self) -> None:
        for name in ("open", "high", "low", "close", "volume"):
            object.__setattr__(self, name, float(getattr(self, name)))

    def has_valid_ohlcv(self, min_price: float = 0.0) -> bool:
        """Check price finiteness and basic OHLCV consistency."""
        values = [self.open, self.high, self.low, self.close]

        if not all(math.isfinite(value) and value > min_price for value in values):
            return False
        
        if self.high < max(self.open, self.close, self.low):
            return False
        
        if self.low > min(self.open, self.close, self.high):
            return False
        
        return math.isfinite(self.volume) and self.volume >= 0

@dataclass(frozen=True)
class SignalEvent(Event):
    event_type: EventType = field(init=False, default=EventType.SIGNAL)
    symbol: str
    direction: SignalDirection
    reason: str
    suggested_stop_price: float | None = None
    strength: float = 1.0
    metadata: dict[str, Any] | None = None
    strategy_name: str = "unknown"
    signal_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "strength", float(self.strength))
        object.__setattr__(self, "metadata", self.metadata or {})
        object.__setattr__(self, "signal_id", self.signal_id or f"sig-{uuid.uuid4().hex[:12]}")

@dataclass(frozen=True)
class OrderEvent(Event):
    event_type: EventType = field(init=False, default=EventType.ORDER)
    symbol: str
    side: OrderSide
    quantity: int
    reason: str
    suggested_stop_price: float | None = None
    order_type: str = "MARKET"
    order_id: str | None = None
    signal_id: str | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "quantity", int(self.quantity))
        object.__setattr__(self, "metadata", self.metadata or {})

@dataclass(frozen=True)
class FillEvent(Event):
    event_type: EventType = field(init=False, default=EventType.FILL)
    symbol: str
    side: OrderSide
    quantity: int
    raw_price: float
    execution_price: float
    commission: float
    slippage_cost: float
    spread_cost: float
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __init__(self, timestamp: datetime, symbol: str, side: OrderSide, quantity: int, raw_price: float | None = None, execution_price: float | None = None,
                 commission: float = 0.0, slippage_cost: float = 0.0, spread_cost: float = 0.0, reason: str = "", metadata: dict[str, Any] | None = None, fill_price: float | None = None, slippage: float | None = None) -> None:
        if fill_price is not None:
            execution_price = fill_price

        if execution_price is None:
            raise ValueError("execution_price or fill_price must be provided for FillEvent.")
        
        if raw_price is None:
            raw_price = execution_price

        if slippage is not None:
            slippage_cost = slippage

        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "quantity", int(quantity))
        object.__setattr__(self, "raw_price", float(raw_price))
        object.__setattr__(self, "execution_price", float(execution_price))
        object.__setattr__(self, "commission", float(commission))
        object.__setattr__(self, "slippage_cost", float(slippage_cost))
        object.__setattr__(self, "spread_cost", float(spread_cost))
        object.__setattr__(self, "reason", reason)
        object.__setattr__(self, "metadata", metadata or {})

    @property
    def fill_price(self) -> float:
        return self.execution_price

    @property
    def slippage(self) -> float:
        return self.slippage_cost

@dataclass(frozen=True)
class RegimeEvent(Event):
    event_type: EventType = field(init=False, default=EventType.REGIME)
    symbol: str
    regime: Regime
    previous_regime: Regime
    confidence: float
    reason: str
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "regime", Regime(self.regime))
        object.__setattr__(self, "previous_regime", Regime(self.previous_regime))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "metadata", self.metadata or {})

@dataclass(frozen=True)
class RejectedOrderEvent(Event):
    event_type: EventType = field(init=False, default=EventType.REJECTED_ORDER)
    symbol: str
    side: str
    reason: str
    signal_type: str
    requested_quantity: int | None = None
    relevant_risk_limit: str | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", self.metadata or {})

@dataclass(frozen=True)
class PortfolioUpdateEvent(Event):
    event_type: EventType = field(init=False, default=EventType.PORTFOLIO_UPDATE)
    equity: float
    cash: float
    exposure: float
    positions_count: int = 0

    def __post_init__(self) -> None:
        for name in ("equity", "cash", "exposure"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "positions_count", int(self.positions_count))