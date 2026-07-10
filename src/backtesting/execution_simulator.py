"""Market-order simulation with spread, slippage and commission models."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from src.config import ExecutionConfig
from src.events.events import FillEvent, MarketDataEvent, OrderEvent, OrderSide

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class SpreadModel:
    """Apply half the configured spread against each side."""

    spread_pct: float

    def apply(self, raw_price: float, side: OrderSide) -> tuple[float, float]:
        half_spread = self.spread_pct / 2.0
        adjusted = raw_price * (1.0 + half_spread) if side == OrderSide.BUY else raw_price * (1.0 - half_spread)
        cost_per_unit = abs(adjusted - raw_price)
        return adjusted, cost_per_unit

@dataclass(frozen=True)
class SlippageModel:
    """Simple fixed slippage model that always works against the trader."""

    slippage_pct: float

    def apply(self, price_after_spread: float, side: OrderSide) -> tuple[float, float]:
        if side == OrderSide.BUY:
            adjusted = price_after_spread * (1.0 + self.slippage_pct)
        else:
            adjusted = price_after_spread * (1.0 - self.slippage_pct)

        cost_per_unit = abs(adjusted - price_after_spread)
        return adjusted, cost_per_unit

@dataclass(frozen=True)
class CommissionModel:
    commission_pct: float

    def calculate(self, quantity: int, execution_price: float) -> float:
        return abs(quantity * execution_price) * self.commission_pct

class ExecutionSimulator:
    """Turn orders into fills after spread, slippage and commission."""

    def __init__(self, config: ExecutionConfig) -> None:
        self.config = config
        self.spread_model = SpreadModel(config.spread_pct)
        self.slippage_model = SlippageModel(config.slippage_pct)
        self.commission_model = CommissionModel(config.commission_pct)

    def execute(self, order: OrderEvent, market_event: MarketDataEvent) -> FillEvent | None:
        """Fill a valid order at the configured next-open or next-close price."""
        if order.symbol != market_event.symbol:
            logger.warning("Order execution skipped: symbol_mismatch order_symbol=%s market_symbol=%s", order.symbol, market_event.symbol)
            return None
        
        if order.quantity <= 0:
            logger.warning("Order execution skipped: non_positive_quantity order=%s", order)
            return None
        
        if not market_event.has_valid_ohlcv():
            logger.warning("Order execution skipped: invalid_market_data event=%s", market_event)
            return None

        raw_price = self.reference_price(market_event)
        if not math.isfinite(raw_price) or raw_price <= 0:
            logger.warning("Order execution skipped: invalid_reference_price symbol=%s timestamp=%s raw_price=%s", order.symbol, market_event.timestamp, raw_price)
            return None

        fill = self.execute_price(order, market_event.timestamp, raw_price, self.config.execute_signals_on)

        if fill is None:
            return None
        
        logger.info("Fill simulated: side=%s symbol=%s qty=%s raw=%.4f execution=%.4f spread_cost=%.4f slippage_cost=%.4f commission=%.4f reason=%s",
                    fill.side.value, fill.symbol, fill.quantity, fill.raw_price, fill.execution_price, fill.spread_cost, fill.slippage_cost, fill.commission, fill.reason)
        return fill

    def execute_at_price(self, order: OrderEvent, timestamp, raw_price: float) -> FillEvent | None:
        """Fill an order from an explicit reference price, typically at shutdown."""
        if order.quantity <= 0 or not math.isfinite(raw_price) or raw_price <= 0:
            logger.warning("Order execution skipped: invalid direct liquidation price order=%s raw_price=%s", order, raw_price)
            return None
        
        return self.execute_price(order, timestamp, float(raw_price), "direct_price")

    def execute_price(self, order: OrderEvent, timestamp, raw_price: float, timing: str) -> FillEvent | None:
        price_after_spread, spread_cost_per_unit = self.spread_model.apply(raw_price, order.side)
        execution_price, slippage_cost_per_unit = self.slippage_model.apply(price_after_spread, order.side)

        if not math.isfinite(execution_price) or execution_price <= 0:
            logger.warning("Order execution skipped: invalid_execution_price symbol=%s timestamp=%s execution_price=%s", order.symbol, timestamp, execution_price)
            return None
        
        return FillEvent(timestamp=timestamp, symbol=order.symbol, side=order.side, quantity=order.quantity, raw_price=raw_price, execution_price=execution_price, commission=self.commission_model.calculate(order.quantity, execution_price), 
                         slippage_cost=slippage_cost_per_unit * order.quantity, spread_cost=spread_cost_per_unit * order.quantity, reason=order.reason,
                         metadata={**order.metadata, "execute_signals_on": timing, "suggested_stop_price": order.suggested_stop_price, "commission_pct": self.config.commission_pct, "slippage_pct": self.config.slippage_pct,
                                   "spread_pct": self.config.spread_pct, "raw_price": raw_price, "price_after_spread": price_after_spread, "execution_price": execution_price})

    def reference_price(self, market_event: MarketDataEvent) -> float:
        if self.config.execute_signals_on == "next_close":
            return float(market_event.close)
        
        return float(market_event.open)
