"""Cash, position, trade and equity accounting for the simulated portfolio."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields, replace
from datetime import datetime

import pandas as pd

from src.events.events import FillEvent, OrderSide, PortfolioUpdateEvent
from src.portfolio.position import Position

logger = logging.getLogger(__name__)

@dataclass
class TradeRecord:
    timestamp: datetime
    asset: str
    side: str
    quantity: int
    raw_price: float
    execution_price: float
    spread_pct: float
    slippage_pct: float
    spread_cost: float
    slippage_cost: float
    commission: float
    gross_value: float
    realized_pnl: float
    trade_return: float
    cash_after: float
    average_entry_price: float
    remaining_quantity: int
    signal_timestamp: str
    order_reason: str
    strategy_name: str
    signal_reason: str
    zscore: float | None
    sideways_filter_result: bool | None
    holding_bars: int | None
    exit_reason: str
    signal_id: str
    entry_regime: str
    exit_regime: str
    entry_regime_confidence: float | None
    exit_regime_confidence: float | None
    regime_exit_reason: str

@dataclass
class Portfolio:
    initial_cash: float
    cash: float = field(init=False)
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[TradeRecord] = field(default_factory=list)
    equity_curve: list[dict[str, float | datetime]] = field(default_factory=list)
    realized_pnl_total: float = 0.0
    commission_total: float = 0.0
    spread_cost_total: float = 0.0
    slippage_cost_total: float = 0.0

    def __post_init__(self) -> None:
        self.cash = float(self.initial_cash)

    def has_position(self, symbol: str) -> bool:
        return symbol in self.positions and self.positions[symbol].quantity > 0

    def get_position(self, symbol: str) -> Position | None:
        return self.positions.get(symbol)

    def invested_value(self, market_prices: dict[str, float]) -> float:
        total = 0.0

        for symbol, position in self.positions.items():
            price = market_prices.get(symbol, position.average_price)
            total += position.market_value(price)

        return total

    def unrealized_pnl(self, market_prices: dict[str, float]) -> float:
        total = 0.0

        for symbol, position in self.positions.items():
            price = market_prices.get(symbol, position.average_price)
            total += (price - position.average_price) * position.quantity

        return total

    def total_equity(self, market_prices: dict[str, float]) -> float:
        return self.cash + self.invested_value(market_prices)

    def exposure(self, market_prices: dict[str, float]) -> float:
        equity = self.total_equity(market_prices)

        if equity <= 0:
            return 0.0
        
        return self.invested_value(market_prices) / equity

    def update_stop_price(self, symbol: str, new_stop_price: float, reason: str = "") -> bool:
        position = self.positions.get(symbol)

        if position is None or new_stop_price <= 0:
            return False
        
        old_stop = position.stop_price

        if old_stop is None or new_stop_price > old_stop:
            position.stop_price = float(new_stop_price)
            logger.info("Stop price updated: symbol=%s old_stop=%s new_stop=%.4f reason=%s", symbol, old_stop, new_stop_price, reason)
            return True
        
        return False

    def process_fill(self, fill: FillEvent) -> bool:
        """Apply a buy or sell fill to cash, positions and trade history."""
        if fill.side == OrderSide.BUY:
            return self.process_buy(fill)
        
        if fill.side == OrderSide.SELL:
            return self.process_sell(fill)
        
        raise ValueError(f"Unsupported fill side: {fill.side}")

    def process_buy(self, fill: FillEvent) -> bool:
        gross_value = fill.execution_price * fill.quantity
        total_cost = gross_value + fill.commission

        if total_cost > self.cash + 1e-9:
            logger.warning("Buy fill rejected by portfolio: insufficient_cash symbol=%s qty=%s total_cost=%.2f cash=%.2f", 
                           fill.symbol, fill.quantity, total_cost, self.cash)
            return False

        existing = self.positions.get(fill.symbol)

        if existing is None:
            self.positions[fill.symbol] = Position(symbol=fill.symbol, quantity=fill.quantity, average_price=fill.execution_price, stop_price=fill.metadata.get("suggested_stop_price"), entry_commission=fill.commission, 
                                                   strategy_name=str(fill.metadata.get("strategy_name", "unknown")), entry_timestamp=str(fill.metadata.get("signal_timestamp", fill.timestamp.isoformat())), entry_signal_id=str(fill.metadata.get("signal_id", "")),
                                                   entry_regime=optional_str(fill.metadata.get("entry_regime")), entry_regime_confidence=optional_float(fill.metadata.get("entry_regime_confidence")), entry_reason=str(fill.metadata.get("signal_reason", fill.reason)), entry_score=optional_float(fill.metadata.get("entry_score")))
            average_entry_price = fill.execution_price
            remaining_quantity = fill.quantity
        else:
            new_quantity = existing.quantity + fill.quantity
            weighted_avg = (existing.average_price * existing.quantity + fill.execution_price * fill.quantity) / new_quantity
            existing.quantity = new_quantity
            existing.average_price = weighted_avg
            existing.entry_commission += fill.commission
            existing.stop_price = fill.metadata.get("suggested_stop_price", existing.stop_price)
            existing.strategy_name = str(fill.metadata.get("strategy_name", existing.strategy_name))
            existing.entry_regime = existing.entry_regime or optional_str(fill.metadata.get("entry_regime"))
            existing.entry_regime_confidence = (existing.entry_regime_confidence
                                                if existing.entry_regime_confidence is not None
                                                else optional_float(fill.metadata.get("entry_regime_confidence")))
            
            if existing.entry_score is None:
                existing.entry_score = optional_float(fill.metadata.get("entry_score"))

            average_entry_price = existing.average_price
            remaining_quantity = existing.quantity

        self.cash -= total_cost
        self.add_costs(fill)
        self.trades.append(self.trade_record(fill=fill, gross_value=gross_value, realized_pnl=0.0, trade_return=0.0, average_entry_price=average_entry_price, remaining_quantity=remaining_quantity))
        logger.info( "BUY fill processed: symbol=%s qty=%s raw=%.4f execution=%.4f commission=%.2f cash_after=%.2f",
                    fill.symbol, fill.quantity, fill.raw_price, fill.execution_price, fill.commission, self.cash)
        return True

    def process_sell(self, fill: FillEvent) -> bool:
        position = self.positions.get(fill.symbol)

        if position is None or position.quantity <= 0:
            logger.warning("Sell fill ignored: no_position symbol=%s qty=%s", fill.symbol, fill.quantity)
            return False

        quantity = min(fill.quantity, position.quantity)

        if quantity <= 0:
            logger.warning("Sell fill ignored: non_positive_effective_quantity fill=%s", fill)
            return False

        quantity_fraction = quantity / position.quantity
        allocated_entry_commission = position.entry_commission * quantity_fraction
        gross_value = fill.execution_price * quantity
        proceeds = gross_value - fill.commission
        cost_basis = position.average_price * quantity + allocated_entry_commission
        realized_pnl = gross_value - fill.commission - cost_basis
        trade_return = realized_pnl / cost_basis if cost_basis > 0 else 0.0
        self.cash += proceeds
        position.quantity -= quantity
        position.entry_commission -= allocated_entry_commission
        self.realized_pnl_total += realized_pnl
        self.add_costs(fill)
        average_entry_price = position.average_price
        remaining_quantity = position.quantity

        if position.quantity <= 0:
            del self.positions[fill.symbol]
            remaining_quantity = 0

        fill_metadata = {**fill.metadata, "entry_regime": fill.metadata.get("entry_regime", position.entry_regime or ""), 
                         "entry_regime_confidence": fill.metadata.get("entry_regime_confidence", position.entry_regime_confidence), "entry_reason": fill.metadata.get("entry_reason", position.entry_reason or "")}
        enriched_fill = replace(fill, quantity=quantity, metadata=fill_metadata)
        self.trades.append(self.trade_record(fill=enriched_fill, gross_value=gross_value, realized_pnl=realized_pnl, trade_return=trade_return, average_entry_price=average_entry_price, remaining_quantity=remaining_quantity))
        logger.info("SELL fill processed: symbol=%s qty=%s raw=%.4f execution=%.4f pnl=%.2f return=%.4f commission=%.2f cash_after=%.2f",
                    fill.symbol, quantity, fill.raw_price, fill.execution_price, realized_pnl, trade_return, fill.commission, self.cash)
        return True

    def trade_record(self, fill: FillEvent, gross_value: float, realized_pnl: float, trade_return: float, average_entry_price: float, remaining_quantity: int) -> TradeRecord:
        return TradeRecord(timestamp=fill.timestamp, asset=fill.symbol, side=fill.side.value, quantity=fill.quantity, raw_price=fill.raw_price, execution_price=fill.execution_price, 
                           spread_pct=float(fill.metadata.get("spread_pct", 0.0)), slippage_pct=float(fill.metadata.get("slippage_pct", 0.0)), spread_cost=fill.spread_cost, 
                           slippage_cost=fill.slippage_cost, commission=fill.commission, gross_value=gross_value, realized_pnl=realized_pnl, trade_return=trade_return, 
                           cash_after=self.cash, average_entry_price=average_entry_price, remaining_quantity=remaining_quantity, signal_timestamp=str(fill.metadata.get("signal_timestamp", "")),
                           order_reason=fill.reason, strategy_name=str(fill.metadata.get("strategy_name", "unknown")), signal_reason=str(fill.metadata.get("signal_reason", fill.reason)),
                           zscore=optional_float(fill.metadata.get("zscore")), sideways_filter_result=optional_bool(fill.metadata.get("sideways_filter_result")),
                           holding_bars=optional_int(fill.metadata.get("holding_bars")), exit_reason=str(fill.metadata.get("exit_reason", "")), signal_id=str(fill.metadata.get("signal_id", "")),
                           entry_regime=str(fill.metadata.get("entry_regime", "")), exit_regime=str(fill.metadata.get("exit_regime", "")), entry_regime_confidence=optional_float(fill.metadata.get("entry_regime_confidence")),
                           exit_regime_confidence=optional_float(fill.metadata.get("exit_regime_confidence")), regime_exit_reason=str(fill.metadata.get("regime_exit_reason", "")))

    def add_costs(self, fill: FillEvent) -> None:
        self.commission_total += fill.commission
        self.spread_cost_total += fill.spread_cost
        self.slippage_cost_total += fill.slippage_cost

    def update_equity_curve(self, timestamp: datetime, market_prices: dict[str, float]) -> PortfolioUpdateEvent:
        """Record a mark-to-market portfolio snapshot."""
        invested_value = self.invested_value(market_prices)
        equity = self.cash + invested_value
        exposure = invested_value / equity if equity > 0 else 0.0
        positions_count = len(self.positions)
        row = {"timestamp": timestamp, "equity": equity, "cash": self.cash, "invested_value": invested_value, "realized_pnl": self.realized_pnl_total, "unrealized_pnl": self.unrealized_pnl(market_prices), 
               "commission_total": self.commission_total, "spread_cost_total": self.spread_cost_total, "slippage_cost_total": self.slippage_cost_total, "exposure": exposure, "positions_count": positions_count}
        self.equity_curve.append(row)
        logger.debug("Portfolio update: timestamp=%s equity=%.2f cash=%.2f invested=%.2f exposure=%.4f positions=%s", 
                     timestamp, equity, self.cash, invested_value, exposure, positions_count)
        return PortfolioUpdateEvent(timestamp=timestamp, equity=equity, cash=self.cash, exposure=exposure, positions_count=positions_count)

    def equity_frame(self) -> pd.DataFrame:
        columns = ["timestamp", "equity", "cash", "invested_value", "realized_pnl", "unrealized_pnl", "commission_total", "spread_cost_total", "slippage_cost_total", "exposure", "positions_count"]

        if not self.equity_curve:
            return pd.DataFrame(columns=columns)
        
        frame = pd.DataFrame(self.equity_curve).drop_duplicates(subset=["timestamp"], keep="last")
        return frame.set_index("timestamp").sort_index()

    def trades_frame(self) -> pd.DataFrame:
        columns = [item.name for item in fields(TradeRecord)]

        if not self.trades:
            return pd.DataFrame(columns=columns)
        
        return pd.DataFrame([trade.__dict__ for trade in self.trades], columns=columns)


def optional_str(value: object) -> str | None:
    if value is None:
        return None
    
    text = str(value)
    return text if text else None


def optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    
    return float(value)


def optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    
    return int(value)


def optional_bool(value: object) -> bool | None:
    if value is None or value == "":
        return None
    
    if isinstance(value, bool):
        return value
    
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    
    return bool(value)
