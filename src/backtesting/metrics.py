"""Performance metrics and report data structures for completed backtests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

@dataclass(frozen=True)
class PerformanceReport:
    start_equity: float = 0.0
    end_equity: float = 0.0
    total_return: float = 0.0
    cagr: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    number_of_trades: int = 0
    average_win: float = 0.0
    average_loss: float = 0.0
    average_trade_return: float = 0.0
    exposure: float = 0.0
    active_trading_days: int = 0
    days_with_position: int = 0
    commission_total: float = 0.0
    spread_cost_total: float = 0.0
    slippage_cost_total: float = 0.0
    rejected_orders_count: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    regime_switch_count: int = 0
    regime_time_share: dict[str, float] = field(default_factory=dict)
    trades_per_strategy: dict[str, int] = field(default_factory=dict)
    trades_per_regime: dict[str, int] = field(default_factory=dict)
    regime_blocked_signals_count: int = 0
    low_confidence_blocked_signals_count: int = 0
    closed_trade_pnl_excluding_end_liquidation: float = 0.0
    closed_trade_return_excluding_end_liquidation: float = 0.0
    backtest_end_liquidation_pnl: float = 0.0
    backtest_end_liquidation_return_contribution: float = 0.0
    backtest_end_liquidation_trades: int = 0
    benchmarks: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {key: json_safe(value) for key, value in self.__dict__.items()}

def calculate_performance(equity_curve: pd.DataFrame, trades: pd.DataFrame, risk_free_rate: float, periods_per_year: int = 252, 
                          rejected_orders: pd.DataFrame | None = None, regime_history: pd.DataFrame | None = None, benchmark_results: dict[str, dict[str, float]] | None = None) -> PerformanceReport:
    """Calculate portfolio, trade, cost, rejection and regime statistics."""
    if equity_curve.empty or len(equity_curve) < 2:
        return empty_report(rejected_orders=rejected_orders, trades=trades)

    equity_frame = equity_curve.sort_index().copy()
    equity = equity_frame["equity"].astype(float)
    returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    start_equity = float(equity.iloc[0])
    end_equity = float(equity.iloc[-1])
    total_return = end_equity / start_equity - 1.0 if start_equity > 0 else 0.0
    days = max((equity.index[-1] - equity.index[0]).days, 1)
    years = days / 365.25
    cagr = (end_equity / start_equity) ** (1.0 / years) - 1.0 if start_equity > 0 and years > 0 else 0.0
    max_dd = max_drawdown(equity)
    sharpe = sharpe_ratio(returns, risk_free_rate, periods_per_year)
    sortino = sortino_ratio(returns, risk_free_rate, periods_per_year)
    calmar = cagr / max_dd if max_dd > 0 else 0.0
    exposure = mean_exposure(equity_frame)
    active_trading_days = int(pd.Index(equity_frame.index.date).nunique())
    days_with_pos = days_with_position(equity_frame)
    trades_closed = closed_trades(trades)
    realized = trades_closed["realized_pnl"].astype(float) if not trades_closed.empty else pd.Series(dtype=float)
    trade_returns = trades_closed["trade_return"].astype(float) if not trades_closed.empty else pd.Series(dtype=float)
    wins = realized[realized > 0]
    losses = realized[realized < 0]
    number_of_trades = int(len(realized))
    win_rate = float(len(wins) / number_of_trades) if number_of_trades else 0.0
    gross_profit = float(wins.sum()) if not wins.empty else 0.0
    gross_loss = float(abs(losses.sum())) if not losses.empty else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (math.inf if gross_profit > 0 else 0.0)
    average_win = float(wins.mean()) if not wins.empty else 0.0
    average_loss = float(losses.mean()) if not losses.empty else 0.0
    average_trade_return = float(trade_returns.mean()) if not trade_returns.empty else 0.0
    costs = cost_totals(trades)
    rejected_count, rejection_reasons = rejection_stats(rejected_orders)
    regime_switch_count, regime_time_share = regime_stats(regime_history)
    trades_by_strat = trades_per_strategy(trades)
    trades_by_regime = trades_per_regime(trades)
    regime_blocked_count, low_confidence_blocked_count = blocked_signal_stats(rejected_orders)
    end_liquidation_pnl, end_liquidation_trades, closed_trade_pnl_ex_end = end_liquidation_stats(trades_closed)
    return PerformanceReport(start_equity=start_equity, end_equity=end_equity, total_return=float(total_return), cagr=float(cagr), max_drawdown=float(max_dd), sharpe_ratio=float(sharpe), 
                             sortino_ratio=float(sortino), calmar_ratio=float(calmar), win_rate=win_rate, profit_factor=float(profit_factor), number_of_trades=number_of_trades, average_win=average_win, 
                             average_loss=average_loss, average_trade_return=average_trade_return, exposure=exposure, active_trading_days=active_trading_days, days_with_position=days_with_pos, 
                             commission_total=costs["commission_total"], spread_cost_total=costs["spread_cost_total"], slippage_cost_total=costs["slippage_cost_total"], rejected_orders_count=rejected_count, 
                             rejection_reasons=rejection_reasons, regime_switch_count=regime_switch_count, regime_time_share=regime_time_share, trades_per_strategy=trades_by_strat, trades_per_regime=trades_by_regime,
                             regime_blocked_signals_count=regime_blocked_count, low_confidence_blocked_signals_count=low_confidence_blocked_count, closed_trade_pnl_excluding_end_liquidation=closed_trade_pnl_ex_end,
                             closed_trade_return_excluding_end_liquidation=float(closed_trade_pnl_ex_end / start_equity) if start_equity > 0 else 0.0, backtest_end_liquidation_pnl=end_liquidation_pnl, 
                             backtest_end_liquidation_return_contribution=float(end_liquidation_pnl / start_equity) if start_equity > 0 else 0.0, backtest_end_liquidation_trades=end_liquidation_trades, benchmarks=benchmark_results or {})

def empty_report(rejected_orders: pd.DataFrame | None = None, trades: pd.DataFrame | None = None) -> PerformanceReport:
    cost_totals = cost_totals(trades if trades is not None else pd.DataFrame())
    rejected_count, rejection_reasons = rejection_stats(rejected_orders)
    return PerformanceReport(rejected_orders_count=rejected_count, rejection_reasons=rejection_reasons, **cost_totals)

def closed_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or "side" not in trades.columns:
        return pd.DataFrame(columns=["realized_pnl", "trade_return"])
    
    closed = trades[trades["side"] == "SELL"].copy()

    for column in ["realized_pnl", "trade_return"]:
        if column not in closed.columns:
            closed[column] = 0.0

    return closed

def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(abs(drawdown.min()))

def sharpe_ratio(returns: pd.Series, annual_risk_free_rate: float, periods_per_year: int) -> float:
    if returns.empty:
        return 0.0
    
    periodic_rf = annual_to_periodic_rate(annual_risk_free_rate, periods_per_year)
    excess_returns = returns - periodic_rf
    std = excess_returns.std(ddof=1)

    if std == 0 or np.isnan(std):
        return 0.0
    
    return float(np.sqrt(periods_per_year) * excess_returns.mean() / std)

def sortino_ratio(returns: pd.Series, annual_risk_free_rate: float, periods_per_year: int) -> float:
    if returns.empty:
        return 0.0
    
    periodic_rf = annual_to_periodic_rate(annual_risk_free_rate, periods_per_year)
    excess_returns = returns - periodic_rf
    downside = excess_returns[excess_returns < 0]
    downside_std = downside.std(ddof=1)

    if downside.empty or downside_std == 0 or np.isnan(downside_std):
        return 0.0
    
    return float(np.sqrt(periods_per_year) * excess_returns.mean() / downside_std)

def annual_to_periodic_rate(annual_rate: float, periods_per_year: int) -> float:
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    
    return float((1.0 + annual_rate) ** (1.0 / periods_per_year) - 1.0)

def mean_exposure(equity_frame: pd.DataFrame) -> float:
    if "exposure" not in equity_frame.columns or equity_frame["exposure"].empty:
        return 0.0
    
    return float(equity_frame["exposure"].astype(float).mean())

def days_with_position(equity_frame: pd.DataFrame) -> int:
    if "positions_count" in equity_frame.columns:
        mask = equity_frame["positions_count"].astype(float) > 0
    elif "exposure" in equity_frame.columns:
        mask = equity_frame["exposure"].astype(float) > 0
    else:
        return 0
    return int(pd.Index(equity_frame.loc[mask].index.date).nunique())

def end_liquidation_stats(closed_trades: pd.DataFrame) -> tuple[float, int, float]:
    if closed_trades.empty or "realized_pnl" not in closed_trades.columns:
        return 0.0, 0, 0.0
    
    pnl = closed_trades["realized_pnl"].astype(float)

    if "order_reason" in closed_trades.columns:
        is_end = closed_trades["order_reason"].astype(str).eq("backtest_end_liquidation")
    elif "exit_reason" in closed_trades.columns:
        is_end = closed_trades["exit_reason"].astype(str).eq("backtest_end_liquidation")
    else:
        is_end = pd.Series(False, index=closed_trades.index)

    end_pnl = float(pnl.loc[is_end].sum()) if is_end.any() else 0.0
    end_count = int(is_end.sum())
    non_end_pnl = float(pnl.loc[~is_end].sum()) if (~is_end).any() else 0.0
    return end_pnl, end_count, non_end_pnl

def cost_totals(trades: pd.DataFrame) -> dict[str, float]:
    totals = {"commission_total": 0.0, "spread_cost_total": 0.0, "slippage_cost_total": 0.0}

    if trades.empty:
        return totals
    
    if "commission" in trades.columns:
        totals["commission_total"] = float(trades["commission"].astype(float).sum())

    if "spread_cost" in trades.columns:
        totals["spread_cost_total"] = float(trades["spread_cost"].astype(float).sum())

    if "slippage_cost" in trades.columns:
        totals["slippage_cost_total"] = float(trades["slippage_cost"].astype(float).sum())
    elif "slippage" in trades.columns:
        totals["slippage_cost_total"] = float(trades["slippage"].astype(float).sum())

    return totals

def rejection_stats(rejected_orders: pd.DataFrame | None) -> tuple[int, dict[str, int]]:
    if rejected_orders is None or rejected_orders.empty or "reason" not in rejected_orders.columns:
        return 0, {}
    
    counts = rejected_orders["reason"].astype(str).value_counts().to_dict()
    return int(len(rejected_orders)), {str(key): int(value) for key, value in counts.items()}

def regime_stats(regime_history: pd.DataFrame | None) -> tuple[int, dict[str, float]]:
    if regime_history is None or regime_history.empty or "regime" not in regime_history.columns:
        return 0, {}
    
    frame = regime_history.copy()
    switches = 0

    if "previous_regime" in frame.columns:
        switches = int((frame["regime"].astype(str) != frame["previous_regime"].astype(str)).sum())

    shares = frame["regime"].astype(str).value_counts(normalize=True).to_dict()
    return switches, {str(key): float(value) for key, value in shares.items()}

def trades_per_strategy(trades: pd.DataFrame) -> dict[str, int]:
    if trades.empty or "strategy_name" not in trades.columns:
        return {}
    
    closed = closed_trades(trades)

    if closed.empty or "strategy_name" not in closed.columns:
        return {}
    
    return {str(key): int(value) for key, value in closed["strategy_name"].astype(str).value_counts().to_dict().items()}

def trades_per_regime(trades: pd.DataFrame) -> dict[str, int]:
    if trades.empty:
        return {}
    
    closed = closed_trades(trades)

    if closed.empty or "entry_regime" not in closed.columns:
        return {}
    
    regimes = closed["entry_regime"].fillna("").astype(str)
    regimes = regimes[regimes != ""]

    return {str(key): int(value) for key, value in regimes.value_counts().to_dict().items()}

def blocked_signal_stats(rejected_orders: pd.DataFrame | None) -> tuple[int, int]:
    if rejected_orders is None or rejected_orders.empty or "reason" not in rejected_orders.columns:
        return 0, 0
    
    reasons = rejected_orders["reason"].astype(str)
    regime_blocked = int(reasons.str.contains("regime|StrategyRouter|strategy_not_allowed", case=False, regex=True).sum())
    low_confidence = int(reasons.str.contains("low_regime_confidence|low_confidence", case=False, regex=True).sum())
    return regime_blocked, low_confidence

def json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    
    if isinstance(value, dict):
        return {str(key): json_safe(val) for key, val in value.items()}
    
    return value
