"""CSV, JSON, benchmark and chart output for backtest runs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src.backtesting.metrics import PerformanceReport, annual_to_periodic_rate
from src.config import AppConfig

logger = logging.getLogger(__name__)


class BacktestReporter:
    """Build and write backtest diagnostics, benchmarks and charts."""

    def __init__(self, config: AppConfig, reports_dir: Path, performance_start: pd.Timestamp) -> None:
        self.config = config
        self.reports_dir = reports_dir
        self.performance_start = performance_start

    def filter_period(self, frame: pd.DataFrame, timestamp_column: str = "timestamp") -> pd.DataFrame:
        if frame.empty or timestamp_column not in frame.columns:
            return frame
        
        filtered = frame.copy()
        timestamps = pd.to_datetime(filtered[timestamp_column], errors="coerce", utc=True).dt.tz_convert(None)
        start = pd.Timestamp(self.performance_start).tz_localize(None)
        return filtered.loc[timestamps >= start].reset_index(drop=True)

    @staticmethod
    def future_return(frame: pd.DataFrame, timestamp: pd.Timestamp, bars: int) -> float | None:
        if frame.empty or "close" not in frame.columns:
            return None
        
        idx = pd.to_datetime(frame.index).tz_localize(None)
        position = idx.searchsorted(timestamp)

        if position >= len(idx) or idx[position] != timestamp:
            return None
        
        future_position = position + bars

        if future_position >= len(idx):
            return None
        
        current_close = float(frame.iloc[position]["close"])
        future_close = float(frame.iloc[future_position]["close"])

        if current_close <= 0:
            return None
        
        return float(future_close / current_close - 1.0)

    def missed_opportunities_frame(self, data: dict[str, pd.DataFrame], decisions: pd.DataFrame) -> pd.DataFrame:
        columns = ["timestamp", "asset", "strategy_name", "score", "rank", "selected", "decision_reason", "future_20d_return", "future_60d_return"]
        
        if decisions.empty:
            return pd.DataFrame(columns=columns)
        
        rows: list[dict[str, object]] = []

        for row in decisions.to_dict("records"):
            symbol = str(row.get("asset"))
            frame = data.get(symbol)

            if frame is None or frame.empty or "close" not in frame.columns:
                continue

            timestamp = pd.Timestamp(row.get("timestamp")).tz_localize(None)
            future_20 = self.future_return(frame, timestamp, 20)
            future_60 = self.future_return(frame, timestamp, 60)
            rows.append({"timestamp": row.get("timestamp"), "asset": symbol, "strategy_name": row.get("strategy_name"), "score": row.get("score"), "rank": row.get("rank"), 
                         "selected": row.get("selected"), "decision_reason": row.get("decision_reason"), "future_20d_return": future_20, "future_60d_return": future_60})
            
        return pd.DataFrame(rows, columns=columns)

    def blocked_by_slot_frame(self, records: list[dict[str, object]], data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        columns = ["timestamp", "blocked_asset", "blocked_score", "blocked_rank", "blocked_reason", "market_risk_state", "regime", "held_assets", "held_scores", 
                   "weakest_held_asset", "weakest_held_score", "would_replace", "replacement_queued", "future_20d_return", "future_60d_return"]
        return self.add_future_returns(records, data, columns, "blocked_asset")

    def replacement_decisions_frame(self, records: list[dict[str, object]], data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        columns = ["timestamp", "old_asset", "old_score", "old_unrealized_pct", "new_asset", "new_score", "new_rank", "score_margin", "replacement_type", "decision", "new_buy_reserved", 
                   "new_buy_queued_after_sell", "new_buy_cancelled_before_fill", "new_buy_result", "same_risk_group", "future_20d_return_new_asset", "future_60d_return_new_asset"]
        return self.add_future_returns(records, data, columns, "new_asset", "_new_asset")

    def risk_cap_blocked_frame(self, records: list[dict[str, object]], data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        columns = ["timestamp", "blocked_asset", "blocked_score", "blocked_rank", "risk_group", "held_assets_in_group", "weakest_asset_in_group", "weakest_group_score", 
                   "would_replace_within_group", "replacement_queued", "market_risk_state", "regime", "future_20d_return", "future_60d_return"]
        return self.add_future_returns(records, data, columns, "blocked_asset")

    def add_future_returns(self, records: list[dict[str, object]], data: dict[str, pd.DataFrame], columns: list[str], symbol_key: str, suffix: str = "") -> pd.DataFrame:
        rows = []

        for record in records:
            row = dict(record)
            frame = data.get(str(row.get(symbol_key)))
            timestamp = pd.Timestamp(row.get("timestamp")).tz_localize(None)

            for bars in (20, 60):
                row[f"future_{bars}d_return{suffix}"] = (self.future_return(frame, timestamp, bars) if frame is not None else None)

            rows.append(row)

        return self.filter_period(pd.DataFrame(rows, columns=columns))

    def benchmark_data(self, data: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
        """Build buy-and-hold, equal-weight and cash benchmark curves."""
        curves: dict[str, pd.Series] = {}
        results: dict[str, dict[str, float]] = {}

        if not data:
            return pd.DataFrame(), {}

        benchmark_symbols = list(dict.fromkeys(self.config.backtest.benchmark_symbols))

        for symbol in benchmark_symbols:
            if symbol not in data:
                continue

            curve = self.normalized_close_curve(data[symbol], f"buy_and_hold_{symbol}")

            if not curve.empty:
                curves[curve.name] = curve
                results[curve.name] = self.simple_curve_metrics(curve)

        if self.config.backtest.include_equal_weight_benchmark:
            normalized_closes = []

            for symbol, frame in data.items():
                curve = self.normalized_close_curve(frame, symbol)

                if curve.empty:
                    continue

                normalized_closes.append(curve / self.config.initial_cash)

            if normalized_closes:
                equal_weight = pd.concat(normalized_closes, axis=1).ffill().dropna(how="all").mean(axis=1)
                equal_weight = equal_weight * self.config.initial_cash
                equal_weight.name = "equal_weight_configured_assets"
                curves[equal_weight.name] = equal_weight
                results[equal_weight.name] = self.simple_curve_metrics(equal_weight)

        if self.config.backtest.include_cash_benchmark:
            index = self.benchmark_index(data)

            if len(index) >= 2:
                periodic_rf = annual_to_periodic_rate(self.config.risk_free_rate, self.config.periods_per_year)
                cash_values = [self.config.initial_cash * ((1.0 + periodic_rf) ** idx) for idx in range(len(index))]
                cash = pd.Series(cash_values, index=index, name="cash_risk_free_benchmark")
                curves[cash.name] = cash
                results[cash.name] = self.simple_curve_metrics(cash)

        benchmark_curves = pd.DataFrame(curves).sort_index() if curves else pd.DataFrame()
        return benchmark_curves, results

    def normalized_close_curve(self, frame: pd.DataFrame, name: str) -> pd.Series:
        if frame.empty or "close" not in frame.columns:
            return pd.Series(dtype=float, name=name)
        
        close = frame["close"].copy()
        close.index = pd.to_datetime(close.index)
        close = close.loc[close.index >= self.performance_start].dropna()
        close = close[close > 0]
        
        if len(close) < 2:
            return pd.Series(dtype=float, name=name)
        
        curve = self.config.initial_cash * close / float(close.iloc[0])
        curve.name = name
        return curve

    def benchmark_index(self, data: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        indices = []

        for frame in data.values():
            if frame.empty:
                continue

            idx = pd.to_datetime(frame.index)
            indices.append(idx[idx >= self.performance_start])

        if not indices:
            return pd.DatetimeIndex([])
        
        combined = indices[0]

        for idx in indices[1:]:
            combined = combined.union(idx)

        return combined.sort_values()

    @staticmethod
    def simple_curve_metrics(curve: pd.Series) -> dict[str, float]:
        if curve.empty or len(curve) < 2:
            return {"start_value": 0.0, "end_value": 0.0, "total_return": 0.0, "cagr": 0.0, "max_drawdown": 0.0}
        
        curve = curve.astype(float).sort_index()
        start_value = float(curve.iloc[0])
        end_value = float(curve.iloc[-1])
        total_return = end_value / start_value - 1.0 if start_value > 0 else 0.0
        days = max((curve.index[-1] - curve.index[0]).days, 1)
        years = days / 365.25
        cagr = (end_value / start_value) ** (1.0 / years) - 1.0 if start_value > 0 and years > 0 else 0.0
        running_max = curve.cummax()
        drawdown = curve / running_max - 1.0
        max_drawdown = float(abs(drawdown.min())) if not drawdown.empty else 0.0
        return {"start_value": start_value, "end_value": end_value, "total_return": float(total_return), "cagr": float(cagr), "max_drawdown": max_drawdown}

    def write_reports(self, report: PerformanceReport, equity: pd.DataFrame, trades: pd.DataFrame, rejected_orders: pd.DataFrame, regime_history: pd.DataFrame, benchmark_curves: pd.DataFrame, 
                      benchmark_results: dict[str, dict[str, float]], signal_decisions: pd.DataFrame | None = None, missed_opportunities: pd.DataFrame | None = None, 
                      market_risk_history: pd.DataFrame | None = None, blocked_by_slot: pd.DataFrame | None = None, replacement_decisions: pd.DataFrame | None = None, risk_cap_blocked: pd.DataFrame | None = None) -> None:
        """Persist metrics, diagnostics, trades, benchmarks and the equity chart."""
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        frames = {"trades.csv": trades, "rejected_orders.csv": rejected_orders, "regime_history.csv": regime_history, "signal_ranking.csv": signal_decisions, "missed_opportunities.csv": missed_opportunities,
                  "market_risk_history.csv": market_risk_history, "blocked_by_slot.csv": blocked_by_slot, "replacement_decisions.csv": replacement_decisions, "risk_cap_blocked.csv": risk_cap_blocked}
        equity.to_csv(self.reports_dir / "equity_curve.csv")

        for filename, frame in frames.items():
            if frame is not None:
                frame.to_csv(self.reports_dir / filename, index=False)

        if not benchmark_curves.empty:
            benchmark_curves.to_csv(self.reports_dir / "benchmark_equity_curves.csv")

        pd.DataFrame.from_dict(benchmark_results, orient="index").to_csv(self.reports_dir / "benchmark_comparison.csv")

        with (self.reports_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(report.as_dict(), file, indent=2, default=str, allow_nan=False)

        self.write_equity_plot(equity)
        logger.info("Reports written to %s", self.reports_dir.resolve())

    def write_equity_plot(self, equity: pd.DataFrame) -> None:
        if equity.empty or "equity" not in equity.columns:
            return
        try:
            import matplotlib.pyplot as plt

            ax = equity["equity"].plot(title="Equity Curve")
            ax.set_xlabel("Date")
            ax.set_ylabel(f"Equity ({self.config.base_currency})")
            figure = ax.get_figure()
            figure.tight_layout()
            figure.savefig(self.reports_dir / "equity_curve.png")
            plt.close(figure)
        except Exception as exc:
            logger.warning("Could not write equity_curve.png: %s", exc)
