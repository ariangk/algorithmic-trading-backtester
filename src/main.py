"""Command-line entry point for single-year and walk-forward backtests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.backtesting.backtester import Backtester
from src.config import apply_test_year, load_config
from src.utils.logger import setup_logging

logger = logging.getLogger(__name__)

def parse_args() -> argparse.Namespace:
    """Parse command-line options for single and multi-year runs."""
    parser = argparse.ArgumentParser(description="Regime trading bot backtester")
    parser.add_argument("--config", default="config/config.yaml", help="Path to the YAML configuration file.")
    parser.add_argument("--year", type=int, default=None, help="Single test year. Overrides config research.test_year and derives warmup/start/end dates.")
    parser.add_argument("--walk-forward", nargs=2, type=int, metavar=("START_YEAR", "END_YEAR"), default=None, help="Run one regime backtest per calendar year and write reports/walk_forward/walk_forward_summary.csv.")
    parser.add_argument("--reports-dir", default="reports/backtest", help="Directory where backtest reports should be written.")
    parser.add_argument("--log-file", default="logs/trading_bot.log", help="Path to the log file.")
    return parser.parse_args()

def main() -> None:
    """Load configuration and dispatch the requested backtest mode."""
    args = parse_args()
    setup_logging(args.log_file)
    logger.info("Regime backtester started: year=%s walk_forward=%s config=%s", args.year, args.walk_forward, args.config)

    if args.walk_forward is not None:
        run_walk_forward(args)
        return

    config = load_config(Path(args.config), year_override=args.year)
    report = Backtester(config, reports_dir=args.reports_dir).run()
    print_report("Regime Backtest Performance Report", report.as_dict())

def run_walk_forward(args: argparse.Namespace) -> None:
    """Run independent yearly simulations and write a combined summary."""
    start_year, end_year = args.walk_forward

    if start_year > end_year:
        raise ValueError("--walk-forward START_YEAR END_YEAR requires START_YEAR <= END_YEAR.")

    base_config = load_config(Path(args.config), year_override=args.year)
    rows: list[dict[str, object]] = []
    output_root = Path("reports/walk_forward")
    output_root.mkdir(parents=True, exist_ok=True)

    for year in range(start_year, end_year + 1):
        year_config = apply_test_year(base_config, year)
        year_reports_dir = output_root / str(year) / "regime"
        logger.info("Walk-forward year started: %s", year)
        report = Backtester(year_config, reports_dir=year_reports_dir).run()
        metrics = report.as_dict()
        benchmarks = metrics.get("benchmarks", {}) if isinstance(metrics.get("benchmarks", {}), dict) else {}
        equal_weight = benchmarks.get("equal_weight_configured_assets", {}) if isinstance(benchmarks, dict) else {}
        spy = benchmarks.get("buy_and_hold_SPY", {}) if isinstance(benchmarks, dict) else {}
        trades_summary = trade_summary(year_reports_dir / "trades.csv")
        rows.append({"year": year, "strategy_mode": "regime", "total_return": metrics.get("total_return"), "cagr": metrics.get("cagr"), "max_drawdown": metrics.get("max_drawdown"), "sharpe_ratio": metrics.get("sharpe_ratio"),
                     "sortino_ratio": metrics.get("sortino_ratio"), "calmar_ratio": metrics.get("calmar_ratio"), "exposure": metrics.get("exposure"), "number_of_trades": metrics.get("number_of_trades"), "rejected_orders_count": metrics.get("rejected_orders_count"),
                     "equal_weight_return": equal_weight.get("total_return") if isinstance(equal_weight, dict) else None, "equal_weight_max_drawdown": equal_weight.get("max_drawdown") if isinstance(equal_weight, dict) else None, 
                     "bot_minus_equal_weight": (metrics.get("total_return") or 0) - (equal_weight.get("total_return") or 0) if isinstance(equal_weight, dict) else None,
                     "spy_return": spy.get("total_return") if isinstance(spy, dict) else None, "spy_max_drawdown": spy.get("max_drawdown") if isinstance(spy, dict) else None, **trades_summary, "reports_dir": str(year_reports_dir)})

    summary = pd.DataFrame(rows)
    summary_path = output_root / "walk_forward_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"\nWalk-forward summary written to: {summary_path}")
    print(summary.to_string(index=False))

def trade_summary(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    
    trades = pd.read_csv(path)

    if trades.empty or "side" not in trades.columns:
        return {}
    
    closed = trades[trades["side"].astype(str) == "SELL"].copy()

    if closed.empty or "realized_pnl" not in closed.columns:
        return {}
    
    closed["realized_pnl"] = pd.to_numeric(closed["realized_pnl"], errors="coerce").fillna(0.0)
    by_asset = closed.groupby("asset")["realized_pnl"].sum().sort_values() if "asset" in closed.columns else pd.Series(dtype=float)
    by_strategy = closed.groupby("strategy_name")["realized_pnl"].sum() if "strategy_name" in closed.columns else pd.Series(dtype=float)
    return {"best_asset": str(by_asset.index[-1]) if not by_asset.empty else "", "best_asset_pnl": float(by_asset.iloc[-1]) if not by_asset.empty else 0.0, "worst_asset": str(by_asset.index[0]) if not by_asset.empty else "",
            "worst_asset_pnl": float(by_asset.iloc[0]) if not by_asset.empty else 0.0, "trend_following_pnl": float(by_strategy.get("trend_following_v1", 0.0)) if not by_strategy.empty else 0.0}


def print_report(title: str, values: dict[str, object]) -> None:
    print(f"\n=== {title} ===")

    for key, value in values.items():
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

if __name__ == "__main__":
    main()
