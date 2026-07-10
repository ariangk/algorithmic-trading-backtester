"""YAML configuration loading, type conversion and validation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints
from dataclasses import fields, is_dataclass, replace
import math
import types
import yaml

from src.config.models import (AppConfig, AssetConfig, BacktestConfig, ExecutionConfig, ExecutionSafetyConfig, MarketFilterConfig, PortfolioSelectionConfig, 
                               RegimeDetectionConfig, ResearchWindowConfig, RiskConfig, SpreadModelConfig, StrategyConfig, SUPPORTED_TIMEFRAMES, PERIODS_PER_YEAR_BY_TIMEFRAME)

def load_config(config_path: str | Path = "config/config.yaml", year_override: int | None = None) -> AppConfig:
    """Load, normalize and validate a YAML configuration file."""
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    config = parse_config(raw)

    if year_override is not None:
        config = apply_test_year(config, year_override)

    validate_config(config)
    return config

def parse_config(raw: dict[str, Any]) -> AppConfig:
    execution_raw = raw["execution"]
    spread_raw = execution_raw.get("spread_model", {}) or {}
    spread_pct = float(execution_raw.get("spread_pct", spread_raw.get("spread_pct", 0.0)))
    execution = dataclass_from_mapping(ExecutionConfig, execution_raw, overrides={"spread_pct": spread_pct, "spread_model": dataclass_from_mapping(SpreadModelConfig, spread_raw, overrides={"spread_pct": spread_pct})})
    risk_raw = raw["risk"]
    risk = dataclass_from_mapping(RiskConfig, risk_raw, overrides={"stop_loss_cooldown_bars": int(risk_raw.get("stop_loss_cooldown_bars", raw.get("strategy", {}).get("cooldown_after_stop_loss_bars", 10)))})
    research_raw = raw.get("research", {}) or {}
    research_window = dataclass_from_mapping(ResearchWindowConfig, research_raw)
    raw_start_date = str(raw["start_date"])
    raw_end_date = str(raw["end_date"])
    raw_data_start_date = str(raw.get("data_start_date") or raw_start_date)
    validate_dates(raw_start_date, raw_end_date, "start_date", "end_date")

    if research_window.auto_apply and research_window.test_year is not None:
        raw_data_start_date, raw_start_date, raw_end_date = dates_for_test_year(research_window.test_year, research_window.warmup_years)

    backtest_raw = raw.get("backtest", {}) or {}
    data_start_date = str(raw.get("data_start_date") or backtest_raw.get("data_start_date") or raw_data_start_date)

    if research_window.auto_apply and research_window.test_year is not None:
        data_start_date = raw_data_start_date

    backtest = dataclass_from_mapping(BacktestConfig, backtest_raw, overrides={"data_start_date": data_start_date})
    regime_raw = raw.get("regime_detection", raw.get("regime_detection_future", {})) or {}
    regime_detection = dataclass_from_mapping(RegimeDetectionConfig, regime_raw, aliases={"regime_confirmation_bars": ("min_regime_bars",), "min_regime_confidence": ("confidence_threshold",)})
    portfolio_selection = dataclass_from_mapping(PortfolioSelectionConfig, raw.get("portfolio_selection", {}) or {},
                                                 overrides={"disabled_symbols": [str(symbol).upper() for symbol in (raw.get("portfolio_selection", {}) or {}).get("disabled_symbols", [])]})
    market_filter = dataclass_from_mapping(MarketFilterConfig, raw.get("market_filter", {}) or {})
    execution_safety = dataclass_from_mapping(ExecutionSafetyConfig, raw.get("execution_safety", {}) or {})

    return AppConfig(initial_cash=float(raw["initial_cash"]), base_currency=str(raw["base_currency"]), default_timeframe=str(raw["default_timeframe"]), data_start_date=data_start_date,
                     start_date=raw_start_date, end_date=raw_end_date, risk_free_rate=float(raw.get("risk_free_rate", 0.0)), assets=[dataclass_from_mapping(AssetConfig, asset) for asset in raw.get("assets", [])],
                     strategy=dataclass_from_mapping(StrategyConfig, raw["strategy"], aliases={"cooldown_after_losing_stop_bars": ("cooldown_after_stop_loss_bars",)}), risk=risk, execution=execution, 
                     backtest=backtest, research_window=research_window, portfolio_selection=portfolio_selection, market_filter=market_filter, execution_safety=execution_safety, regime_detection=regime_detection, raw=raw)

def dataclass_from_mapping(model: type, values: dict[str, Any], *, aliases: dict[str, tuple[str, ...]] | None = None, overrides: dict[str, Any] | None = None):
    if not is_dataclass(model):
        raise TypeError(f"{model!r} is not a dataclass type.")
    
    aliases = aliases or {}
    overrides = overrides or {}
    hints = get_type_hints(model)
    kwargs: dict[str, Any] = {}

    for item in fields(model):
        if not item.init:
            continue

        if item.name in overrides:
            kwargs[item.name] = overrides[item.name]
            continue

        source = next((name for name in (item.name, *aliases.get(item.name, ())) if name in values), None)

        if source is not None:
            kwargs[item.name] = coerce_value(values[source], hints[item.name])

    return model(**kwargs)

def coerce_value(value: Any, annotation: Any) -> Any:
    if value is None:
        return None
    
    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in {types.UnionType, Union}:
        target = next((arg for arg in args if arg is not type(None)), Any)
        return coerce_value(value, target)
    
    if origin is list:
        subtype = args[0] if args else Any
        return [coerce_value(item, subtype) for item in value]
    
    if origin is dict:
        key_type, value_type = args if len(args) == 2 else (Any, Any)
        return {coerce_value(key, key_type): coerce_value(item, value_type) for key, item in (value or {}).items()}
    
    if annotation in {str, int, float, bool}:
        return annotation(value)
    
    return value

def validate_config(config: AppConfig) -> None:
    """Validate all safety-critical settings before any engine is started.

    The validator intentionally fails fast, never enables leverage/shorting and never ignores invalid cost/risk values.
    """
    if config.default_timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {config.default_timeframe!r}")
    
    if config.execution.execute_signals_on not in {"next_open", "next_close"}:
        raise ValueError("execution.execute_signals_on must be 'next_open' or 'next_close'.")
    
    if config.execution.spread_model.type != "fixed_pct":
        raise ValueError("Phase 7 supports execution.spread_model.type='fixed_pct' only.")

    validate_dates(config.start_date, config.end_date, "start_date", "end_date")
    validate_dates(config.data_start_date, config.end_date, "data_start_date", "end_date")

    if parse_date(config.data_start_date, "data_start_date") > parse_date(config.start_date, "start_date"):
        raise ValueError("data_start_date must be earlier than or equal to start_date.")
    
    validate_backtest(config.backtest)
    validate_finite("initial_cash", config.initial_cash)
    validate_finite("risk_free_rate", config.risk_free_rate)

    if not config.assets:
        raise ValueError("At least one asset must be configured.")
    
    symbols = [asset.symbol for asset in config.assets]

    if any(not symbol or not symbol.strip() for symbol in symbols):
        raise ValueError("Asset symbols must be non-empty strings.")
    
    if len(set(symbols)) != len(symbols):
        raise ValueError("Asset symbols must be unique.")
    
    validate_fields(config, "", positive=("initial_cash",))
    validate_fields(config.risk, "risk.", positive=("max_positions", "max_consecutive_data_errors", "min_price"))

    for state, value in config.risk.max_positions_by_market_state.items():
        if value < 0:
            raise ValueError(f"risk.max_positions_by_market_state[{state}] must be >= 0.")
        
    if config.execution.spread_pct > config.risk.max_spread_pct:
        raise ValueError("execution.spread_pct must not exceed risk.max_spread_pct.")
    
    validate_fields(config.risk, "", percentages=("max_position_size_pct", "max_risk_per_trade_pct", "max_daily_loss_pct", "max_total_drawdown_pct", "max_asset_class_pct", "max_spread_pct", "max_volatility_pct"))
    validate_fields(config.execution, "", percentages=("commission_pct", "slippage_pct", "spread_pct"))

    for group, value in config.risk.max_risk_group_pct.items():
        validate_pct(f"max_risk_group_pct[{group}]", value)

    for state, limits in config.risk.max_risk_group_pct_by_market_state.items():
        for group, value in limits.items():
            validate_pct(f"max_risk_group_pct_by_market_state[{state}][{group}]", value)

    for state, value in config.risk.target_asset_volatility_pct_by_market_state.items():
        validate_pct(f"target_asset_volatility_pct_by_market_state[{state}]", value)

    for symbol, exposures in config.risk.risk_exposure_map.items():
        if symbol not in config.symbols:
            raise ValueError(f"risk.risk_exposure_map contains unknown symbol: {symbol}")
        
        total = 0.0

        for group, value in exposures.items():
            validate_pct(f"risk_exposure_map[{symbol}][{group}]", value)
            total += value

        if total <= 0 or total > 1.000001:
            raise ValueError(f"risk.risk_exposure_map[{symbol}] weights must sum to >0 and <=1.")
        
    validate_fields(config.risk, "", percentages=("target_asset_volatility_pct", "min_position_size_pct", "reduce_position_size_at_drawdown_pct", "position_size_multiplier_when_reduced", "stop_new_entries_at_drawdown_pct"))
    
    if config.risk.min_position_size_pct > config.risk.max_position_size_pct:
        raise ValueError("risk.min_position_size_pct must be <= max_position_size_pct.")
    
    if config.risk.reduce_position_size_at_drawdown_pct > config.risk.stop_new_entries_at_drawdown_pct:
        raise ValueError("risk.reduce_position_size_at_drawdown_pct must be <= stop_new_entries_at_drawdown_pct.")
    
    if config.risk.stop_loss_cooldown_bars < 0:
        raise ValueError("risk.stop_loss_cooldown_bars must be >= 0.")
    
    validate_research(config.research_window)
    validate_selection(config.portfolio_selection)
    validate_market_filter(config.market_filter)
    validate_execution_safety(config.execution_safety)
    validate_strategy(config.strategy)
    validate_regime(config.regime_detection)

def dates_for_test_year(year: int, warmup_years: int) -> tuple[str, str, str]:
    if year < 1900 or year > 2100:
        raise ValueError("research.test_year/--year must be a realistic calendar year.")
    
    if warmup_years < 0:
        raise ValueError("research.warmup_years must be >= 0.")
    
    data_start_year = year - warmup_years
    return f"{data_start_year:04d}-01-01", f"{year:04d}-01-01", f"{year:04d}-12-31"


def apply_test_year(config: AppConfig, year: int) -> AppConfig:
    """Derive warmup and reporting dates for one calendar year."""
    data_start_date, start_date, end_date = dates_for_test_year(year, config.research_window.warmup_years)
    return replace(config, data_start_date=data_start_date, start_date=start_date, end_date=end_date, backtest=replace(config.backtest, data_start_date=data_start_date), research_window=replace(config.research_window, test_year=year, auto_apply=True))

def validate_research(config: ResearchWindowConfig) -> None:
    if config.warmup_years < 0:
        raise ValueError("research.warmup_years must be >= 0.")
    
    if config.test_year is not None:
        dates_for_test_year(config.test_year, config.warmup_years)

def validate_selection(config: PortfolioSelectionConfig) -> None:
    if config.ranking_method != "risk_adjusted_momentum":
        raise ValueError("portfolio_selection.ranking_method must be 'risk_adjusted_momentum'.")
    
    validate_fields(config, "portfolio_selection.", positive=("max_new_entries_per_day", "momentum_normalizer", "ma_slope_normalizer", "volatility_normalizer"),
                    nonnegative=("max_replacements_per_month", "min_holding_bars_before_replacement", "replacement_score_age_penalty_per_bar", "replacement_score_age_penalty_cap"),
                    finite=("momentum_weight", "ma_slope_weight", "regime_confidence_weight", "signal_strength_weight", "volatility_penalty_weight", "market_risk_penalty_weight", "drawdown_penalty_weight", "concentration_penalty_weight", "replacement_score_margin", "min_score_for_full_size", "min_score_for_entry", "min_score_position_multiplier", "cross_sectional_weight"))
    
    for state, value in config.max_new_entries_per_day_by_market_state.items():
        if value < 0:
            raise ValueError(f"portfolio_selection.max_new_entries_per_day_by_market_state[{state}] must be >= 0.")
        
    allowed_cadences = {"daily", "weekly", "none", ""}

    for state, cadence in config.entry_cadence_by_market_state.items():
        if cadence not in allowed_cadences:
            raise ValueError(f"portfolio_selection.entry_cadence_by_market_state[{state}] has invalid value: {cadence}")
        
    for name, values in [("min_entry_score_by_asset_class", config.min_entry_score_by_asset_class), ("min_entry_score_by_risk_group", config.min_entry_score_by_risk_group)]:
        for key, value in values.items():
            validate_finite(f"portfolio_selection.{name}[{key}]", value)

def validate_strategy(config: StrategyConfig) -> None:
    validate_fields(config, "strategy.", positive=("short_sma_period", "long_sma_period", "momentum_period", "atr_period", "volatility_lookback", "min_history_bars", "atr_stop_multiplier",
                                                   "atr_trailing_stop_multiplier", "atr_trailing_stop_multiplier_tight", "max_annualized_volatility"),
                    nonnegative=("trailing_stop_activation_profit_atr", "trailing_stop_tighten_profit_atr", "cooldown_after_losing_stop_bars", "cooldown_after_profitable_stop_bars", "cooldown_after_stop_loss_bars"))
    
    if config.long_sma_period <= config.short_sma_period:
        raise ValueError("long_sma_period should be greater than short_sma_period.")
    
    if config.min_history_bars < config.long_sma_period:
        raise ValueError("min_history_bars should be at least long_sma_period.")
    
    if(config.use_two_stage_trailing_stop and config.atr_trailing_stop_multiplier_tight >= config.atr_trailing_stop_multiplier):
        raise ValueError("strategy.atr_trailing_stop_multiplier_tight should be tighter (smaller) than "
                         "atr_trailing_stop_multiplier, otherwise the second stage would loosen the stop.")
    
def validate_finite(name: str, value: float) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite numeric value.")

def parse_date(value: str, name: str) -> datetime:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO date string, e.g. 2024-01-01.") from exc

def validate_dates(start: str, end: str, start_name: str, end_name: str) -> None:
    start_dt = parse_date(start, start_name)
    end_dt = parse_date(end, end_name)

    if start_dt >= end_dt:
        raise ValueError(f"{start_name} must be earlier than {end_name}.")

def validate_regime(config: RegimeDetectionConfig) -> None:
    validate_fields(config,"regime_detection.", percentages=( "chaotic_entry_min_score", "chaotic_entry_min_score_recovery", "chaotic_position_size_multiplier", "sideways_trend_entry_min_score", "sideways_trend_entry_min_score_recovery", "sideways_position_size_multiplier"),
                    positive=("regime_confirmation_bars", "max_trade_volatility_pct"), nonnegative=("regime_switch_cooldown_bars", "trend_slope_threshold", "sideways_slope_threshold", "momentum_threshold", "max_range_width_pct"))
    
    if config.default_regime not in {"UP_TRENDING", "DOWN_TRENDING", "TRENDING", "SIDEWAYS", "CHAOTIC", "NO_TRADE"}:
        raise ValueError("regime_detection.default_regime must be UP_TRENDING, DOWN_TRENDING, TRENDING, SIDEWAYS, CHAOTIC, or NO_TRADE.")
    
    for name in ["regime_lookback", "trend_ma_lookback", "momentum_lookback", "volatility_lookback", "range_lookback"]:
        if getattr(config, name) <= 1:
            raise ValueError(f"regime_detection.{name} must be greater than 1.")
    
    if not 0 <= config.min_regime_confidence <= 1:
        raise ValueError("regime_detection.min_regime_confidence must be between 0 and 1.")
    
    if config.min_sideways_volatility_pct < 0 or config.max_sideways_volatility_pct <= 0:
        raise ValueError("regime_detection sideways volatility thresholds must be non-negative/positive.")
    
    if config.min_sideways_volatility_pct >= config.max_sideways_volatility_pct:
        raise ValueError("regime_detection.min_sideways_volatility_pct must be smaller than max_sideways_volatility_pct.")

def validate_backtest(config: BacktestConfig) -> None:
    if not isinstance(config.close_open_positions_on_end, bool):
        raise ValueError("backtest.close_open_positions_on_end must be a boolean.")
    
    if not isinstance(config.include_equal_weight_benchmark, bool):
        raise ValueError("backtest.include_equal_weight_benchmark must be a boolean.")
    
    if not isinstance(config.include_cash_benchmark, bool):
        raise ValueError("backtest.include_cash_benchmark must be a boolean.")
    
    if not isinstance(config.benchmark_symbols, list):
        raise ValueError("backtest.benchmark_symbols must be a list of symbols.")
    
    if any(not str(symbol).strip() for symbol in config.benchmark_symbols):
        raise ValueError("backtest.benchmark_symbols must contain non-empty symbols.")
    
    if config.end_liquidation_price not in {"last_close", "next_open"}:
        raise ValueError("backtest.end_liquidation_price must be 'last_close' or 'next_open'.")

def validate_market_filter(config: MarketFilterConfig) -> None:
    if config.long_sma_period <= 1 or config.short_sma_period <= 1 or config.breadth_sma_period <= 1:
        raise ValueError("market_filter SMA periods must be > 1.")
    
    validate_fields(config, "market_filter.", positive=("short_momentum_lookback",), nonnegative=("recovery_confirmation_bars", "risk_off_max_positions"), percentages=("min_breadth_for_risk_on", "recovery_breadth_threshold"))
    
    if not config.benchmark_symbols:
        raise ValueError("market_filter.benchmark_symbols must not be empty.")

def validate_execution_safety(config: ExecutionSafetyConfig) -> None:
    if not config.benchmark_open_gap_symbols:
        raise ValueError("execution_safety.benchmark_open_gap_symbols must not be empty.")
    
    if not all(str(symbol).strip() for symbol in config.benchmark_open_gap_symbols):
        raise ValueError("execution_safety.benchmark_open_gap_symbols must contain non-empty symbols.")
    
    if config.benchmark_open_gap_threshold_pct > 0:
        raise ValueError("execution_safety.benchmark_open_gap_threshold_pct should be <= 0 for downside gap checks.")

def validate_pct(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be >= 0.")
    
    if value > 1:
        raise ValueError(f"{name} must be <= 1. Use decimal format, e.g. 0.01 for 1%.")

def validate_fields(config: object, prefix: str, *, positive: tuple[str, ...] = (), nonnegative: tuple[str, ...] = (), finite: tuple[str, ...] = (), percentages: tuple[str, ...] = ()) -> None:
    for name in positive:
        if getattr(config, name) <= 0:
            raise ValueError(f"{prefix}{name} must be positive.")
        
    for name in nonnegative:
        if getattr(config, name) < 0:
            raise ValueError(f"{prefix}{name} must be >= 0.")
        
    for name in finite:
        validate_finite(f"{prefix}{name}", getattr(config, name))

    for name in percentages:
        validate_pct(f"{prefix}{name}", getattr(config, name))