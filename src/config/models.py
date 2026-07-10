"""Typed configuration models shared across the backtesting system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SUPPORTED_TIMEFRAMES = {"1d", "1h"}
PERIODS_PER_YEAR_BY_TIMEFRAME = {"1d": 252, "1h": 252 * 6}

@dataclass(frozen=True)
class ResearchWindowConfig:
    """Configuration for rolling research and backtest windows."""
    test_year: int | None = None
    warmup_years: int = 2
    auto_apply: bool = True

@dataclass(frozen=True)
class PortfolioSelectionConfig:
    """Configuration for signal ranking and portfolio selection limits."""
    enabled: bool = True
    max_new_entries_per_day: int = 2
    max_new_entries_per_day_by_market_state: dict[str, int] = field(default_factory=dict)
    entry_cadence_by_market_state: dict[str, str] = field(default_factory=dict)
    enable_position_replacement: bool = False
    replacement_score_margin: float = 0.25
    min_holding_bars_before_replacement: int = 20
    max_replacements_per_month: int = 2
    same_risk_group_replacement_enabled: bool = True
    same_risk_group_replacement_score_margin: float = 0.20
    same_risk_group_replacement_max_per_month: int = 2
    same_risk_group_ignore_global_monthly_limit: bool = True
    disabled_symbols: list[str] = field(default_factory=list)
    use_aged_replacement_scores: bool = True
    replacement_score_age_penalty_per_bar: float = 0.002
    replacement_score_age_penalty_cap: float = 0.35
    use_score_scaled_position_size: bool = True
    min_score_for_full_size: float = 0.55
    min_score_for_entry: float = 0.25
    min_score_position_multiplier: float = 0.50
    use_cross_sectional_rank: bool = True
    cross_sectional_weight: float = 0.30
    blocked_by_slot_report_enabled: bool = True
    min_entry_score_by_asset_class: dict[str, float] = field(default_factory=dict)
    min_entry_score_by_risk_group: dict[str, float] = field(default_factory=dict)
    ranking_method: str = "risk_adjusted_momentum"
    min_entry_score: float = -999.0
    momentum_weight: float = 0.40
    ma_slope_weight: float = 0.25
    regime_confidence_weight: float = 0.20
    signal_strength_weight: float = 0.05
    volatility_penalty_weight: float = 0.15
    momentum_normalizer: float = 0.25
    ma_slope_normalizer: float = 0.10
    volatility_normalizer: float = 0.80
    market_risk_penalty_weight: float = 0.25
    drawdown_penalty_weight: float = 0.20
    concentration_penalty_weight: float = 0.15

@dataclass(frozen=True)
class MarketFilterConfig:
    """Configuration for broad market risk filtering and crash protection."""
    enabled: bool = True
    benchmark_symbols: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    long_sma_period: int = 200
    short_sma_period: int = 50
    breadth_sma_period: int = 120
    min_breadth_for_risk_on: float = 0.50
    recovery_breadth_threshold: float = 0.35
    risk_off_max_positions: int = 2
    risk_off_allowed_risk_groups: list[str] = field(default_factory=lambda: ["gold", "bonds"])
    block_equity_entries_in_risk_off: bool = True
    use_short_term_crash_brake: bool = True
    short_momentum_lookback: int = 20
    short_momentum_threshold: float = -0.03
    benchmark_50sma_required: bool = True
    use_recovery_state: bool = True
    recovery_requires_positive_short_momentum: bool = True
    recovery_min_benchmark_short_momentum: float = 0.0
    recovery_requires_improving_breadth: bool = True
    recovery_confirmation_bars: int = 3
    require_market_state_stability_for_new_entries: bool = True
    min_risk_on_bars_before_equity_entry: int = 3
    min_recovery_bars_before_equity_entry: int = 4
    unstable_market_position_multiplier: float = 0.50

@dataclass(frozen=True)
class AssetConfig:
    """Configuration for a tradable asset."""
    symbol: str
    asset_class: str = "unknown"
    risk_group: str | None = None

    @property
    def effective_risk_group(self) -> str:
        return self.risk_group or self.asset_class or "unknown"

@dataclass(frozen=True)
class StrategyConfig:
    """Configuration for the main trend following strategy."""
    name: str
    short_sma_period: int
    long_sma_period: int
    momentum_period: int
    atr_period: int
    atr_stop_multiplier: float
    volatility_lookback: int
    max_annualized_volatility: float
    min_history_bars: int
    use_atr_trailing_stop: bool = True
    atr_trailing_stop_multiplier: float = 3.0
    trailing_stop_activation_profit_atr: float = 1.5
    use_two_stage_trailing_stop: bool = False
    atr_trailing_stop_multiplier_tight: float = 2.0
    trailing_stop_tighten_profit_atr: float = 3.5
    cooldown_after_stop_loss_bars: int = 10
    cooldown_after_losing_stop_bars: int = 10
    cooldown_after_profitable_stop_bars: int = 0

@dataclass(frozen=True)
class RegimeDetectionConfig:
    """Configuration for market regime detection and adaptive behavior."""
    enabled: bool = True
    regime_lookback: int = 40
    trend_ma_lookback: int = 20
    trend_slope_threshold: float = 0.03
    sideways_slope_threshold: float = 0.015
    momentum_lookback: int = 20
    momentum_threshold: float = 0.03
    volatility_lookback: int = 20
    min_sideways_volatility_pct: float = 0.03
    max_sideways_volatility_pct: float = 0.35
    max_trade_volatility_pct: float = 0.80
    range_lookback: int = 20
    max_range_width_pct: float = 0.25
    regime_confirmation_bars: int = 3
    regime_switch_cooldown_bars: int = 3
    min_regime_confidence: float = 0.55
    default_regime: str = "CHAOTIC"
    allow_high_score_entries_in_chaotic_when_market_risk_on: bool = True
    chaotic_entry_min_score: float = 0.60
    chaotic_entry_min_score_recovery: float = 0.30
    chaotic_position_size_multiplier: float = 0.50
    allow_trend_entries_in_sideways: bool = True
    sideways_trend_entry_min_score: float = 0.60
    sideways_trend_entry_min_score_recovery: float = 0.30
    sideways_position_size_multiplier: float = 0.50

    @property
    def required_history_bars(self) -> int:
        return max(self.regime_lookback, self.trend_ma_lookback * 2, self.momentum_lookback + 1, self.volatility_lookback + 1, self.range_lookback)

@dataclass(frozen=True)
class RiskConfig:
    """Configuration for position sizing and portfolio risk management."""
    max_positions: int
    max_position_size_pct: float
    max_risk_per_trade_pct: float
    max_daily_loss_pct: float
    max_total_drawdown_pct: float
    max_asset_class_pct: float
    max_risk_per_trade_pct_by_market_stability: dict[str, float] = field(default_factory=dict)
    max_positions_by_market_state: dict[str, int] = field(default_factory=dict)
    max_risk_group_pct: dict[str, float] = field(default_factory=dict)
    max_risk_group_pct_by_market_state: dict[str, dict[str, float]] = field(default_factory=dict)
    risk_exposure_map: dict[str, dict[str, float]] = field(default_factory=dict)
    use_volatility_targeting: bool = True
    volatility_targeting_mode: str = "adaptive"
    target_asset_volatility_pct: float = 0.20
    target_asset_volatility_pct_by_market_state: dict[str, float] = field(default_factory=dict)
    min_position_size_pct: float = 0.04
    use_drawdown_derisking: bool = True
    reduce_position_size_at_drawdown_pct: float = 0.08
    position_size_multiplier_when_reduced: float = 0.50
    stop_new_entries_at_drawdown_pct: float = 0.12
    stop_loss_cooldown_bars: int = 10
    max_consecutive_data_errors: int = 10
    min_price: float = 0.01
    max_spread_pct: float = 0.02
    max_volatility_pct: float = 0.80

@dataclass(frozen=True)
class SpreadModelConfig:
    """Configuration for simulating bid-ask spread costs."""
    type: str
    spread_pct: float

@dataclass(frozen=True)
class ExecutionConfig:
    """Configuration for execution timing and transaction costs."""
    execute_signals_on: str
    commission_pct: float
    slippage_pct: float
    spread_pct: float
    spread_model: SpreadModelConfig

@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for backtest runner and benchmarks."""
    data_start_date: str | None = None
    close_open_positions_on_end: bool = True
    benchmark_symbols: list[str] = field(default_factory=lambda: ["SPY"])
    include_equal_weight_benchmark: bool = True
    include_cash_benchmark: bool = True
    end_liquidation_price: str = "last_close"

@dataclass(frozen=True)
class ExecutionSafetyConfig:
    """Configuration for overnight gap risk and pending order cancellation."""
    cancel_pending_buys_if_prior_market_state_risk_off: bool = True
    cancel_pending_buys_if_benchmark_open_gap_down: bool = True
    benchmark_open_gap_symbols: list[str] = field(default_factory=lambda: ["SPY", "QQQ"])
    benchmark_open_gap_threshold_pct: float = -0.015
    allow_risk_off_buy_groups: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class AppConfig:
    """Main application configuration containing all settings."""
    initial_cash: float
    base_currency: str
    default_timeframe: str
    data_start_date: str
    start_date: str
    end_date: str
    risk_free_rate: float
    assets: list[AssetConfig]
    strategy: StrategyConfig
    risk: RiskConfig
    execution: ExecutionConfig
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    research_window: ResearchWindowConfig = field(default_factory=ResearchWindowConfig)
    portfolio_selection: PortfolioSelectionConfig = field(default_factory=PortfolioSelectionConfig)
    market_filter: MarketFilterConfig = field(default_factory=MarketFilterConfig)
    execution_safety: ExecutionSafetyConfig = field(default_factory=ExecutionSafetyConfig)
    regime_detection: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def symbols(self) -> list[str]:
        return [asset.symbol for asset in self.assets]

    @property
    def asset_class_by_symbol(self) -> dict[str, str]:
        return {asset.symbol: asset.asset_class for asset in self.assets}

    @property
    def risk_group_by_symbol(self) -> dict[str, str]:
        return {asset.symbol: asset.effective_risk_group for asset in self.assets}

    @property
    def periods_per_year(self) -> int:
        return PERIODS_PER_YEAR_BY_TIMEFRAME[self.default_timeframe]

    @property
    def selected_strategy_name(self) -> str:
        return "regime_router"