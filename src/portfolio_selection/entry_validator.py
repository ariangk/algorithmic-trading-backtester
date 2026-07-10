"""Entry limits, market checks and metadata enrichment for ranked signals."""

from __future__ import annotations

import logging

from src.config import AppConfig
from src.events.events import SignalEvent
from src.portfolio.portfolio import Portfolio
from src.risk.market_filter import MarketRiskFilter
from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)

class EntryValidator:
    """Validates entry signals based on capacity, risk filters, and cadences."""
    def __init__(self, config: AppConfig, portfolio: Portfolio, market_filter: MarketRiskFilter, risk_manager: RiskManager) -> None:
        self.config = config
        self.portfolio = portfolio
        self.market_filter = market_filter
        self.risk_manager = risk_manager
        self._last_entry_period_by_market_state: dict[str, tuple[int, int]] = {}

    def score_block(self, signal: SignalEvent, score: float) -> str | None:
        """Return the configured score-threshold rejection for an entry."""
        if signal.symbol.upper() in set(self.config.portfolio_selection.disabled_symbols):
            return f"entry_blocked_symbol_disabled:{signal.symbol}"
        
        regime = str(signal.metadata.get("current_regime", ""))

        if(regime == "SIDEWAYS" and self.config.regime_detection.allow_trend_entries_in_sideways):
            market_state = str(signal.metadata.get("market_risk_state", self.market_filter.state().state))
            min_score = (self.config.regime_detection.sideways_trend_entry_min_score_recovery
                         if market_state == "RISK_RECOVERY"
                         else self.config.regime_detection.sideways_trend_entry_min_score)
            
            if score < min_score:
                return "entry_blocked_sideways_score_below_min"
            
        risk_group = str(signal.metadata.get("risk_group", self.config.risk_group_by_symbol.get(signal.symbol, "unknown")))
        asset_class = self.config.asset_class_by_symbol.get(signal.symbol, "unknown")
        group_threshold = self.config.portfolio_selection.min_entry_score_by_risk_group.get(risk_group)

        if group_threshold is not None and score < group_threshold:
            return f"entry_blocked_risk_group_score_below_min:{risk_group}"
        
        class_threshold = self.config.portfolio_selection.min_entry_score_by_asset_class.get(asset_class)

        if class_threshold is not None and score < class_threshold:
            return f"entry_blocked_asset_class_score_below_min:{asset_class}"
        return None

    def entry_limit(self, market_state: str) -> int:
        configured = self.config.portfolio_selection.max_new_entries_per_day_by_market_state

        if market_state in configured:
            return max(0, int(configured[market_state]))
        return max(0, int(self.config.portfolio_selection.max_new_entries_per_day))

    def cadence_block(self, timestamp, market_state: str) -> str | None:
        cadence = self.config.portfolio_selection.entry_cadence_by_market_state.get(market_state, "daily")

        if cadence in {"", "daily"}:
            return None
        
        if cadence == "none":
            return f"entry_cadence_blocks_entries:{market_state}:none"
        
        if cadence == "weekly":
            period_key = (timestamp.isocalendar().year, timestamp.isocalendar().week)

            if self._last_entry_period_by_market_state.get(market_state) == period_key:
                return f"entry_cadence_blocks_entries:{market_state}:weekly"
            return None
        
        logger.warning("Unknown entry cadence %s for market_state=%s; falling back to daily", cadence, market_state)
        return None

    def record_entry_period(self, timestamp, market_state: str) -> None:
        cadence = self.config.portfolio_selection.entry_cadence_by_market_state.get(market_state, "daily")

        if cadence == "weekly":
            self._last_entry_period_by_market_state[market_state] = (timestamp.isocalendar().year, timestamp.isocalendar().week)

    def position_limit(self, market_state: str) -> int:
        configured = self.config.risk.max_positions_by_market_state

        if market_state in configured:
            return max(0, int(configured[market_state]))
        
        return self.config.risk.max_positions

    def size_multiplier(self, score: float) -> float:
        if not self.config.portfolio_selection.use_score_scaled_position_size:
            return 1.0
        
        full_score = self.config.portfolio_selection.min_score_for_full_size
        min_score = self.config.portfolio_selection.min_score_for_entry
        min_multiplier = self.config.portfolio_selection.min_score_position_multiplier

        if score >= full_score:
            return 1.0
        
        if score <= min_score:
            return min_multiplier
        
        span = max(full_score - min_score, 1e-9)
        scaled = (score - min_score) / span
        return min_multiplier + (1.0 - min_multiplier) * scaled

    def add_rank(self, signal: SignalEvent, score: float, rank: int) -> SignalEvent:
        metadata = dict(signal.metadata)
        metadata["entry_score"] = float(score)
        metadata["entry_rank"] = int(rank)
        multiplier = self.size_multiplier(score)

        if(metadata.get("current_regime") == "CHAOTIC" and self.market_filter.state().state == "RISK_ON" and self.config.regime_detection.allow_high_score_entries_in_chaotic_when_market_risk_on):
            multiplier *= self.config.regime_detection.chaotic_position_size_multiplier

        if(metadata.get("current_regime") == "SIDEWAYS" and self.config.regime_detection.allow_trend_entries_in_sideways):
            multiplier *= self.config.regime_detection.sideways_position_size_multiplier

        if not bool(metadata.get("market_state_stable_for_entry", True)):
            multiplier *= self.config.market_filter.unstable_market_position_multiplier
            metadata["unstable_market_position_multiplier"] = float(self.config.market_filter.unstable_market_position_multiplier)

        metadata["score_position_multiplier"] = float(multiplier)
        return SignalEvent(timestamp=signal.timestamp, symbol=signal.symbol, direction=signal.direction, reason=signal.reason, suggested_stop_price=signal.suggested_stop_price,
                           strength=signal.strength, metadata=metadata, strategy_name=signal.strategy_name, signal_id=signal.signal_id)

    def add_context(self, signal: SignalEvent, market_prices: dict[str, float]) -> SignalEvent:
        """Attach current market, drawdown and concentration data to a signal."""
        metadata = dict(signal.metadata)
        metadata.update(self.market_filter.state().as_metadata())
        stable, required_bars = self.market_is_stable(signal)
        metadata["market_state_stable_for_entry"] = bool(stable)
        metadata["market_state_required_bars_for_entry"] = int(required_bars)
        equity = self.portfolio.total_equity(market_prices)
        drawdown = self.risk_manager.current_total_drawdown(equity) if equity > 0 else 0.0
        metadata["portfolio_drawdown"] = drawdown
        metadata["current_positions_count"] = len(self.portfolio.positions)
        metadata["risk_group"] = self.config.risk_group_by_symbol.get(signal.symbol, "unknown")
        return SignalEvent(timestamp=signal.timestamp, symbol=signal.symbol, direction=signal.direction, reason=signal.reason, suggested_stop_price=signal.suggested_stop_price,
                           strength=signal.strength, metadata=metadata, strategy_name=signal.strategy_name, signal_id=signal.signal_id)

    def market_is_stable(self, signal: SignalEvent) -> tuple[bool, int]:
        if not self.config.market_filter.require_market_state_stability_for_new_entries:
            return True, 0
        
        state = self.market_filter.state()
        group = self.config.risk_group_by_symbol.get(signal.symbol, "unknown")

        if group in set(self.config.market_filter.risk_off_allowed_risk_groups):
            return True, 0
        
        run_bars = int(getattr(state, "state_run_bars", 0) or 0)

        if state.state == "RISK_ON":
            required = max(1, int(self.config.market_filter.min_risk_on_bars_before_equity_entry))
            return run_bars >= required, required
        
        if state.state == "RISK_RECOVERY":
            required = max(1, int(self.config.market_filter.min_recovery_bars_before_equity_entry))
            return run_bars >= required, required
        
        return True, 0

    def market_block(self, signal: SignalEvent) -> str | None:
        market_state = self.market_filter.state()

        if not self.config.market_filter.enabled:
            return None

        if signal.metadata.get("current_regime") == "CHAOTIC":
            if not self.config.regime_detection.allow_high_score_entries_in_chaotic_when_market_risk_on:
                return "entry_blocked_by_regime:CHAOTIC"
            
            score = float(signal.metadata.get("entry_score", -999.0))

            if market_state.state not in ("RISK_ON", "RISK_RECOVERY"):
                return "entry_blocked_chaotic_not_market_risk_on"
            
            min_score = (self.config.regime_detection.chaotic_entry_min_score_recovery
                         if market_state.state == "RISK_RECOVERY"
                         else self.config.regime_detection.chaotic_entry_min_score)
            
            if score < min_score:
                return "entry_blocked_chaotic_score_below_min"
            
            return None

        if market_state.state != "RISK_OFF" or market_state.is_risk_on:
            return None
        
        group = self.config.risk_group_by_symbol.get(signal.symbol, "unknown")
        
        if group in set(self.config.market_filter.risk_off_allowed_risk_groups):
            return None
        
        if self.config.market_filter.block_equity_entries_in_risk_off:
            return "entry_blocked_market_risk_off"
        
        return None