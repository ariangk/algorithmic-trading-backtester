"""Position replacement decisions, reservations and diagnostic records."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable

import pandas as pd

from src.config import AppConfig
from src.events.events import MarketDataEvent, SignalDirection, SignalEvent, OrderEvent
from src.portfolio.portfolio import Portfolio

if TYPE_CHECKING:
    from src.risk.risk_manager import RiskManager

logger = logging.getLogger(__name__)

class PositionReplacementManager:
    """Manages position replacement logic for the backtester.
    
    This includes deciding if a new signal should replace an existing weak position, handling the reservations of replacement buys and tracking metrics for reporting.
    """

    def __init__(self, config: AppConfig, portfolio: Portfolio, risk_manager: RiskManager, market_prices: dict[str, float], queue_order_callback: Callable[[OrderEvent | None], bool], last_events_by_symbol: dict[str, MarketDataEvent]) -> None:
        """Initialize the replacement manager.
        
        Args:
            config: Application configuration.
            portfolio: The portfolio state.
            risk_manager: The risk manager instance for evaluating signals.
            market_prices: Dictionary of current market prices.
            queue_order_callback: Callback to queue an order in the backtester.
            last_events_by_symbol: Dictionary mapping symbols to their latest MarketDataEvent.
        """
        self.config = config
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self.market_prices = market_prices
        self.queue_order_callback = queue_order_callback
        self.last_events_by_symbol = last_events_by_symbol

        # State tracking
        self.replacement_count_by_month: dict[tuple[int, int], int] = {}
        self.same_risk_group_replacement_count_by_month: dict[tuple[int, int], int] = {}
        self.reservations_by_exit_symbol: dict[str, dict[str, object]] = {}

        # Reporting records
        self.decision_records: list[dict[str, object]] = []
        self.blocked_by_slot_records: list[dict[str, object]] = []
        self.risk_cap_blocked_records: list[dict[str, object]] = []

    def queue_replacement(self, candidate: SignalEvent, event: MarketDataEvent, score: float, rank: int, same_risk_group: str | None = None, replacement_type: str = "slot") -> bool:
        """Reserve a stronger candidate and queue the weakest position's exit."""
        if not self.config.portfolio_selection.enable_position_replacement:
            return False
        
        month_key = (event.timestamp.year, event.timestamp.month)
        is_same_group_replacement = replacement_type == "risk_group" and same_risk_group is not None

        if is_same_group_replacement and not self.config.portfolio_selection.same_risk_group_replacement_enabled:
            self.record_decision(candidate, event, score, rank, "same_risk_group_replacement_disabled", None, None, replacement_type)
            return False
        
        if is_same_group_replacement:
            if self.same_risk_group_replacement_count_by_month.get(month_key, 0) >= self.config.portfolio_selection.same_risk_group_replacement_max_per_month:
                self.record_decision(candidate, event, score, rank, "same_risk_group_monthly_limit_reached", None, None, replacement_type)
                return False
            
        if not (is_same_group_replacement and self.config.portfolio_selection.same_risk_group_ignore_global_monthly_limit):
            if self.replacement_count_by_month.get(month_key, 0) >= self.config.portfolio_selection.max_replacements_per_month:
                self.record_decision(candidate, event, score, rank, "monthly_replacement_limit_reached", None, None, replacement_type)
                return False
            
        weakest = self.weakest_position(event.timestamp, same_risk_group=same_risk_group)

        if weakest is None:
            self.record_decision(candidate, event, score, rank, "no_replaceable_position", None, None, replacement_type)
            return False
        
        weakest_symbol, weakest_score = weakest
        required_margin = (self.config.portfolio_selection.same_risk_group_replacement_score_margin
                           if is_same_group_replacement 
                           else self.config.portfolio_selection.replacement_score_margin)
        
        if score < weakest_score + required_margin:
            self.record_decision(candidate, event, score, rank, "score_margin_too_small", weakest_symbol, weakest_score, replacement_type)
            return False
        
        position = self.portfolio.get_position(weakest_symbol)

        if position is None:
            self.record_decision(candidate, event, score, rank, "weakest_position_missing", weakest_symbol, weakest_score, replacement_type)
            return False
        
        exit_signal = SignalEvent(timestamp=event.timestamp, symbol=weakest_symbol, direction=SignalDirection.EXIT, 
                                  reason=f"position_replacement_exit:type={replacement_type}:new={candidate.symbol}:score={score:.4f}:old_score={weakest_score:.4f}", 
                                  strategy_name=position.strategy_name, signal_id=position.entry_signal_id, 
                                  metadata={"exit_reason": "position_replacement_exit", "replacement_order": True, "replacement_type": replacement_type, "replacement_candidate_symbol": candidate.symbol, 
                                            "replacement_candidate_score": float(score), "replacement_candidate_rank": int(rank), "replaced_position_score": float(weakest_score), "signal_timestamp": event.timestamp.isoformat()})
        order = self.risk_manager.evaluate_signal(exit_signal, self.portfolio, event, self.market_prices)
        queued = self.queue_order_callback(order)

        if queued:
            self.replacement_count_by_month[month_key] = self.replacement_count_by_month.get(month_key, 0) + 1

            if is_same_group_replacement:
                self.same_risk_group_replacement_count_by_month[month_key] = self.same_risk_group_replacement_count_by_month.get(month_key, 0) + 1

            self.reservations_by_exit_symbol[weakest_symbol] = {"candidate": candidate, "candidate_event_timestamp": event.timestamp, "score": float(score), "rank": int(rank),
                                                                "old_symbol": weakest_symbol, "old_score": float(weakest_score), "replacement_type": replacement_type, "same_risk_group": same_risk_group or ""}
            self.record_decision(candidate, event, score, rank, "reserved_exit_and_followup_buy", weakest_symbol, weakest_score, replacement_type)
            logger.info("Position replacement reserved: sell=%s old_score=%.4f candidate=%s new_score=%.4f type=%s group=%s", 
                        weakest_symbol, weakest_score, candidate.symbol, score, replacement_type, same_risk_group)
        else:
            self.record_decision(candidate, event, score, rank, "exit_order_not_queued", weakest_symbol, weakest_score, replacement_type)

        return queued

    def weakest_position(self, timestamp, same_risk_group: str | None = None) -> tuple[str, float] | None:
        candidates: list[tuple[str, float]] = []

        for symbol, position in self.portfolio.positions.items():
            if self.holding_bars(position, timestamp) < self.config.portfolio_selection.min_holding_bars_before_replacement:
                continue

            if same_risk_group is not None and self.config.risk_group_by_symbol.get(symbol, "unknown") != same_risk_group:
                continue

            candidates.append((symbol, self.replacement_score(symbol, position, timestamp)))

        if not candidates:
            return None
        
        return min(candidates, key=lambda item: item[1])

    def replacement_score(self, symbol: str, position, timestamp) -> float:
        """Return the score used for replacement decisions.

        Entry scores are useful at order time but become stale during long holds.
        Without an age adjustment, a position that entered with a very high score
        can block stronger fresh signals weeks later.  The age penalty keeps
        same-risk-group replacement focused on current opportunity cost without
        raising the risk-group cap.
        """
        score = float(position.entry_score or 0.0)

        if not self.config.portfolio_selection.use_aged_replacement_scores:
            return score
        
        bars = self.holding_bars(position, timestamp)
        penalty = min(float(self.config.portfolio_selection.replacement_score_age_penalty_cap), max(0, bars) * float(self.config.portfolio_selection.replacement_score_age_penalty_per_bar))
        return max(score - penalty, -999.0)

    def record_decision(self, candidate: SignalEvent, event: MarketDataEvent, score: float, rank: int,
                        decision: str, old_symbol: str | None, old_score: float | None, replacement_type: str) -> None:
        old_position = self.portfolio.get_position(old_symbol) if old_symbol else None
        old_price = self.market_prices.get(old_symbol, old_position.average_price) if old_symbol and old_position else None
        old_unrealized_pct = None

        if old_position is not None and old_price and old_position.average_price > 0:
            old_unrealized_pct = float(old_price / old_position.average_price - 1.0)

        self.decision_records.append({"timestamp": event.timestamp, "new_asset": candidate.symbol, "new_score": float(score), "new_rank": int(rank), "old_asset": old_symbol or "", 
                                      "old_score": old_score, "old_unrealized_pct": old_unrealized_pct, "score_margin": None if old_score is None else float(score - old_score),
                                      "replacement_type": replacement_type, "decision": decision, "new_buy_reserved": decision == "reserved_exit_and_followup_buy", "new_buy_queued_after_sell": False,
                                      "new_buy_cancelled_before_fill": False, "same_risk_group": self.config.risk_group_by_symbol.get(candidate.symbol, "unknown")})

    @staticmethod
    def holding_bars(position, timestamp) -> int:
        if not position.entry_timestamp:
            return 999999
        
        entry_timestamp = pd.Timestamp(position.entry_timestamp).to_pydatetime()
        return max((timestamp.date() - entry_timestamp.date()).days, 0)

    def record_slot_block(self, signal: SignalEvent, event: MarketDataEvent, score: float, rank: int, replacement_queued: bool, blocked_reason: str = "entry_not_selected_no_position_slot") -> None:
        if not self.config.portfolio_selection.blocked_by_slot_report_enabled:
            return
        
        held = [f"{symbol}:{self.replacement_score(symbol, position, event.timestamp):.4f}"
                for symbol, position in sorted(self.portfolio.positions.items())]
        weakest = self.weakest_position(event.timestamp)
        self.blocked_by_slot_records.append({"timestamp": event.timestamp, "blocked_asset": signal.symbol, "blocked_score": float(score), "blocked_rank": int(rank), "blocked_reason": blocked_reason, "market_risk_state": signal.metadata.get("market_risk_state"), 
                                             "regime": signal.metadata.get("current_regime"), "held_assets": "|".join(sorted(self.portfolio.positions.keys())), "held_scores": "|".join(held), "weakest_held_asset": weakest[0] if weakest else "", 
                                             "weakest_held_score": weakest[1] if weakest else None, "would_replace": bool(weakest and score >= weakest[1] + self.config.portfolio_selection.replacement_score_margin), "replacement_queued": bool(replacement_queued)})

    def rejected_risk_group(self, symbol: str) -> str | None:
        if not self.risk_manager.rejections:
            return None
        
        latest = self.risk_manager.rejections[-1]

        if latest.symbol != symbol or latest.reason != "max_risk_group_pct_exceeded":
            return None
        
        text = str(latest.relevant_risk_limit or "")
        parts = text.split(":")

        if len(parts) >= 2 and parts[0] == "max_risk_group_pct":
            return parts[1]
        
        return self.config.risk_group_by_symbol.get(symbol)

    def record_risk_block(self, signal: SignalEvent, event: MarketDataEvent, score: float, rank: int, group: str | None, replacement_queued: bool) -> None:
        group_name = group or self.config.risk_group_by_symbol.get(signal.symbol, "unknown")
        held_in_group = []
        weakest_symbol = ""
        weakest_score = None

        for symbol, position in self.portfolio.positions.items():
            if self.config.risk_group_by_symbol.get(symbol, "unknown") != group_name:
                continue

            pos_score = self.replacement_score(symbol, position, event.timestamp)
            held_in_group.append(f"{symbol}:{pos_score:.4f}")

            if weakest_score is None or pos_score < weakest_score:
                weakest_symbol = symbol
                weakest_score = pos_score

        self.risk_cap_blocked_records.append({"timestamp": event.timestamp, "blocked_asset": signal.symbol, "blocked_score": float(score), "blocked_rank": int(rank), 
                                              "risk_group": group_name, "held_assets_in_group": "|".join(held_in_group), "weakest_asset_in_group": weakest_symbol, "weakest_group_score": weakest_score,
                                              "would_replace_within_group": bool(weakest_score is not None and score >= weakest_score + self.config.portfolio_selection.same_risk_group_replacement_score_margin),
                                              "replacement_queued": bool(replacement_queued), "market_risk_state": signal.metadata.get("market_risk_state"), "regime": signal.metadata.get("current_regime")})

    def queue_reserved_buy(self, exit_symbol: str, fill_timestamp, rejection_reason: Callable[[str], str | None] = lambda _: None) -> tuple[bool, OrderEvent | None]:
        """Queue the reserved candidate after its replacement sale is filled."""
        reservation = self.reservations_by_exit_symbol.pop(exit_symbol, None)

        if not reservation:
            return False, None
        
        candidate = reservation.get("candidate")

        if not isinstance(candidate, SignalEvent):
            return False, None
        
        if self.portfolio.has_position(candidate.symbol):
            self.set_buy_result(reservation, False, "candidate_position_already_exists")
            return False, None
        
        event = self.last_events_by_symbol.get(candidate.symbol)

        if event is None:
            self.set_buy_result(reservation, False, "candidate_market_event_missing")
            return False, None
        
        metadata = dict(candidate.metadata)
        metadata["replacement_buy"] = True
        metadata["replacement_order"] = True
        metadata["replacement_type"] = reservation.get("replacement_type", "")
        metadata["replacement_old_symbol"] = exit_symbol
        replacement_signal = SignalEvent(timestamp=pd.Timestamp(fill_timestamp).to_pydatetime(), symbol=candidate.symbol, direction=candidate.direction, reason=f"replacement_buy_after_exit:old={exit_symbol}:type={reservation.get('replacement_type', '')}",
                                         suggested_stop_price=candidate.suggested_stop_price, strength=candidate.strength, metadata=metadata, strategy_name=candidate.strategy_name, signal_id=candidate.signal_id)
        order = self.risk_manager.evaluate_signal(replacement_signal, self.portfolio, event, self.market_prices)
        queued = self.queue_order_callback(order)
        self.set_buy_result(reservation, queued, "queued" if queued else rejection_reason(candidate.symbol) or "risk_or_queue_rejected")
        return queued, order

    def set_buy_result(self, reservation: dict[str, object], queued: bool, reason: str) -> None:
        for row in reversed(self.decision_records):
            if(row.get("new_asset") == getattr(reservation.get("candidate"), "symbol", None) and row.get("old_asset") == reservation.get("old_symbol")
               and row.get("new_rank") == reservation.get("rank") and row.get("decision") == "reserved_exit_and_followup_buy"):
                row["new_buy_queued_after_sell"] = bool(queued)
                row["new_buy_result"] = reason
                return

    def cancel_pending_buy(self, order: OrderEvent, reason: str) -> None:
        if not (order.metadata.get("replacement_buy") or order.metadata.get("replacement_order")):
            return
        
        old_symbol = order.metadata.get("replacement_old_symbol", "")
        
        for row in reversed(self.decision_records):
            if row.get("new_asset") == order.symbol and (not old_symbol or row.get("old_asset") == old_symbol):
                row["new_buy_result"] = reason
                row["new_buy_cancelled_before_fill"] = True
                return
