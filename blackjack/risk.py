"""Risk Manager, Kelly Sizing, Risk-of-Ruin, Insurance EV, Bust Odds,
and Close-Call Judgment Detector (inspired by TableSense architecture).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

from blackjack.engine import card_value, hand_total

# Variance of a single Blackjack hand (standard empirical ~1.32 units^2)
BJ_HAND_VARIANCE: float = 1.32


@dataclass
class RiskConfig:
    unit_cap_pct: float = 0.02      # Base unit <= 2% of bankroll
    max_bet_pct: float = 0.12       # Hard per-hand cap <= 12% of bankroll
    min_bet: float = 10.0
    max_bet: float = 200.0
    stop_loss_pct: float = 0.30     # Stop if down 30% from session start
    stop_win_pct: float = 0.60      # Lock profit if up 60% from session start
    max_hands: int = 200


def estimate_player_edge(true_count: float, base_house_edge: float = -0.0042) -> float:
    """Hi-Lo player edge estimate (~+0.50% per +1 True Count from S17 6-deck baseline)."""
    return base_house_edge + 0.005 * true_count


def compute_insurance_ev(shoe_counts: Sequence[int], payout_ratio: float = 2.0) -> Dict[str, Any]:
    """Exact shoe-aware Insurance EV per 1.0 unit of insurance wagered.

    At standard 2:1 insurance payout: EV = payout_ratio * P(10) - (1 - P(10)) = (payout_ratio + 1)*P(10) - 1.
    Profitable strictly when P(10) > 1 / (payout_ratio + 1) (i.e. > 33.33% at 2:1).
    """
    total = sum(shoe_counts[1:11])
    p_ten = (shoe_counts[10] / total) if total > 0 else (4.0 / 13.0)
    ev = payout_ratio * p_ten - (1.0 - p_ten)
    return {
        "p_dealer_ten": round(p_ten, 4),
        "insurance_ev": round(ev, 4),
        "recommended": "take" if ev > 0.0 else "decline",
        "breakeven_p_ten": round(1.0 / (payout_ratio + 1.0), 4),
    }


def compute_player_bust_prob(player_cards: Sequence[str], shoe_counts: Sequence[int]) -> float:
    """Exact probability that a single Hit busts the player's current hand."""
    tot, is_soft = hand_total(player_cards)
    if is_soft or tot <= 11:
        return 0.0
    if tot >= 21:
        return 1.0
    total = sum(shoe_counts[1:11])
    if total <= 0:
        probs = [0.0] + [1.0 / 13.0] * 9 + [4.0 / 13.0]
    else:
        probs = [0.0] + [shoe_counts[v] / total for v in range(1, 11)]
    bust_p = 0.0
    for v in range(1, 11):
        if tot + v > 21:
            bust_p += probs[v]
    return round(bust_p, 4)


def compute_kelly_and_ror(
    bankroll: float,
    true_count: float,
    cfg: RiskConfig = RiskConfig(),
) -> Dict[str, Any]:
    """Compute Kelly optimal bet, clamped Hi-Lo ramp bet, and Risk of Ruin."""
    edge = estimate_player_edge(true_count)
    base_unit = max(cfg.min_bet, min(25.0, round(bankroll * cfg.unit_cap_pct / 5.0) * 5.0))

    # Half-Kelly bet sizing (conservative casino bankroll management)
    kelly_frac = max(0.0, edge / BJ_HAND_VARIANCE)
    half_kelly_bet = round((0.5 * kelly_frac * bankroll) / 5.0) * 5.0

    # Count-based 1-8 unit ramp
    if true_count >= 4.0:
        mult = 8.0
    elif true_count >= 3.0:
        mult = 6.0
    elif true_count >= 2.0:
        mult = 4.0
    elif true_count >= 1.0:
        mult = 2.0
    else:
        mult = 1.0
    ramp_bet = base_unit * mult

    # Hard risk-manager clamping (never exceeds max_bet_pct of bankroll or cfg.max_bet)
    hard_cap = min(cfg.max_bet, max(cfg.min_bet, round(bankroll * cfg.max_bet_pct / 5.0) * 5.0))
    clamped_bet = max(cfg.min_bet, min(hard_cap, ramp_bet, bankroll))

    # Risk of Ruin approximation when playing with positive edge (else 100% asymptotic)
    if edge > 0.0005 and clamped_bet > 0:
        exponent = -2.0 * edge * bankroll / (BJ_HAND_VARIANCE * clamped_bet)
        ror = min(1.0, max(0.0, math.exp(max(-50.0, exponent))))
    else:
        ror = 1.0

    return {
        "estimated_edge_pct": round(edge * 100.0, 2),
        "base_unit": base_unit,
        "half_kelly_bet": max(cfg.min_bet, min(hard_cap, half_kelly_bet)),
        "recommended_bet": round(clamped_bet, 0),
        "hard_cap": round(hard_cap, 0),
        "risk_of_ruin_pct": round(ror * 100.0, 2),
    }


def check_session_guardrails(
    bankroll: float,
    starting_bankroll: float,
    hands_played: int,
    cfg: RiskConfig = RiskConfig(),
) -> Dict[str, Any]:
    """Check stop-loss, stop-win, and hand-limit guardrails."""
    stop_loss_floor = round(starting_bankroll * (1.0 - cfg.stop_loss_pct), 2)
    stop_win_ceiling = round(starting_bankroll * (1.0 + cfg.stop_win_pct), 2)
    status = "ACTIVE"
    reason = "Within risk guardrails"
    if bankroll <= stop_loss_floor:
        status = "STOP_LOSS_HIT"
        reason = f"Bankroll ${bankroll:.0f} hit stop-loss floor (${stop_loss_floor:.0f})"
    elif bankroll >= stop_win_ceiling:
        status = "STOP_WIN_HIT"
        reason = f"Bankroll ${bankroll:.0f} reached stop-win target (${stop_win_ceiling:.0f})"
    elif hands_played >= cfg.max_hands:
        status = "HAND_LIMIT_HIT"
        reason = f"Reached session cap ({cfg.max_hands} hands)"

    return {
        "status": status,
        "reason": reason,
        "stop_loss_floor": stop_loss_floor,
        "stop_win_ceiling": stop_win_ceiling,
        "max_hands": cfg.max_hands,
    }


def detect_close_call(
    ev_by_action: Dict[str, float],
    true_count: float,
    is_count_deviation: bool,
) -> Dict[str, Any]:
    """Detect TableSense-style borderline judgment spots where SLM escalation adds value."""
    if len(ev_by_action) < 2:
        return {"is_close_call": False, "ev_gap": 1.0, "reason": "Single legal action"}
    ordered = sorted(ev_by_action.items(), key=lambda kv: kv[1], reverse=True)
    gap = round(ordered[0][1] - ordered[1][1], 4)
    reasons = []
    if is_count_deviation:
        reasons.append("Composition-aware DP disagrees with Basic Strategy")
    if gap <= 0.04:
        reasons.append(f"Tight EV margin ({ordered[0][0]} vs {ordered[1][0]}: Δ={gap:.4f} u)")
    if any(abs(true_count - idx) <= 0.75 for idx in (0.0, 2.0, 3.0, 4.0)):
        if gap <= 0.08:
            reasons.append(f"True Count ({true_count:+.1f}) near Illustrious-18 index")
    return {
        "is_close_call": bool(reasons),
        "ev_gap": gap,
        "top_two": [ordered[0][0], ordered[1][0]],
        "reason": " · ".join(reasons) if reasons else "Clear decision (fast deterministic DP path)",
    }
