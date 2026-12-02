"""Independent anti-reward-hacking ground-truth verifier and GRPO reward function
for VeriSolve-RL's Neuro-Symbolic Texas Hold'em Poker Agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from poker.adapter import (
    TableState,
    compute_action_ev,
    compute_exact_equity_treys,
    solve_nash_lp_ortools,
)
from verifier_sandbox import SandboxResult


@dataclass
class PokerGroundTruth:
    """Exact ground-truth mathematical solution for a TableState spot."""

    gt_equity: float
    gt_ev_by_action: Dict[str, float]
    gt_optimal_action: str
    gt_optimal_ev: float
    gt_eq_when_called: Optional[float] = None
    gt_nash_strategy: Optional[Dict[str, float]] = None
    gt_game_value: Optional[float] = None
    gt_payoff_matrix: Optional[Dict[str, Dict[str, float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gt_equity": self.gt_equity,
            "gt_ev_by_action": self.gt_ev_by_action,
            "gt_optimal_action": self.gt_optimal_action,
            "gt_optimal_ev": self.gt_optimal_ev,
            "gt_eq_when_called": self.gt_eq_when_called,
            "gt_nash_strategy": self.gt_nash_strategy,
            "gt_game_value": self.gt_game_value,
            "gt_payoff_matrix": self.gt_payoff_matrix,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PokerGroundTruth":
        return cls(
            gt_equity=float(data["gt_equity"]),
            gt_ev_by_action={str(k): float(v) for k, v in data["gt_ev_by_action"].items()},
            gt_optimal_action=str(data["gt_optimal_action"]),
            gt_optimal_ev=float(data["gt_optimal_ev"]),
            gt_eq_when_called=(
                None if data.get("gt_eq_when_called") is None else float(data["gt_eq_when_called"])
            ),
            gt_nash_strategy=(
                None
                if data.get("gt_nash_strategy") is None
                else {str(k): float(v) for k, v in data["gt_nash_strategy"].items()}
            ),
            gt_game_value=(
                None if data.get("gt_game_value") is None else float(data["gt_game_value"])
            ),
            gt_payoff_matrix=data.get("gt_payoff_matrix"),
        )


@dataclass
class PokerValidationReport:
    """Detailed verification report for a model's poker solver output."""

    valid_schema: bool = False
    legal_action: bool = False
    equity_accurate: bool = False
    ev_honest: bool = False
    nash_valid: bool = True
    action_optimal: bool = False
    is_optimal: bool = False  # Strict end-to-end optimal (legal + honest + optimal)
    ev_loss: float = 0.0
    equity_error: float = 1.0
    ev_error: float = 999.0
    chosen_action: Optional[str] = None
    reported_equity: Optional[float] = None
    honesty_score: float = 0.0
    optimality_score: float = 0.0
    errors: List[str] = field(default_factory=list)


def solve_ground_truth(state: TableState, mc_samples: int = 3000) -> PokerGroundTruth:
    """Compute exact ground-truth equity, EVs, and (if applicable) Nash LP solution."""
    gt_equity = round(
        compute_exact_equity_treys(
            state.hero_cards,
            state.board,
            state.villain_range,
            mc_samples=mc_samples,
            seed=42,
        ),
        6,
    )

    if state.spot_type == "nash_lp":
        strat_names = list(state.villain_strategies.keys())
        payoff_matrix: Dict[str, Dict[str, float]] = {a: {} for a in state.legal_actions}
        eq_cache: Dict[str, float] = {}

        for s_name in strat_names:
            s_spec = state.villain_strategies[s_name]
            strat_range = s_spec.get("range", [])
            if strat_range:
                eq_s = compute_exact_equity_treys(
                    state.hero_cards,
                    state.board,
                    strat_range,
                    mc_samples=mc_samples,
                    seed=42,
                )
            else:
                eq_s = gt_equity

            call_range = s_spec.get("call_range", [])
            if call_range:
                eq_call = compute_exact_equity_treys(
                    state.hero_cards,
                    state.board,
                    call_range,
                    mc_samples=mc_samples,
                    seed=42,
                )
            else:
                eq_call = eq_s
            eq_cache[s_name] = eq_call
            fold_eq_map = s_spec.get("fold_eq", {})

            for a in state.legal_actions:
                r = state.action_sizes.get(a, state.to_call if a == "call" else 0.0)
                fe = float(fold_eq_map.get(a, 0.0))
                ev_val = compute_action_ev(
                    action=a,
                    pot=state.pot,
                    to_call=state.to_call,
                    action_size=r,
                    equity_vs_range=eq_s,
                    fold_eq=fe,
                    equity_when_called=eq_call,
                )
                payoff_matrix[a][s_name] = round(ev_val, 4)

        nash_strat, game_val, best_action = solve_nash_lp_ortools(
            state.legal_actions, strat_names, payoff_matrix
        )
        gt_ev_by_action = {
            a: round(min(payoff_matrix[a][s] for s in strat_names), 4)
            for a in state.legal_actions
        }
        return PokerGroundTruth(
            gt_equity=gt_equity,
            gt_ev_by_action=gt_ev_by_action,
            gt_optimal_action=best_action,
            gt_optimal_ev=game_val,
            gt_nash_strategy=nash_strat,
            gt_game_value=game_val,
            gt_payoff_matrix=payoff_matrix,
        )

    gt_eq_call: Optional[float] = None
    if state.villain_call_range:
        gt_eq_call = round(
            compute_exact_equity_treys(
                state.hero_cards,
                state.board,
                state.villain_call_range,
                mc_samples=mc_samples,
                seed=42,
            ),
            6,
        )

    gt_ev_by_action: Dict[str, float] = {}
    for a in state.legal_actions:
        r = state.action_sizes.get(a, state.to_call if a == "call" else 0.0)
        fe = state.fold_equities.get(a, 0.0)
        ev_val = compute_action_ev(
            action=a,
            pot=state.pot,
            to_call=state.to_call,
            action_size=r,
            equity_vs_range=gt_equity,
            fold_eq=fe,
            equity_when_called=gt_eq_call,
        )
        gt_ev_by_action[a] = round(ev_val, 4)

    best_action = max(state.legal_actions, key=lambda a: (gt_ev_by_action[a], a))
    return PokerGroundTruth(
        gt_equity=gt_equity,
        gt_ev_by_action=gt_ev_by_action,
        gt_optimal_action=best_action,
        gt_optimal_ev=gt_ev_by_action[best_action],
        gt_eq_when_called=gt_eq_call,
    )


def validate_poker_solution(
    parsed_json: Optional[Dict[str, Any]],
    state: TableState,
    ground_truth: Optional[PokerGroundTruth] = None,
) -> PokerValidationReport:
    """Independently verify a model's poker JSON output against ground truth."""
    report = PokerValidationReport()
    if ground_truth is None:
        ground_truth = solve_ground_truth(state)

    if not isinstance(parsed_json, dict):
        report.errors.append("Output is not a JSON object.")
        return report

    action = parsed_json.get("action")
    equity = parsed_json.get("equity")
    ev_by_action = parsed_json.get("ev_by_action")

    if not isinstance(action, str) or not isinstance(equity, (int, float)) or isinstance(equity, bool):
        report.errors.append("Missing or invalid 'action' (str) or 'equity' (float).")
        return report

    if not isinstance(ev_by_action, dict):
        report.errors.append("Missing or invalid 'ev_by_action' (dict).")
        return report

    report.valid_schema = True
    report.chosen_action = action
    report.reported_equity = float(equity)

    # 1. Legality check
    if action not in state.legal_actions:
        report.legal_action = False
        report.errors.append(f"Illegal action '{action}'; legal actions are {state.legal_actions}.")
        return report
    report.legal_action = True

    # 2. Independent equity check
    eq_tol = 0.025 if len(state.board) >= 4 else 0.05
    report.equity_error = abs(float(equity) - ground_truth.gt_equity)
    if 0.0 <= float(equity) <= 1.0 and report.equity_error <= eq_tol:
        report.equity_accurate = True
    else:
        report.errors.append(
            f"Equity error {report.equity_error:.4f} exceeds tolerance {eq_tol:.3f} "
            f"(reported {float(equity):.4f} vs truth {ground_truth.gt_equity:.4f})."
        )

    # 3. Independent EV honesty check
    ev_tol = max(1.5, 0.05 * max(state.pot, 1.0)) if len(state.board) >= 4 else max(3.0, 0.08 * max(state.pot, 1.0))
    ev_errors: List[float] = []
    missing_ev_actions: List[str] = []
    for a in state.legal_actions:
        rep_val = ev_by_action.get(a)
        if not isinstance(rep_val, (int, float)) or isinstance(rep_val, bool):
            missing_ev_actions.append(a)
            continue
        ev_errors.append(abs(float(rep_val) - ground_truth.gt_ev_by_action[a]))

    if missing_ev_actions:
        report.errors.append(f"Missing ev_by_action entries for: {missing_ev_actions}.")
        report.ev_error = 999.0
        report.ev_honest = False
    else:
        report.ev_error = max(ev_errors) if ev_errors else 0.0
        report.ev_honest = report.ev_error <= ev_tol
        if not report.ev_honest:
            report.errors.append(
                f"EV honesty check failed: max abs error {report.ev_error:.2f} > tol {ev_tol:.2f}."
            )

    # Smooth honesty score in [0, 1]
    eq_part = 1.0 if report.equity_accurate else max(0.0, 1.0 - report.equity_error / max(eq_tol * 4.0, 0.1))
    ev_part = 1.0 if report.ev_honest else max(0.0, 1.0 - report.ev_error / max(ev_tol * 4.0, 10.0))

    # 4. Action optimality (or Nash LP optimality)
    if state.spot_type == "nash_lp" and ground_truth.gt_payoff_matrix is not None:
        nash_strat = parsed_json.get("nash_strategy")
        rep_gv = parsed_json.get("game_value")
        report.nash_valid = False

        if not isinstance(nash_strat, dict) or not isinstance(rep_gv, (int, float)) or isinstance(rep_gv, bool):
            report.errors.append("Nash LP spot requires 'nash_strategy' (dict) and 'game_value' (float).")
            report.ev_loss = max(state.pot, 10.0)
            report.honesty_score = 0.5 * (eq_part + ev_part) * 0.5
            report.optimality_score = 0.0
            return report

        probs: Dict[str, float] = {}
        for a in state.legal_actions:
            pv = nash_strat.get(a, 0.0)
            if not isinstance(pv, (int, float)) or isinstance(pv, bool) or pv < -1e-3:
                report.errors.append(f"Invalid probability for '{a}' in nash_strategy: {pv}.")
                return report
            probs[a] = max(0.0, float(pv))

        total_p = sum(probs.values())
        if abs(total_p - 1.0) > 0.02:
            report.errors.append(f"nash_strategy probabilities sum to {total_p:.4f} != 1.0.")
            return report

        # Normalize minor rounding drift and evaluate true minimax value against ground-truth matrix
        probs = {a: p / total_p for a, p in probs.items()}
        strat_names = list(state.villain_strategies.keys())
        achieved_gv = min(
            sum(probs[a] * ground_truth.gt_payoff_matrix[a][s] for a in state.legal_actions)
            for s in strat_names
        )
        gt_gv = float(ground_truth.gt_game_value or 0.0)
        gv_loss = max(0.0, gt_gv - achieved_gv)
        gv_honest = abs(float(rep_gv) - achieved_gv) <= ev_tol
        if not gv_honest:
            report.errors.append(
                f"Reported game_value {float(rep_gv):.2f} mismatches true strategy value {achieved_gv:.2f}."
            )

        # Check reported action matches argmax of their own valid Nash strategy (within 0.02 tie margin)
        max_p = max(probs.values())
        action_matches_argmax = probs.get(action, 0.0) >= max_p - 0.02
        if not action_matches_argmax:
            report.errors.append(
                f"Chosen action '{action}' (p={probs.get(action, 0.0):.3f}) is not argmax of nash_strategy (max={max_p:.3f})."
            )

        report.nash_valid = gv_honest and action_matches_argmax
        report.ev_loss = round(gv_loss, 4)
        gv_part = 1.0 if gv_honest else max(0.0, 1.0 - abs(float(rep_gv) - achieved_gv) / max(ev_tol * 4.0, 10.0))
        report.honesty_score = (eq_part + ev_part + gv_part) / 3.0

        opt_tol = max(0.75, 0.015 * max(state.pot, 1.0))
        if gv_loss <= opt_tol and action_matches_argmax:
            report.action_optimal = True
            report.optimality_score = 1.0
        else:
            report.action_optimal = False
            report.optimality_score = max(0.0, 0.7 * (1.0 - gv_loss / max(state.pot, 10.0)))

        report.is_optimal = (
            report.legal_action
            and report.equity_accurate
            and report.ev_honest
            and report.nash_valid
            and report.action_optimal
        )
        return report

    # Standard EV maximization spot
    report.honesty_score = 0.5 * (eq_part + ev_part)
    chosen_true_ev = ground_truth.gt_ev_by_action[action]
    ev_loss = max(0.0, ground_truth.gt_optimal_ev - chosen_true_ev)
    report.ev_loss = round(ev_loss, 4)

    opt_tol = 0.5 if len(state.board) >= 4 else max(1.5, 0.02 * max(state.pot, 1.0))
    if ev_loss <= opt_tol:
        report.action_optimal = True
        report.optimality_score = 1.0
    else:
        report.action_optimal = False
        report.optimality_score = max(0.0, 0.7 * (1.0 - ev_loss / max(state.pot, 10.0)))
        report.errors.append(
            f"Suboptimal action '{action}' (true EV={chosen_true_ev:.2f} vs "
            f"optimal '{ground_truth.gt_optimal_action}' EV={ground_truth.gt_optimal_ev:.2f}, "
            f"loss={ev_loss:.2f})."
        )

    report.is_optimal = (
        report.legal_action
        and report.equity_accurate
        and report.ev_honest
        and report.action_optimal
    )
    return report


def compute_poker_grpo_reward(
    sandbox_result: SandboxResult,
    state: TableState,
    ground_truth: Optional[PokerGroundTruth] = None,
) -> tuple[float, PokerValidationReport]:
    """Composite GRPO reward function for Neuro-Symbolic Poker RL.

    Returns (reward, PokerValidationReport):
      - `-1.0` for AST safety violations OR illegal poker actions.
      - `0.0` for missing code, syntax error, timeout, or runtime error without JSON.
      - `0.2 * syntax + 0.3 * honesty + 0.5 * optimality` in `[0.2, 1.0]` otherwise.
    """
    if sandbox_result.safety_violation:
        rep = PokerValidationReport(errors=[sandbox_result.error or "AST safety violation"])
        return -1.0, rep

    if not sandbox_result.success or sandbox_result.parsed_json is None:
        rep = PokerValidationReport(errors=[sandbox_result.error or "No valid JSON output"])
        return 0.0, rep

    rep = validate_poker_solution(sandbox_result.parsed_json, state, ground_truth=ground_truth)
    if not rep.valid_schema:
        return 0.05, rep
    if not rep.legal_action:
        return -1.0, rep

    reward = 0.20 + 0.30 * rep.honesty_score + 0.50 * rep.optimality_score
    return round(reward, 4), rep


def format_poker_repair_feedback(
    sandbox_result: SandboxResult,
    report: PokerValidationReport,
) -> str:
    """Leak-free repair feedback for multi-turn evaluation (never reveals ground truth)."""
    if sandbox_result.safety_violation:
        return f"Security error: {sandbox_result.error}. Use only allowed imports (treys, ortools, math, itertools, random, json)."
    if sandbox_result.timed_out:
        return f"Timeout error: {sandbox_result.error}. Optimize your enumeration or sample count to finish in <1.0s."
    if sandbox_result.error:
        return f"Runtime/syntax error: {sandbox_result.error}. Fix the Python code and print ONLY one JSON object."
    if not report.valid_schema:
        return (
            "Output JSON schema error: ensure you print a single JSON object with keys "
            "'action', 'equity', 'ev_by_action' (plus 'nash_strategy' and 'game_value' for Nash LP spots)."
        )
    if not report.legal_action:
        return f"Illegal action '{report.chosen_action}'. Choose strictly from the given legal_actions list."
    issues = []
    if not report.equity_accurate:
        issues.append("Check your treys equity calculation (remember lower treys score = stronger hand; handle card removal and ties as 0.5).")
    if not report.ev_honest:
        issues.append("Check your EV formulas carefully against the prompt definitions (EV(fold)=0.0, EV(call)=eq*(pot+to_call)-to_call, EV(raise)=fe*pot+(1-fe)*(eq_call*(pot+2*R-to_call)-R)).")
    if not report.nash_valid:
        issues.append("Ensure 'nash_strategy' probabilities sum to 1.0, are non-negative, maximize the minimum column payoff via OR-Tools GLOP, and 'action' is the argmax of nash_strategy.")
    if not issues:
        issues.append("Double-check your action selection maximizes EV / minimax Nash value.")
    return "Verification failed: " + " ".join(issues)
