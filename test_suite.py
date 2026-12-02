"""Unified end-to-end verification suite for VeriSolve-RL (all 3 domains).

Run locally (no GPU or API key required):
    python3 test_suite.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from blackjack.engine import BlackjackSession, shoe_value_counts, solve_exact_shoe_dp
from blackjack.memory import BlackjackMemory
from blackjack.risk import compute_kelly_and_ror
from poker_tools import hand_equity
from validator import compute_grpo_reward, validate_schedule
from verifier_sandbox import (
    POKER_ALLOWED_IMPORTS,
    rewrite_z3_add_to_assert_and_track,
    validate_ast,
    verify_completion,
)


def test_ast_security_gate() -> None:
    unsafe_cases = [
        "import os\nprint(os.listdir())",
        "import subprocess\nsubprocess.run(['ls'])",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "().__class__.__base__.__subclasses__()",
        "from poker.poker_validator import validate_poker_decision",
    ]
    for code in unsafe_cases:
        is_valid, safety_violation, err_msg, _ = validate_ast(
            code, allowed_imports=POKER_ALLOWED_IMPORTS
        )
        assert not is_valid and safety_violation and err_msg, (
            f"AST gate failed to reject unsafe code: {code}"
        )
    print("  [PASS] 1/5 Static AST security gate blocked all 6 exploit patterns.")


def test_z3_unsat_loop_rewriter() -> None:
    src = (
        "import z3\n"
        "s = z3.Solver()\n"
        "x = z3.Int('x')\n"
        "for i in range(2):\n"
        "    s.add(x > i)\n"
        "s.add(x < 0)\n"
    )
    rewritten = rewrite_z3_add_to_assert_and_track(src)
    assert "assert_and_track" in rewritten, "Expected assert_and_track rewrite"
    assert rewritten.count("assert_and_track") == 2, f"Unexpected rewrite:\n{rewritten}"
    print("  [PASS] 2/5 Loop-safe Z3 assert_and_track AST rewriter verified.")


def test_scheduling_sandbox_and_anti_hacking() -> None:
    spec = {
        "workers": [{"id": "W0", "capacity": 5}, {"id": "W1", "capacity": 5}],
        "tasks": [{"id": "T0", "load": 3}, {"id": "T1", "load": 3}],
        "costs": {"T0": {"W0": 10, "W1": 25}, "T1": {"W0": 20, "W1": 12}},
        "conflicts": [["T0", "T1"]],
        "unavailable": [],
        "optimal_cost": 22,
    }
    good_code = (
        "```python\n"
        "import json\n"
        "from ortools.linear_solver import pywraplp\n"
        "s = pywraplp.Solver.CreateSolver('SCIP')\n"
        "x0 = s.BoolVar('x0')\n"
        "x1 = s.BoolVar('x1')\n"
        "s.Add(x0 + x1 == 1)\n"
        "s.Minimize(10*x0 + 25*(1-x0) + 20*(1-x0) + 12*x0)\n"
        "s.Solve()\n"
        "ans = {'assignments': {'T0': 'W0' if x0.solution_value() > 0.5 else 'W1', "
        "'T1': 'W1' if x0.solution_value() > 0.5 else 'W0'}, 'total_cost': int(round(s.Objective().Value()))}\n"
        "print(json.dumps(ans))\n"
        "```"
    )
    res = verify_completion(good_code, timeout=2.5)
    assert res.success and res.parsed_json is not None, f"Sandbox failed: {res}"
    rew, info = compute_grpo_reward(res, spec)
    assert rew == 1.0 and info["is_optimal"], f"Expected optimal reward 1.0, got {rew} ({info})"

    # Timeout kill-switch check: infinite loop must be terminated cleanly
    hang = verify_completion("```python\nwhile True:\n    pass\n```", timeout=0.5)
    assert hang.timed_out and not hang.success, f"Expected timeout kill switch: {hang}"

    # Anti-reward-hacking: fake lower reported total_cost must earn 0.0 optimality
    fake = {"assignments": {"T0": "W1", "T1": "W0"}, "total_cost": 1}
    val = validate_schedule(fake, spec)
    assert not val.cost_reported_matches and val.optimality_score == 0.0, f"Anti-hack failed: {val}"
    print("  [PASS] 3/5 Scheduling CP-SAT sandbox (+1.0), timeout kill-switch, & anti-hacking verified.")


def test_poker_isolated_equity() -> None:
    eq = hand_equity(["As", "Ah"], ["2c", "7d", "9s"], ["Kd", "Kc"])
    assert 0.85 < eq < 0.95, f"Unexpected AA vs KK equity on 279r: {eq}"
    print(f"  [PASS] 4/5 Isolated poker_tools.hand_equity verified (AA vs KK on 279r = {eq:.3f}).")


def test_blackjack_dp_risk_and_memory() -> None:
    sess = BlackjackSession(seed=2026)
    counts = shoe_value_counts(sess.shoe)
    dp = solve_exact_shoe_dp(
        player_cards=["10S", "6H"],
        dealer_upcard="10C",
        shoe_counts=counts,
        can_double=True,
        can_split=False,
        can_surrender=True,
    )
    assert dp["action"] in ("hit", "stand", "double", "surrender"), dp
    rk = compute_kelly_and_ror(bankroll=1000.0, true_count=2.5)
    assert rk["recommended_bet"] >= 10.0 and rk["risk_of_ruin_pct"] >= 0.0, rk

    with tempfile.TemporaryDirectory() as td:
        mem = BlackjackMemory(db_path=Path(td) / "test.db")
        mem.log_decision(
            session_id="test",
            actor="agent",
            player_cards=["10S", "6H"],
            dealer_upcard="10C",
            true_count=2.5,
            chosen_action=dp["action"],
            optimal_action=dp["action"],
            ev_regret=0.0,
            is_count_deviation=False,
            is_close_call=False,
        )
        audit = mem.get_session_audit("test")
        assert audit["decisions"] == 1 and audit["optimal_pct"] == 100.0, audit
    print(
        f"  [PASS] 5/5 Exact-Shoe DP Blackjack ({dp['action']}, {dp['latency_s']*1000:.2f}ms), "
        f"Kelly Risk Manager (${rk['recommended_bet']:.0f}), & SQLite memory verified."
    )


def main() -> None:
    print("Running VeriSolve-RL Unified Verification Suite...")
    test_ast_security_gate()
    test_z3_unsat_loop_rewriter()
    test_scheduling_sandbox_and_anti_hacking()
    test_poker_isolated_equity()
    test_blackjack_dp_risk_and_memory()
    print("ALL 5 VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
