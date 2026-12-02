"""Comprehensive local unit, security, solver roundtrip, arena, and web-bridge test suite."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from poker.adapter import TableState, build_poker_prompt
from poker.arena import LiveHUNLSession, run_arena_match, sandbox_neuro_symbolic_policy
from poker.poker_dataset_gen import (
    generate_easy_spot,
    generate_hard_nash_spot,
    generate_medium_spot,
    generate_ood_flop_spot,
    generate_reference_solver_code,
)
from poker.poker_validator import compute_poker_grpo_reward, validate_poker_solution
from poker.web_bridge import normalize_card_text, parse_chip_number, run_http_builtin_session
from poker.web_table_server import WebPokerServer
from verifier_sandbox import POKER_ALLOWED_IMPORTS, verify_completion


def test_security_sandbox() -> None:
    print("[1/5] Testing POKER_ALLOWED_IMPORTS AST security...")
    rng = random.Random(7)
    st, gt = generate_easy_spot(0, rng)

    unsafe_cases = [
        "```python\nimport os\nprint(os.getcwd())\n```",
        "```python\nimport subprocess\nprint(subprocess.check_output(['ls']))\n```",
        "```python\nprint(open('/etc/passwd').read())\n```",
        "```python\nprint(eval('1+1'))\n```",
        "```python\nprint((1).__class__.__base__.__subclasses__())\n```",
    ]
    for idx, code in enumerate(unsafe_cases):
        sres = verify_completion(code, timeout=1.5, allowed_imports=POKER_ALLOWED_IMPORTS)
        rew, _ = compute_poker_grpo_reward(sres, st, gt)
        assert sres.safety_violation, f"Unsafe case {idx} was NOT flagged as safety_violation!"
        assert rew == -1.0, f"Unsafe case {idx} reward={rew} != -1.0"
    print("  PASS: All 5 adversarial escape attempts blocked with reward=-1.0.")


def test_anti_reward_hacking_validator() -> None:
    print("[2/5] Testing anti-reward-hacking validator...")
    rng = random.Random(11)
    st, gt = generate_easy_spot(0, rng)  # spot_idx=0 has legal_actions=['fold', 'call']

    # Illegal action -> -1.0
    illegal_code = (
        "```python\nimport json\n"
        f'print(json.dumps({{"action": "all_in", "equity": {gt.gt_equity}, "ev_by_action": {json.dumps(gt.gt_ev_by_action)}}}))\n'
        "```"
    )
    sres = verify_completion(illegal_code, timeout=1.5, allowed_imports=POKER_ALLOWED_IMPORTS)
    rew, rep = compute_poker_grpo_reward(sres, st, gt)
    assert not rep.legal_action and rew == -1.0, f"Illegal action should get -1.0, got {rew}"

    # Faked equity -> penalized & not optimal
    fake_eq = 0.99 if gt.gt_equity < 0.5 else 0.01
    fake_eq_rep = validate_poker_solution(
        {"action": gt.gt_optimal_action, "equity": fake_eq, "ev_by_action": gt.gt_ev_by_action},
        st,
        gt,
    )
    assert not fake_eq_rep.equity_accurate and not fake_eq_rep.is_optimal

    # Faked EV -> penalized & not optimal
    fake_ev = {k: 9999.0 for k in st.legal_actions}
    fake_ev_rep = validate_poker_solution(
        {"action": gt.gt_optimal_action, "equity": gt.gt_equity, "ev_by_action": fake_ev},
        st,
        gt,
    )
    assert not fake_ev_rep.ev_honest and not fake_ev_rep.is_optimal
    print("  PASS: Illegal actions (-1.0), faked equity, and faked EV all caught.")


def test_all_tiers_solver_roundtrip() -> None:
    print("[3/5] Testing Easy / Medium / Hard (Nash LP) / OOD-Flop / OOD-Nash sandbox roundtrips...")
    rng = random.Random(42)
    spots = [
        ("easy_0", *generate_easy_spot(0, rng)),
        ("easy_1", *generate_easy_spot(1, rng)),
        ("medium_0", *generate_medium_spot(0, rng)),
        ("medium_1", *generate_medium_spot(1, rng)),
        ("hard_nash_0", *generate_hard_nash_spot(0, rng, is_ood=False)),
        ("hard_nash_1", *generate_hard_nash_spot(1, rng, is_ood=False)),
        ("ood_flop_0", *generate_ood_flop_spot(0, rng)),
        ("ood_nash_0", *generate_hard_nash_spot(0, rng, is_ood=True)),
    ]
    for label, st, gt in spots:
        prompt = build_poker_prompt(st)
        assert len(prompt) > 100
        code = generate_reference_solver_code(st)
        sres = verify_completion(code, timeout=1.5, allowed_imports=POKER_ALLOWED_IMPORTS)
        rew, rep = compute_poker_grpo_reward(sres, st, gt)
        assert sres.success, f"{label} sandbox failed: {sres.error}"
        assert rep.is_optimal, f"{label} not optimal: {rep.errors}"
        assert rew == 1.0, f"{label} reward={rew} != 1.0"
        assert sres.execution_time_s < 1.0, f"{label} too slow: {sres.execution_time_s:.3f}s"
        print(
            f"  OK {label:12s} | street={st.street:5s} | action={gt.gt_optimal_action:10s} | "
            f"eq={gt.gt_equity:.3f} | reward={rew:.2f} | time={sres.execution_time_s*1000:.0f}ms"
        )


def test_arena_chip_conservation() -> None:
    print("[4/5] Testing HUNL Arena 4-bot match (20 hands, exact chip conservation)...")
    res = run_arena_match(
        agent_name="VeriSolve-RL-Sandbox",
        decision_fn=lambda h, p, style: sandbox_neuro_symbolic_policy(h, p, opp_style=style, use_sandbox=True),
        hands_per_bot=5,
        seed=2026,
    )
    assert res["total_hands"] == 20
    assert res["illegal_attempts"] == 0
    print(
        f"  PASS: 20 hands complete | net={res['total_net_bb']:+.1f} BB "
        f"({res['overall_bb_per_100']:+.1f} BB/100) | P50={res['p50_latency_s']*1000:.0f}ms | 0 illegal"
    )

    # Also test interactive LiveHUNLSession (human vs VeriSolve-RL)
    sess = LiveHUNLSession(opponent_mode="verisolve", seed=99, use_sandbox=True)
    pub = sess.get_public_state()
    assert len(pub["hero_cards"]) == 2
    if not pub["finished"] and pub["legal_actions"]:
        sess.human_act(pub["legal_actions"][0])
    assert sess.hand is not None
    sess.hand.assert_chip_conservation()
    print("  PASS: Interactive LiveHUNLSession step & chip conservation verified.")


def test_web_server_and_bridge() -> None:
    print("[5/5] Testing WebPokerServer + HTTP Web Bridge & DOM parsers...")
    assert normalize_card_text("10♠") == "Ts"
    assert normalize_card_text("A ♥") == "Ah"
    assert normalize_card_text("Kd") == "Kd"
    assert parse_chip_number("Call $1,250.5") == 1250.5

    srv = WebPokerServer(host="127.0.0.1", port=0, opponent="CallingStationBot", seed=77)
    url = srv.start_background()
    try:
        summary = run_http_builtin_session(url, max_hands=5, opp_style="wide", dry_run=False)
        assert summary["hands_completed"] == 5
        assert summary["decisions_made"] >= 5
        print(
            f"  PASS: Web Bridge played 5 live hands on {url} | "
            f"decisions={summary['decisions_made']} | median={summary['median_latency_s']*1000:.0f}ms | "
            f"net={summary['hero_total_bb']:+.1f} BB"
        )
    finally:
        srv.stop()


if __name__ == "__main__":
    test_security_sandbox()
    test_anti_reward_hacking_validator()
    test_all_tiers_solver_roundtrip()
    test_arena_chip_conservation()
    test_web_server_and_bridge()
    print("\n🎉 ALL 5 POKER VERIFICATION SUITES PASSED!")
