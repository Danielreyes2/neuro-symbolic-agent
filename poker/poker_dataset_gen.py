"""Procedural 3-Stage Curriculum + OOD Texas Hold'em Poker Dataset Generator.

Generates deterministic, mathematically exact decision spots across:
- Easy (`river_exact`): 5-card River board, 12-22 villain combos, 2-3 actions
- Medium (`turn_draw_multi`): 4-card Turn board, 8-14 villain combos + call range, 4 actions
- Hard (`nash_lp`): River/Turn 3x3 zero-sum game-theory spots solved via treys + OR-Tools GLOP
- OOD (`ood`): 15 Flop 3-card deep-stack 5-action spots + 15 4x4 Nash LP spots
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from poker.adapter import ALL_CARDS, TableState, build_poker_prompt, compute_exact_equity_treys
from poker.poker_validator import PokerGroundTruth, solve_ground_truth


def _deal_unique_combos(
    rng: random.Random,
    dead: set[str],
    n_combos: int,
    board: List[str],
    hero_cards: List[str],
    bias: str = "balanced",
) -> List[List[str]]:
    """Sample realistic unique 2-card villain combos without card collisions."""
    from treys import Card, Evaluator

    avail = [c for c in ALL_CARDS if c not in dead]
    evaluator = Evaluator()
    board_int = [Card.new(c) for c in board] if len(board) >= 3 else []

    candidates: List[Tuple[int, List[str]]] = []
    seen: set[Tuple[str, str]] = set()
    attempts = 0
    target_pool = max(n_combos * 4, 48)
    while len(candidates) < target_pool and attempts < target_pool * 5:
        attempts += 1
        c1, c2 = rng.sample(avail, 2)
        key = (c1, c2) if c1 < c2 else (c2, c1)
        if key in seen:
            continue
        seen.add(key)
        if len(board_int) == 5:
            sc = evaluator.evaluate(board_int, [Card.new(c1), Card.new(c2)])
        elif len(board_int) >= 3:
            # Approximate strength using current board padded with deterministic remaining cards
            pad = [c for c in avail if c != c1 and c != c2][: 5 - len(board_int)]
            sc = evaluator.evaluate(
                board_int + [Card.new(c) for c in pad],
                [Card.new(c1), Card.new(c2)],
            )
        else:
            sc = rng.randint(1, 7462)
        candidates.append((sc, [key[0], key[1]]))

    candidates.sort(key=lambda x: x[0])  # lower treys score = stronger hand
    if bias == "strong":
        picked = [c for _, c in candidates[:n_combos]]
    elif bias == "polarized":
        half = max(1, n_combos // 2)
        strong = [c for _, c in candidates[:half]]
        weak = [c for _, c in candidates[-(n_combos - half) :]]
        picked = strong + weak
    else:
        # Balanced stratified pick across strength quantiles so hero equity is genuinely nontrivial
        step = max(1, len(candidates) // max(n_combos, 1))
        picked = [candidates[min(i * step, len(candidates) - 1)][1] for i in range(n_combos)]
        # Deduplicate while preserving order
        dedup: List[List[str]] = []
        s_seen: set[Tuple[str, str]] = set()
        for pair in picked:
            t = (pair[0], pair[1])
            if t not in s_seen:
                s_seen.add(t)
                dedup.append(pair)
        for _, pair in candidates:
            if len(dedup) >= n_combos:
                break
            t = (pair[0], pair[1])
            if t not in s_seen:
                s_seen.add(t)
                dedup.append(pair)
        picked = dedup[:n_combos]

    rng.shuffle(picked)
    return picked


def generate_easy_spot(spot_idx: int, rng: random.Random) -> Tuple[TableState, PokerGroundTruth]:
    """Generate an Easy (River exact enumeration, 2-3 actions) spot balanced across fold/call/raise_pot."""
    target_action = ("fold", "call", "raise_pot")[spot_idx % 3]
    include_raise = (target_action == "raise_pot") or (spot_idx % 2 == 1)
    best_fallback: Optional[Tuple[TableState, PokerGroundTruth]] = None

    for _ in range(45):
        deck = list(ALL_CARDS)
        rng.shuffle(deck)
        hero = sorted(deck[:2])
        board = deck[2:7]
        dead = set(hero) | set(board)

        n_combos = rng.randint(12, 20)
        bias = "strong" if target_action == "fold" else rng.choice(["balanced", "polarized"])
        v_range = _deal_unique_combos(rng, dead, n_combos, board, hero, bias=bias)
        eq = compute_exact_equity_treys(hero, board, v_range)
        if not (0.10 <= eq <= 0.90):
            continue

        base_pot = float(rng.choice([80, 100, 120, 150, 180, 200, 240]))
        if target_action == "fold":
            bet_frac = rng.choice([0.75, 1.0, 1.25, 1.5])
        elif target_action == "call":
            bet_frac = rng.choice([0.33, 0.5, 0.67])
        else:
            bet_frac = rng.choice([0.33, 0.5, 0.67, 0.75])

        to_call = round(base_pot * bet_frac, 1)
        pot = round(base_pot + to_call, 1)
        hero_stack = round(pot * rng.uniform(1.6, 3.0), 1)
        villain_stack = hero_stack

        if include_raise:
            raise_pot_size = round(min(hero_stack, to_call + pot), 1)
            legal_actions = ["fold", "call", "raise_pot"]
            action_sizes = {"fold": 0.0, "call": to_call, "raise_pot": raise_pot_size}
            from treys import Card, Evaluator
            ev = Evaluator()
            b_int = [Card.new(c) for c in board]
            ranked = sorted(v_range, key=lambda c: ev.evaluate(b_int, [Card.new(c[0]), Card.new(c[1])]))
            call_range = ranked[: max(4, len(ranked) // 2)]
            if target_action == "raise_pot":
                fold_eq = {"raise_pot": round(rng.uniform(0.48, 0.74), 2)}
            elif target_action == "fold":
                fold_eq = {"raise_pot": round(rng.uniform(0.08, 0.24), 2)}
            else:
                fold_eq = {"raise_pot": round(rng.uniform(0.15, 0.35), 2)}
        else:
            legal_actions = ["fold", "call"]
            action_sizes = {"fold": 0.0, "call": to_call}
            call_range = []
            fold_eq = {}

        state = TableState(
            spot_id=f"easy_{spot_idx:04d}",
            difficulty="easy",
            spot_type="river_exact",
            street="river",
            hero_cards=hero,
            board=board,
            pot=pot,
            to_call=to_call,
            hero_stack=hero_stack,
            villain_stack=villain_stack,
            legal_actions=legal_actions,
            action_sizes=action_sizes,
            villain_range=v_range,
            fold_equities=fold_eq,
            villain_call_range=call_range,
        )
        gt = solve_ground_truth(state)
        best_fallback = (state, gt)
        sorted_evs = sorted(gt.gt_ev_by_action.values(), reverse=True)
        if gt.gt_optimal_action == target_action and len(sorted_evs) >= 2 and (sorted_evs[0] - sorted_evs[1]) >= 2.0:
            return state, gt

    assert best_fallback is not None
    return best_fallback


def generate_medium_spot(spot_idx: int, rng: random.Random) -> Tuple[TableState, PokerGroundTruth]:
    """Generate a Medium (Turn 4-card exact river runout, 4 actions) spot balanced across all 4 actions."""
    target_action = ("fold", "call", "raise_half", "all_in")[spot_idx % 4]
    best_fallback: Optional[Tuple[TableState, PokerGroundTruth]] = None

    for _ in range(45):
        deck = list(ALL_CARDS)
        rng.shuffle(deck)
        hero = sorted(deck[:2])
        board = deck[2:6]
        dead = set(hero) | set(board)

        n_combos = rng.randint(8, 12)
        bias = "strong" if target_action == "fold" else rng.choice(["balanced", "polarized"])
        v_range = _deal_unique_combos(rng, dead, n_combos, board, hero, bias=bias)
        eq = compute_exact_equity_treys(hero, board, v_range)
        if not (0.12 <= eq <= 0.88):
            continue

        call_n = max(4, n_combos // 2)
        combo_eqs = [(compute_exact_equity_treys(hero, board, [c]), c) for c in v_range]
        combo_eqs.sort(key=lambda x: x[0])
        call_range = [c for _, c in combo_eqs[:call_n]]

        base_pot = float(rng.choice([100, 140, 180, 220, 260]))
        if target_action == "fold":
            to_call = round(base_pot * rng.choice([0.85, 1.0, 1.25]), 1)
            fe_half = round(rng.uniform(0.08, 0.20), 2)
            fe_shove = round(rng.uniform(0.14, 0.28), 2)
        elif target_action == "call":
            to_call = round(base_pot * rng.choice([0.33, 0.5, 0.6]), 1)
            fe_half = round(rng.uniform(0.10, 0.24), 2)
            fe_shove = round(rng.uniform(0.16, 0.30), 2)
        elif target_action == "raise_half":
            to_call = round(base_pot * rng.choice([0.33, 0.45, 0.5]), 1)
            fe_half = round(rng.uniform(0.42, 0.62), 2)
            fe_shove = round(min(0.68, fe_half + rng.uniform(0.02, 0.08)), 2)
        else:  # all_in
            to_call = round(base_pot * rng.choice([0.4, 0.5, 0.67]), 1)
            fe_half = round(rng.uniform(0.18, 0.32), 2)
            fe_shove = round(rng.uniform(0.55, 0.78), 2)

        pot = round(base_pot + to_call, 1)
        raise_half = round(to_call + 0.5 * pot, 1)
        all_in = round(to_call + rng.uniform(1.4, 2.2) * pot, 1)

        state = TableState(
            spot_id=f"med_{spot_idx:04d}",
            difficulty="medium",
            spot_type="turn_draw_multi",
            street="turn",
            hero_cards=hero,
            board=board,
            pot=pot,
            to_call=to_call,
            hero_stack=all_in,
            villain_stack=all_in,
            legal_actions=["fold", "call", "raise_half", "all_in"],
            action_sizes={
                "fold": 0.0,
                "call": to_call,
                "raise_half": raise_half,
                "all_in": all_in,
            },
            villain_range=v_range,
            fold_equities={"raise_half": fe_half, "all_in": fe_shove},
            villain_call_range=call_range,
        )
        gt = solve_ground_truth(state)
        best_fallback = (state, gt)
        sorted_evs = sorted(gt.gt_ev_by_action.values(), reverse=True)
        if gt.gt_optimal_action == target_action and len(sorted_evs) >= 2 and (sorted_evs[0] - sorted_evs[1]) >= 2.5:
            return state, gt

    assert best_fallback is not None
    return best_fallback


def generate_hard_nash_spot(
    spot_idx: int,
    rng: random.Random,
    is_ood: bool = False,
) -> Tuple[TableState, PokerGroundTruth]:
    """Generate a Hard (3x3) or OOD (4x4) Zero-Sum Poker Nash Equilibrium LP spot.

    Uses distinct strategy-conditioned Villain ranges (Bluff_Heavy vs Nut_Overfold vs
    Trap_Station [+ Polarized_Shove in OOD]) so OR-Tools GLOP yields genuine strictly
    mixed Nash equilibria where mixing strictly beats every pure strategy!
    """
    best_candidate: Optional[Tuple[TableState, PokerGroundTruth]] = None
    best_mix_gain = -1e9

    for attempt in range(55):
        deck = list(ALL_CARDS)
        rng.shuffle(deck)
        hero = sorted(deck[:2])
        street = "river" if (spot_idx + attempt) % 2 == 0 else "turn"
        board = deck[2:7] if street == "river" else deck[2:6]
        dead = set(hero) | set(board)

        n_combos = 12 if street == "river" else 8
        v_range = _deal_unique_combos(rng, dead, n_combos, board, hero, bias="polarized")
        combo_eqs = [(compute_exact_equity_treys(hero, board, [c]), c) for c in v_range]
        combo_eqs.sort(key=lambda x: x[0])  # lowest hero equity = strongest villain hands

        # Partition villain combos into Strong (nuts/value) and Weak (bluffs/air)
        k_strong = max(3, n_combos // 3)
        k_weak = max(3, n_combos // 3)
        strong_combos = [c for _, c in combo_eqs[:k_strong]]
        weak_combos = [c for _, c in combo_eqs[-k_weak:]]
        mid_combos = [c for _, c in combo_eqs[: max(4, (2 * n_combos) // 3)]]

        # Ensure genuine contrast between strong & weak subsets
        eq_strong = compute_exact_equity_treys(hero, board, strong_combos)
        eq_weak = compute_exact_equity_treys(hero, board, weak_combos)
        if not (eq_strong <= 0.30 and eq_weak >= 0.65):
            continue

        base_pot = float(rng.choice([120, 160, 200, 240, 300]))
        to_call = round(base_pot * rng.choice([0.5, 0.67, 0.8]), 1)
        pot = round(base_pot + to_call, 1)
        r_half = round(to_call + 0.5 * pot, 1)
        r_pot = round(to_call + 1.0 * pot, 1)
        r_shove = round(to_call + 1.75 * pot, 1)

        if not is_ood:
            legal_actions = ["fold", "call", "raise_pot"]
            action_sizes = {"fold": 0.0, "call": to_call, "raise_pot": r_pot}
            # Vary villain strategy fold_eq / ranges across spots so Nash argmax spans call, raise_pot, and fold
            mode = spot_idx % 3
            if mode == 0:
                v_bluff_fe = round(rng.uniform(0.12, 0.28), 2)
                v_nut_fe = round(rng.uniform(0.58, 0.78), 2)
                v_trap_range = mid_combos
            elif mode == 1:
                # Higher fold equity on Bluff_Heavy & lower equity on mid -> Nash leans heavier on raise_pot!
                v_bluff_fe = round(rng.uniform(0.28, 0.42), 2)
                v_nut_fe = round(rng.uniform(0.68, 0.85), 2)
                v_trap_range = weak_combos
            else:
                # Tighter ranges + lower fold_eq -> Nash mixes fold + call/raise!
                v_bluff_fe = round(rng.uniform(0.05, 0.15), 2)
                v_nut_fe = round(rng.uniform(0.42, 0.56), 2)
                v_trap_range = strong_combos

            villain_strategies = {
                "Bluff_Heavy": {
                    "range": weak_combos,
                    "fold_eq": {"raise_pot": v_bluff_fe},
                    "call_range": strong_combos,
                },
                "Nut_Overfold": {
                    "range": strong_combos,
                    "fold_eq": {"raise_pot": v_nut_fe},
                    "call_range": strong_combos,
                },
                "Trap_Station": {
                    "range": v_trap_range,
                    "fold_eq": {"raise_pot": round(rng.uniform(0.04, 0.14), 2)},
                    "call_range": strong_combos,
                },
            }
            spot_id = f"hard_{spot_idx:04d}"
            difficulty = "hard"
        else:
            legal_actions = ["fold", "call", "raise_half", "all_in"]
            action_sizes = {
                "fold": 0.0,
                "call": to_call,
                "raise_half": r_half,
                "all_in": r_shove,
            }
            # 4x4 true mixed Nash: each Villain strategy punishes one Hero line while losing to another
            villain_strategies = {
                "Bluff_Heavy": {
                    "range": weak_combos,
                    "fold_eq": {
                        "raise_half": round(rng.uniform(0.10, 0.22), 2),
                        "all_in": round(rng.uniform(0.18, 0.30), 2),
                    },
                    "call_range": strong_combos,
                },
                "Nit_Overfold": {
                    "range": strong_combos,
                    "fold_eq": {
                        "raise_half": round(rng.uniform(0.58, 0.72), 2),
                        "all_in": round(rng.uniform(0.74, 0.88), 2),
                    },
                    "call_range": strong_combos,
                },
                "Anti_SmallRaise": {
                    "range": mid_combos,
                    "fold_eq": {
                        "raise_half": round(rng.uniform(0.05, 0.14), 2),
                        "all_in": round(rng.uniform(0.65, 0.80), 2),
                    },
                    "call_range": strong_combos,
                },
                "Trap_Station": {
                    "range": mid_combos,
                    "fold_eq": {
                        "raise_half": round(rng.uniform(0.45, 0.60), 2),
                        "all_in": round(rng.uniform(0.04, 0.12), 2),
                    },
                    "call_range": strong_combos,
                },
            }
            spot_id = f"ood_nash_{spot_idx:04d}"
            difficulty = "ood"

        state = TableState(
            spot_id=spot_id,
            difficulty=difficulty,
            spot_type="nash_lp",
            street=street,
            hero_cards=hero,
            board=board,
            pot=pot,
            to_call=to_call,
            hero_stack=r_shove if is_ood else r_pot * 1.5,
            villain_stack=r_shove if is_ood else r_pot * 1.5,
            legal_actions=legal_actions,
            action_sizes=action_sizes,
            villain_range=v_range,
            villain_strategies=villain_strategies,
        )
        gt = solve_ground_truth(state)
        assert gt.gt_nash_strategy is not None
        probs_sorted = sorted(gt.gt_nash_strategy.values(), reverse=True)
        support_size = sum(1 for p in probs_sorted if p > 0.05)
        max_pure = max(gt.gt_ev_by_action.values())
        mix_gain = (gt.gt_game_value or 0.0) - max_pure

        if mix_gain > best_mix_gain:
            best_mix_gain = mix_gain
            best_candidate = (state, gt)

        if support_size >= 2 and mix_gain >= 2.0 and (probs_sorted[0] - probs_sorted[1]) >= 0.04:
            return state, gt

    assert best_candidate is not None
    return best_candidate


def generate_ood_flop_spot(spot_idx: int, rng: random.Random) -> Tuple[TableState, PokerGroundTruth]:
    """Generate an OOD Deep-Stack Flop (3-card board, 5 legal actions) spot balanced across all 5 actions."""
    target_action = ("fold", "call", "raise_half", "raise_pot", "all_in")[spot_idx % 5]
    best_fallback: Optional[Tuple[TableState, PokerGroundTruth]] = None

    for _ in range(45):
        deck = list(ALL_CARDS)
        rng.shuffle(deck)
        hero = sorted(deck[:2])
        board = deck[2:5]
        dead = set(hero) | set(board)

        bias = "strong" if target_action == "fold" else "balanced"
        v_range = _deal_unique_combos(rng, dead, 6, board, hero, bias=bias)
        eq = compute_exact_equity_treys(hero, board, v_range)
        if not (0.14 <= eq <= 0.86):
            continue

        combo_eqs = [(compute_exact_equity_treys(hero, board, [c]), c) for c in v_range]
        combo_eqs.sort(key=lambda x: x[0])
        call_range = [c for _, c in combo_eqs[:3]]

        base_pot = float(rng.choice([120, 160, 200, 240]))
        if target_action == "fold":
            to_call = round(base_pot * rng.choice([0.85, 1.0, 1.25]), 1)
            fe_half, fe_pot, fe_shove = 0.10, 0.16, 0.22
        elif target_action == "call":
            to_call = round(base_pot * rng.choice([0.33, 0.45]), 1)
            fe_half, fe_pot, fe_shove = 0.12, 0.18, 0.24
        elif target_action == "raise_half":
            to_call = round(base_pot * 0.4, 1)
            fe_half, fe_pot, fe_shove = round(rng.uniform(0.45, 0.62), 2), 0.48, 0.52
        elif target_action == "raise_pot":
            to_call = round(base_pot * 0.45, 1)
            fe_half, fe_pot, fe_shove = 0.22, round(rng.uniform(0.55, 0.72), 2), 0.60
        else:  # all_in
            to_call = round(base_pot * 0.5, 1)
            fe_half, fe_pot, fe_shove = 0.18, 0.34, round(rng.uniform(0.65, 0.82), 2)

        pot = round(base_pot + to_call, 1)
        r_half = round(to_call + 0.5 * pot, 1)
        r_pot = round(to_call + 1.0 * pot, 1)
        all_in = round(to_call + 2.0 * pot, 1)

        state = TableState(
            spot_id=f"ood_flop_{spot_idx:04d}",
            difficulty="ood",
            spot_type="flop_deep_multi",
            street="flop",
            hero_cards=hero,
            board=board,
            pot=pot,
            to_call=to_call,
            hero_stack=all_in,
            villain_stack=all_in,
            legal_actions=["fold", "call", "raise_half", "raise_pot", "all_in"],
            action_sizes={
                "fold": 0.0,
                "call": to_call,
                "raise_half": r_half,
                "raise_pot": r_pot,
                "all_in": all_in,
            },
            villain_range=v_range,
            fold_equities={
                "raise_half": fe_half,
                "raise_pot": fe_pot,
                "all_in": fe_shove,
            },
            villain_call_range=call_range,
        )
        gt = solve_ground_truth(state)
        best_fallback = (state, gt)
        sorted_evs = sorted(gt.gt_ev_by_action.values(), reverse=True)
        if gt.gt_optimal_action == target_action and len(sorted_evs) >= 2 and (sorted_evs[0] - sorted_evs[1]) >= 2.5:
            return state, gt

    assert best_fallback is not None
    return best_fallback


def generate_reference_solver_code(state: TableState) -> str:
    """Generate a clean, self-contained, sandbox-safe Python solver script for any TableState.

    Used for unit verification, live demo reference runs, and Arena Neuro-Symbolic baseline.
    """
    state_json = json.dumps(state.to_dict())
    return (
        "```python\n"
        "import itertools, json, random\n"
        "from treys import Card, Evaluator\n"
        "from ortools.linear_solver import pywraplp\n\n"
        f"S = json.loads({state_json!r})\n"
        "ALL_CARDS = [r + s for r in '23456789TJQKA' for s in 'shdc']\n"
        "ev = Evaluator()\n\n"
        "def calc_eq(hero, board, v_range):\n"
        "    dead = set(hero) | set(board)\n"
        "    combos = [(c[0], c[1]) for c in v_range if c[0] not in dead and c[1] not in dead and c[0] != c[1]]\n"
        "    if not combos:\n"
        "        return 0.5\n"
        "    h_i = [Card.new(c) for c in hero]\n"
        "    b_i = [Card.new(c) for c in board]\n"
        "    c_i = [([Card.new(a), Card.new(b)], {a, b}) for a, b in combos]\n"
        "    w = 0.0\n"
        "    n = 0\n"
        "    if len(board) == 5:\n"
        "        hs = ev.evaluate(b_i, h_i)\n"
        "        for vi, _ in c_i:\n"
        "            vs = ev.evaluate(b_i, vi)\n"
        "            w += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)\n"
        "            n += 1\n"
        "        return w / n\n"
        "    rem = [c for c in ALL_CARDS if c not in dead]\n"
        "    rem_i = {c: Card.new(c) for c in rem}\n"
        "    if len(board) == 4:\n"
        "        for vi, vset in c_i:\n"
        "            for rc in rem:\n"
        "                if rc in vset:\n"
        "                    continue\n"
        "                fb = b_i + [rem_i[rc]]\n"
        "                hs = ev.evaluate(fb, h_i)\n"
        "                vs = ev.evaluate(fb, vi)\n"
        "                w += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)\n"
        "                n += 1\n"
        "        return w / n\n"
        "    if len(board) == 3 and len(c_i) * len(rem) * (len(rem) - 1) // 2 <= 6500:\n"
        "        for c1, c2 in itertools.combinations(rem, 2):\n"
        "            fb = b_i + [rem_i[c1], rem_i[c2]]\n"
        "            hs = ev.evaluate(fb, h_i)\n"
        "            for vi, vset in c_i:\n"
        "                if c1 in vset or c2 in vset:\n"
        "                    continue\n"
        "                vs = ev.evaluate(fb, vi)\n"
        "                w += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)\n"
        "                n += 1\n"
        "        return w / n\n"
        "    rng = random.Random(42)\n"
        "    need = 5 - len(board)\n"
        "    for _ in range(600):\n"
        "        vi, vset = rng.choice(c_i)\n"
        "        avail = [c for c in rem if c not in vset]\n"
        "        draw = rng.sample(avail, need)\n"
        "        fb = b_i + [rem_i[c] for c in draw]\n"
        "        hs = ev.evaluate(fb, h_i)\n"
        "        vs = ev.evaluate(fb, vi)\n"
        "        w += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)\n"
        "        n += 1\n"
        "    return w / n\n\n"
        "def action_ev(a, pot, tc, r, eq, fe, eq_c):\n"
        "    if a == 'fold': return 0.0\n"
        "    if a == 'check': return eq * pot\n"
        "    if a == 'call': return eq * (pot + tc) - tc\n"
        "    return fe * pot + (1.0 - fe) * (eq_c * (pot + 2.0 * r - tc) - r)\n\n"
        "eq = calc_eq(S['hero_cards'], S['board'], S['villain_range'])\n"
        "pot, tc = S['pot'], S['to_call']\n"
        "actions = S['legal_actions']\n"
        "sizes = S['action_sizes']\n"
        "if S['spot_type'] == 'nash_lp':\n"
        "    strats = list(S['villain_strategies'].keys())\n"
        "    M = {a: {} for a in actions}\n"
        "    for s_name in strats:\n"
        "        spec = S['villain_strategies'][s_name]\n"
        "        sr = spec.get('range', [])\n"
        "        eq_s = calc_eq(S['hero_cards'], S['board'], sr) if sr else eq\n"
        "        cr = spec.get('call_range', [])\n"
        "        eq_c = calc_eq(S['hero_cards'], S['board'], cr) if cr else eq_s\n"
        "        fe_map = spec.get('fold_eq', {})\n"
        "        for a in actions:\n"
        "            M[a][s_name] = action_ev(a, pot, tc, sizes.get(a, 0.0), eq_s, fe_map.get(a, 0.0), eq_c)\n"
        "    solver = pywraplp.Solver.CreateSolver('GLOP')\n"
        "    p = {a: solver.NumVar(0.0, 1.0, a) for a in actions}\n"
        "    v = solver.NumVar(-solver.infinity(), solver.infinity(), 'v')\n"
        "    solver.Add(sum(p[a] for a in actions) == 1.0)\n"
        "    for s_name in strats:\n"
        "        solver.Add(sum(p[a] * M[a][s_name] for a in actions) >= v)\n"
        "    solver.Maximize(v)\n"
        "    solver.Solve()\n"
        "    nash = {a: round(p[a].solution_value(), 6) for a in actions}\n"
        "    gv = round(v.solution_value(), 4)\n"
        "    best_a = max(actions, key=lambda a: (nash[a], a))\n"
        "    ev_by_a = {a: round(min(M[a][s] for s in strats), 4) for a in actions}\n"
        "    print(json.dumps({'action': best_a, 'equity': round(eq, 6), 'ev_by_action': ev_by_a, 'nash_strategy': nash, 'game_value': gv}))\n"
        "else:\n"
        "    cr = S.get('villain_call_range', [])\n"
        "    eq_c = calc_eq(S['hero_cards'], S['board'], cr) if cr else eq\n"
        "    fe_map = S.get('fold_equities', {})\n"
        "    ev_by_a = {a: round(action_ev(a, pot, tc, sizes.get(a, 0.0), eq, fe_map.get(a, 0.0), eq_c), 4) for a in actions}\n"
        "    best_a = max(actions, key=lambda a: (ev_by_a[a], a))\n"
        "    print(json.dumps({'action': best_a, 'equity': round(eq, 6), 'ev_by_action': ev_by_a}))\n"
        "```\n"
    )


def _gen_spot_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    kind, idx, seed = args
    rng = random.Random(seed + idx * 9973)
    if kind == "easy":
        st, gt = generate_easy_spot(idx, rng)
    elif kind == "medium":
        st, gt = generate_medium_spot(idx, rng)
    elif kind == "hard":
        st, gt = generate_hard_nash_spot(idx, rng, is_ood=False)
    elif kind == "ood_flop":
        st, gt = generate_ood_flop_spot(idx, rng)
    else:
        st, gt = generate_hard_nash_spot(idx, rng, is_ood=True)
    return {
        "spot_id": st.spot_id,
        "difficulty": st.difficulty,
        "spot_type": st.spot_type,
        "prompt_text": build_poker_prompt(st),
        "state_json": json.dumps(st.to_dict()),
        "gt_json": json.dumps(gt.to_dict()),
    }


def build_split_records(
    n_easy: int,
    n_medium: int,
    n_hard: int,
    seed: int,
    workers: int = 1,
) -> List[Dict[str, Any]]:
    """Generate a list of serialized dataset rows (prompt + state_json + gt_json)."""
    jobs: List[Tuple[str, int, int]] = (
        [("easy", i, seed) for i in range(n_easy)]
        + [("medium", i, seed + 100000) for i in range(n_medium)]
        + [("hard", i, seed + 200000) for i in range(n_hard)]
    )
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_gen_spot_worker, jobs))
    return [_gen_spot_worker(j) for j in jobs]


def build_ood_records(n_flop: int = 15, n_nash: int = 15, seed: int = 99999) -> List[Dict[str, Any]]:
    """Generate 30 OOD Stress Test spots (15 Flop Deep-Stack 5-Action + 15 4x4 Nash LP)."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    for i in range(n_flop):
        st, gt = generate_ood_flop_spot(i, rng)
        rows.append(
            {
                "spot_id": st.spot_id,
                "difficulty": "ood",
                "spot_type": st.spot_type,
                "prompt_text": build_poker_prompt(st),
                "state_json": json.dumps(st.to_dict()),
                "gt_json": json.dumps(gt.to_dict()),
            }
        )

    for i in range(n_nash):
        st, gt = generate_hard_nash_spot(i, rng, is_ood=True)
        rows.append(
            {
                "spot_id": st.spot_id,
                "difficulty": "ood",
                "spot_type": st.spot_type,
                "prompt_text": build_poker_prompt(st),
                "state_json": json.dumps(st.to_dict()),
                "gt_json": json.dumps(gt.to_dict()),
            }
        )

    return rows


def save_dataset_split(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    """Save split as JSONL + HuggingFace Dataset (if `datasets` installed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "spots.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    try:
        from datasets import Dataset

        ds = Dataset.from_list(rows)
        ds.save_to_disk(str(out_dir))
    except ImportError:
        pass


def load_dataset_split(split_dir: Path) -> List[Dict[str, Any]]:
    """Load split rows from JSONL (works without HuggingFace `datasets`)."""
    jsonl_path = split_dir / "spots.jsonl"
    if jsonl_path.exists():
        rows = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows
    from datasets import load_from_disk

    return list(load_from_disk(str(split_dir)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate VeriSolve-RL Poker GRPO datasets.")
    default_root = "/content" if os.path.exists("/content") else str(Path(__file__).resolve().parent.parent / "results" / "poker_datasets")
    parser.add_argument("--out-root", type=str, default=default_root)
    parser.add_argument("--train-per-tier", type=int, default=200)
    parser.add_argument("--eval-per-tier", type=int, default=50)
    parser.add_argument("--ood-per-type", type=int, default=15)
    args, _ = parser.parse_known_args()

    out_root = Path(args.out_root)
    print(f"[poker_dataset_gen] Generating train ({args.train_per_tier*3}), eval ({args.eval_per_tier*3}), OOD ({args.ood_per_type*2}) in {out_root}...")

    train_rows = build_split_records(args.train_per_tier, args.train_per_tier, args.train_per_tier, seed=42)
    save_dataset_split(train_rows, out_root / "poker_train_ds")
    print(f"  Saved {len(train_rows)} train spots.")

    eval_rows = build_split_records(args.eval_per_tier, args.eval_per_tier, args.eval_per_tier, seed=10042)
    save_dataset_split(eval_rows, out_root / "poker_eval_ds")
    print(f"  Saved {len(eval_rows)} eval spots.")

    ood_rows = build_ood_records(args.ood_per_type, args.ood_per_type, seed=99999)
    save_dataset_split(ood_rows, out_root / "poker_ood_ds")
    print(f"  Saved {len(ood_rows)} OOD spots.")


if __name__ == "__main__":
    main()
