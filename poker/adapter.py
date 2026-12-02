"""Standardized TableState interface, exact EV equations, and prompt formatting
for VeriSolve-RL's Neuro-Symbolic Texas Hold'em Poker Agent.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

FULL_RANKS: str = "23456789TJQKA"
FULL_SUITS: str = "shdc"
ALL_CARDS: Tuple[str, ...] = tuple(r + s for r in FULL_RANKS for s in FULL_SUITS)

SUIT_SYMBOLS: Dict[str, str] = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}

POKER_SYSTEM_PROMPT: str = (
    "You are an expert neuro-symbolic Texas Hold'em poker solver.\n"
    "Respond ONLY with a single concise ```python ... ``` code block and NOTHING else.\n"
    "No explanations, no reasoning text, no markdown outside the code block.\n"
    "Allowed imports ONLY: poker_tools, treys, ortools, z3, itertools, collections, math, random, json.\n"
    "Do NOT import numpy or scipy.\n"
    "Symbolic primitives available in sandbox:\n"
    "  1. Exact hand equity via `treys`:\n"
    "     from poker_tools import hand_equity\n"
    "     eq = hand_equity(hero_cards, board, villain_range)  # pass whole range list directly -> float in [0.0, 1.0]\n"
    "  2. Zero-sum Minimax Nash Equilibrium LP via OR-Tools GLOP:\n"
    "     from ortools.linear_solver import pywraplp\n"
    "     # Keep villain_strategies as a dict keyed by strategy name string (M[a][s_name]).\n"
    "     solver = pywraplp.Solver.CreateSolver('GLOP')\n"
    "     p = {a: solver.NumVar(0.0, 1.0, a) for a in legal_actions}\n"
    "     v = solver.NumVar(-solver.infinity(), solver.infinity(), 'v')\n"
    "     solver.Add(sum(p[a] for a in legal_actions) == 1.0)\n"
    "     for s in strats: solver.Add(sum(p[a] * M[a][s] for a in legal_actions) >= v)\n"
    "     solver.Maximize(v); solver.Solve()\n"
    "ALWAYS output via `import json; print(json.dumps(result))` (never `print(result)`) as the ONLY stdout line."
)


@dataclass
class TableState:
    """Domain-agnostic poker decision spot usable by dataset, arena, Gradio, and web bridge."""

    spot_id: str
    difficulty: str  # "easy", "medium", "hard", "ood", "live"
    spot_type: str  # "river_exact", "turn_draw_multi", "flop_deep_multi", "nash_lp"
    street: str  # "preflop", "flop", "turn", "river"
    hero_cards: List[str]
    board: List[str]
    pot: float  # Total pot currently on table (includes villain's current bet)
    to_call: float  # Additional chips hero must put in to call (0.0 if can check)
    hero_stack: float  # Hero remaining chips behind
    villain_stack: float  # Villain remaining chips behind
    legal_actions: List[str]
    action_sizes: Dict[str, float]  # Additional chips hero puts in for each legal action
    villain_range: List[List[str]]  # List of 2-card villain combos [["Ah", "Kd"], ...]
    fold_equities: Dict[str, float] = field(default_factory=dict)
    villain_call_range: List[List[str]] = field(default_factory=list)
    # For nash_lp spots: villain counter-strategies mapped to per-action fold_eq and call_range
    villain_strategies: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TableState":
        return cls(
            spot_id=str(data["spot_id"]),
            difficulty=str(data.get("difficulty", "live")),
            spot_type=str(data.get("spot_type", "river_exact")),
            street=str(data.get("street", "river")),
            hero_cards=list(data["hero_cards"]),
            board=list(data.get("board", [])),
            pot=float(data["pot"]),
            to_call=float(data.get("to_call", 0.0)),
            hero_stack=float(data.get("hero_stack", 1000.0)),
            villain_stack=float(data.get("villain_stack", 1000.0)),
            legal_actions=list(data["legal_actions"]),
            action_sizes={str(k): float(v) for k, v in data.get("action_sizes", {}).items()},
            villain_range=[list(c) for c in data.get("villain_range", [])],
            fold_equities={str(k): float(v) for k, v in data.get("fold_equities", {}).items()},
            villain_call_range=[list(c) for c in data.get("villain_call_range", [])],
            villain_strategies=dict(data.get("villain_strategies", {})),
            notes=str(data.get("notes", "")),
        )


def format_card_pretty(card: str) -> str:
    """Convert 'As' -> 'A♠'."""
    if not card or len(card) != 2:
        return str(card)
    rank = "10" if card[0] == "T" else card[0]
    return f"{rank}{SUIT_SYMBOLS.get(card[1], card[1])}"


def format_cards_pretty(cards: Sequence[str]) -> str:
    return " ".join(format_card_pretty(c) for c in cards)


def compute_exact_equity_treys(
    hero_cards: Sequence[str],
    board: Sequence[str],
    villain_range: Sequence[Sequence[str]],
    mc_samples: int = 400,
    seed: int = 42,
) -> float:
    """Compute Hero's equity against `villain_range` using `treys`.

    - River (5 board cards): exact enumeration over all valid villain combos.
    - Turn (4 board cards): exact enumeration over all valid combos × all 44 river cards.
    - Flop (3 board cards): exact enumeration if total evals <= 6000, else seeded MC.
    - Preflop (0 board cards): seeded MC over random 5-card boards.
    """
    from treys import Card, Evaluator

    evaluator = Evaluator()
    hero_set = set(hero_cards)
    board_set = set(board)
    dead_base = hero_set | board_set

    valid_combos = [
        (c[0], c[1])
        for c in villain_range
        if len(c) == 2 and c[0] != c[1] and c[0] not in dead_base and c[1] not in dead_base
    ]
    if not valid_combos:
        return 0.5

    hero_int = [Card.new(c) for c in hero_cards]
    board_int = [Card.new(c) for c in board]
    combo_ints = [([Card.new(c0), Card.new(c1)], {c0, c1}) for c0, c1 in valid_combos]

    wins = 0.0
    total = 0

    if len(board) == 5:
        h_score = evaluator.evaluate(board_int, hero_int)
        for v_int, _ in combo_ints:
            v_score = evaluator.evaluate(board_int, v_int)
            if h_score < v_score:
                wins += 1.0
            elif h_score == v_score:
                wins += 0.5
            total += 1
        return wins / max(total, 1)

    remaining_cards = [c for c in ALL_CARDS if c not in dead_base]
    remaining_ints = {c: Card.new(c) for c in remaining_cards}

    if len(board) == 4:
        # Exact enumeration over all remaining river cards per villain combo.
        for v_int, v_set in combo_ints:
            for r_card in remaining_cards:
                if r_card in v_set:
                    continue
                full_board = board_int + [remaining_ints[r_card]]
                h_score = evaluator.evaluate(full_board, hero_int)
                v_score = evaluator.evaluate(full_board, v_int)
                if h_score < v_score:
                    wins += 1.0
                elif h_score == v_score:
                    wins += 0.5
                total += 1
        return wins / max(total, 1)

    if len(board) == 3:
        # Exact if <= 6000 evaluations (~55ms), otherwise deterministic Monte Carlo.
        num_pairs = len(remaining_cards) * (len(remaining_cards) - 1) // 2
        if len(combo_ints) * num_pairs <= 6500:
            for c1, c2 in itertools.combinations(remaining_cards, 2):
                full_board = board_int + [remaining_ints[c1], remaining_ints[c2]]
                h_score = evaluator.evaluate(full_board, hero_int)
                for v_int, v_set in combo_ints:
                    if c1 in v_set or c2 in v_set:
                        continue
                    v_score = evaluator.evaluate(full_board, v_int)
                    if h_score < v_score:
                        wins += 1.0
                    elif h_score == v_score:
                        wins += 0.5
                    total += 1
            return wins / max(total, 1)

        rng = random.Random(seed)
        for _ in range(mc_samples):
            v_int, v_set = rng.choice(combo_ints)
            avail = [c for c in remaining_cards if c not in v_set]
            c1, c2 = rng.sample(avail, 2)
            full_board = board_int + [remaining_ints[c1], remaining_ints[c2]]
            h_score = evaluator.evaluate(full_board, hero_int)
            v_score = evaluator.evaluate(full_board, v_int)
            if h_score < v_score:
                wins += 1.0
            elif h_score == v_score:
                wins += 0.5
            total += 1
        return wins / max(total, 1)

    # Preflop (0 board cards) or partial board: deterministic MC
    rng = random.Random(seed)
    need = 5 - len(board)
    for _ in range(mc_samples):
        v_int, v_set = rng.choice(combo_ints)
        avail = [c for c in remaining_cards if c not in v_set]
        draw = rng.sample(avail, need)
        full_board = board_int + [remaining_ints[c] for c in draw]
        h_score = evaluator.evaluate(full_board, hero_int)
        v_score = evaluator.evaluate(full_board, v_int)
        if h_score < v_score:
            wins += 1.0
        elif h_score == v_score:
            wins += 0.5
        total += 1
    return wins / max(total, 1)


def compute_action_ev(
    action: str,
    pot: float,
    to_call: float,
    action_size: float,
    equity_vs_range: float,
    fold_eq: float = 0.0,
    equity_when_called: Optional[float] = None,
) -> float:
    """Exact net chip EV relative to folding (`EV(fold) = 0.0`)."""
    if action == "fold":
        return 0.0
    if action == "check":
        return equity_vs_range * pot
    if action == "call":
        return equity_vs_range * (pot + to_call) - to_call
    # Raising or betting action putting `action_size` additional chips in:
    eq_call = equity_vs_range if equity_when_called is None else equity_when_called
    r = action_size
    return fold_eq * pot + (1.0 - fold_eq) * (eq_call * (pot + 2.0 * r - to_call) - r)


def solve_nash_lp_ortools(
    actions: Sequence[str],
    villain_strats: Sequence[str],
    payoff_matrix: Dict[str, Dict[str, float]],
) -> Tuple[Dict[str, float], float, str]:
    """Solve Row-player (Hero) zero-sum Nash Equilibrium LP using OR-Tools GLOP.

    Maximize v
    s.t. sum_a p[a] * M[a][j] >= v   for each villain strategy j
         sum_a p[a] == 1,  p[a] >= 0
    Returns (nash_strategy, game_value, best_pure_action_in_nash).
    """
    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("GLOP")
    if solver is None:
        raise RuntimeError("Failed to create OR-Tools GLOP solver")

    inf = solver.infinity()
    p_vars = {a: solver.NumVar(0.0, 1.0, f"p_{a}") for a in actions}
    v_var = solver.NumVar(-inf, inf, "game_value")

    solver.Add(sum(p_vars[a] for a in actions) == 1.0)
    for vs in villain_strats:
        solver.Add(sum(p_vars[a] * payoff_matrix[a][vs] for a in actions) >= v_var)

    solver.Maximize(v_var)
    status = solver.Solve()
    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError(f"GLOP LP failed with status={status}")

    strategy = {a: round(float(p_vars[a].solution_value()), 6) for a in actions}
    game_value = round(float(v_var.solution_value()), 4)
    best_action = max(actions, key=lambda a: (strategy[a], a))
    return strategy, game_value, best_action


def build_poker_prompt(state: TableState) -> str:
    """Build a crisp, unambiguous mathematical prompt for a TableState spot."""
    if state.spot_type == "nash_lp":
        lines = [
            f"Solve this Texas Hold'em Game-Theory Nash Equilibrium spot ({state.street.upper()}).",
            f"Hero cards: {json.dumps(state.hero_cards)}",
            f"Board: {json.dumps(state.board)}",
            f"Pot (includes villain's bet): {state.pot:.1f} chips | To call: {state.to_call:.1f} chips",
            f"Legal actions: {json.dumps(state.legal_actions)}",
            f"Action sizes (additional chips hero puts in): {json.dumps(state.action_sizes)}",
            f"Villain baseline range ({len(state.villain_range)} combos): {json.dumps(state.villain_range)}",
            "Villain counter-strategies (each specifies 'range' for showdown/call equity, 'fold_eq' per raise action, and 'call_range' when hero raises):",
            json.dumps(state.villain_strategies),
            "",
            "Exact EV equations (net chips relative to folding) against villain strategy s:",
            "  - Let eq_s = exact treys equity vs s['range'] (or villain_range if s has no 'range').",
            "  - Let eq_call_s = exact treys equity vs s['call_range'] (or eq_s if s has no 'call_range').",
            "  - EV(fold, s) = 0.0",
            "  - EV(check, s) = eq_s * pot",
            "  - EV(call, s) = eq_s * (pot + to_call) - to_call",
            "  - For raise action a putting in R = action_sizes[a] against villain strategy s:",
            "      EV(a, s) = fold_eq[a] * pot + (1 - fold_eq[a]) * (eq_call_s * (pot + 2*R - to_call) - R)",
            "  - Report 'equity' as Hero's exact treys equity vs the top-level villain_range.",
            "",
            "Task:",
            "1. Compute exact treys equities on the given board (for a 4-card turn, enumerate all remaining river cards).",
            "2. Build the payoff matrix M[a][s] = EV(a, s) for every legal action a and villain strategy s.",
            "3. Solve the zero-sum minimax Nash Equilibrium LP using ortools.linear_solver.pywraplp (GLOP):",
            "   maximize v subject to sum_a p[a] * M[a][s] >= v for all s, sum_a p[a] == 1, p[a] >= 0.",
            "4. Set ev_by_action[a] = min_s M[a][s] (guaranteed minimax EV of pure action a),",
            "   and set action = argmax_a nash_strategy[a].",
            "",
            "Print ONLY one JSON object as the final line:",
            '{"action": "<best_nash_action>", "equity": <float>, "ev_by_action": {<action>: <float>, ...}, '
            '"nash_strategy": {<action>: <float>, ...}, "game_value": <float>}',
        ]
        return "\n".join(lines)

    # Standard EV maximization spots (river_exact, turn_draw_multi, flop_deep_multi)
    lines = [
        f"Solve this Texas Hold'em Expected Value (EV) decision spot ({state.street.upper()}).",
        f"Hero cards: {json.dumps(state.hero_cards)}",
        f"Board: {json.dumps(state.board)}",
        f"Pot (includes villain's bet): {state.pot:.1f} chips | To call: {state.to_call:.1f} chips",
        f"Hero stack: {state.hero_stack:.1f} | Villain stack: {state.villain_stack:.1f}",
        f"Legal actions: {json.dumps(state.legal_actions)}",
        f"Action sizes (additional chips hero puts in): {json.dumps(state.action_sizes)}",
        f"Villain range ({len(state.villain_range)} combos): {json.dumps(state.villain_range)}",
    ]
    if state.fold_equities:
        lines.append(f"Fold equity by raise action: {json.dumps(state.fold_equities)}")
    if state.villain_call_range:
        lines.append(
            f"Villain calling range if hero raises ({len(state.villain_call_range)} combos): "
            f"{json.dumps(state.villain_call_range)}"
        )

    lines.extend(
        [
            "",
            "Exact EV equations (net chips relative to folding):",
            "  - EV(fold) = 0.0",
            "  - EV(check) = equity * pot",
            "  - EV(call) = equity * (pot + to_call) - to_call",
            "  - EV(raise_X) = fold_eq * pot + (1 - fold_eq) * (eq_when_called * (pot + 2*R - to_call) - R)",
            "    where R = action_sizes[raise_X], equity is Hero's treys equity vs villain_range,",
            "    and eq_when_called is Hero's treys equity vs villain_call_range (or villain_range if not given).",
            "",
            "Compute equity using treys (exact enumeration on River/Turn; exact or >=500 Monte Carlo runouts on Flop).",
            "Choose the legal action with the highest EV.",
            "Print ONLY one JSON object as the final line:",
            '{"action": "<best_legal_action>", "equity": <float>, "ev_by_action": {<action>: <float>, ...}}',
        ]
    )
    return "\n".join(lines)
