"""Standalone symbolic hand-equity primitive for VeriSolve-RL's AST Sandbox.

Provides pure `treys`-backed poker hand evaluation and exact/Monte Carlo equity
calculation with zero imports from `poker.*` or any validator module, ensuring
complete isolation inside `verifier_sandbox.py`.
"""

from __future__ import annotations

import itertools
import random
from typing import Sequence

_ALL_CARDS = tuple(r + s for r in "23456789TJQKA" for s in "shdc")


def hand_rank(hole_cards: Sequence[str], board: Sequence[str]) -> int:
    """Return exact `treys` hand rank integer (lower = stronger; 1 = Royal Flush)."""
    from treys import Card, Evaluator

    ev = Evaluator()
    return int(ev.evaluate([Card.new(c) for c in board], [Card.new(c) for c in hole_cards]))


def _normalize_hand(hand: Sequence[str] | str) -> list[str]:
    """Normalize ['As', 'Kh'] or 'AsKh' -> ['As', 'Kh']."""
    if isinstance(hand, str):
        s = hand.strip().replace(" ", "")
        if len(s) == 4:
            return [s[:2], s[2:]]
        return []
    if len(hand) == 1 and isinstance(hand[0], str) and len(hand[0]) == 4:
        return [hand[0][:2], hand[0][2:]]
    return [str(c) for c in hand]


def _normalize_range(villain_range: Sequence[object] | str) -> list[tuple[str, str]]:
    """Normalize a single hand ['As','Kh'] / 'AsKh' OR a list of combos [['As','Kh'], ...] / ['AsKh', ...]."""
    if isinstance(villain_range, str):
        h = _normalize_hand(villain_range)
        return [(h[0], h[1])] if len(h) == 2 else []
    vr = list(villain_range)
    if not vr:
        return []
    # Single 2-card hand passed directly as ['As', 'Kh']
    if len(vr) == 2 and all(isinstance(x, str) and len(x) == 2 for x in vr):
        return [(vr[0], vr[1])]
    combos: list[tuple[str, str]] = []
    for item in vr:
        h = _normalize_hand(item)  # type: ignore[arg-type]
        if len(h) == 2:
            combos.append((h[0], h[1]))
    return combos


def hand_equity(
    hero_cards: Sequence[str] | str,
    board: Sequence[str] | str,
    villain_range: Sequence[object] | str,
    mc_samples: int = 500,
    seed: int = 42,
) -> float:
    """Compute Hero's equity in [0.0, 1.0] against `villain_range` (range OR single combo) on `board`.

    - River (5 board cards): exact enumeration over all valid villain combos.
    - Turn (4 board cards): exact enumeration over all valid combos x remaining river cards.
    - Flop (3 board cards): exact enumeration if <= 6500 evals, else seeded Monte Carlo.
    - Preflop (0 board cards): seeded Monte Carlo over 5-card runouts.
    """
    from treys import Card, Evaluator

    ev = Evaluator()
    hero_list = _normalize_hand(hero_cards)
    if isinstance(board, str):
        bs = board.strip().replace(" ", "")
        board_list = [bs[i : i + 2] for i in range(0, len(bs), 2)]
    else:
        board_list = [str(c) for c in board]
    if len(hero_list) != 2:
        return 0.5

    dead = set(hero_list) | set(board_list)
    parsed_combos = _normalize_range(villain_range)
    valid = [
        (c0, c1)
        for c0, c1 in parsed_combos
        if c0 != c1 and c0 not in dead and c1 not in dead and c0 in _ALL_CARDS and c1 in _ALL_CARDS
    ]
    if not valid:
        return 0.5

    h_i = [Card.new(c) for c in hero_list]
    b_i = [Card.new(c) for c in board_list]
    c_i = [([Card.new(a), Card.new(b)], {a, b}) for a, b in valid]

    wins = 0.0
    total = 0

    if len(board_list) == 5:
        hs = ev.evaluate(b_i, h_i)
        for vi, _ in c_i:
            vs = ev.evaluate(b_i, vi)
            wins += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)
            total += 1
        return wins / max(total, 1)

    rem = [c for c in _ALL_CARDS if c not in dead]
    rem_i = {c: Card.new(c) for c in rem}

    if len(board_list) == 4:
        for vi, vset in c_i:
            for rc in rem:
                if rc in vset:
                    continue
                fb = b_i + [rem_i[rc]]
                hs = ev.evaluate(fb, h_i)
                vs = ev.evaluate(fb, vi)
                wins += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)
                total += 1
        return wins / max(total, 1)

    if len(board_list) == 3:
        num_pairs = len(rem) * (len(rem) - 1) // 2
        if len(c_i) * num_pairs <= 6500:
            for c1, c2 in itertools.combinations(rem, 2):
                fb = b_i + [rem_i[c1], rem_i[c2]]
                hs = ev.evaluate(fb, h_i)
                for vi, vset in c_i:
                    if c1 in vset or c2 in vset:
                        continue
                    vs = ev.evaluate(fb, vi)
                    wins += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)
                    total += 1
            return wins / max(total, 1)

    rng = random.Random(seed)
    need = 5 - len(board_list)
    for _ in range(mc_samples):
        vi, vset = rng.choice(c_i)
        avail = [c for c in rem if c not in vset]
        draw = rng.sample(avail, need)
        fb = b_i + [rem_i[c] for c in draw]
        hs = ev.evaluate(fb, h_i)
        vs = ev.evaluate(fb, vi)
        wins += 1.0 if hs < vs else (0.5 if hs == vs else 0.0)
        total += 1
    return wins / max(total, 1)
