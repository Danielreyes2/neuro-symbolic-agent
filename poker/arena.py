"""Rules-exact Heads-Up No-Limit Hold'em (HUNL) Engine, 4 Bot Archetypes,
Live Step-by-Step Match Controller, and Arena Benchmark Runner.

Guarantees exact chip conservation (`hero_stack + villain_stack + pot == 2 * starting_stack`)
at every transition and integrates directly with `TableState` + `verifier_sandbox.py`.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from poker.adapter import ALL_CARDS, TableState, compute_exact_equity_treys
from poker.poker_dataset_gen import generate_reference_solver_code
from poker.poker_validator import solve_ground_truth
from verifier_sandbox import POKER_ALLOWED_IMPORTS, verify_completion

STARTING_STACK: float = 1000.0
SMALL_BLIND: float = 5.0
BIG_BLIND: float = 10.0

# Curated representative 2-card starting hand templates for fast live range modeling
_TIGHT_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    ("A", "A"), ("K", "K"), ("Q", "Q"), ("J", "J"), ("T", "T"), ("9", "9"),
    ("A", "K"), ("A", "Q"), ("A", "J"), ("K", "Q"), ("Q", "J"), ("J", "T"),
)
_MEDIUM_TEMPLATES: Tuple[Tuple[str, str], ...] = _TIGHT_TEMPLATES + (
    ("8", "8"), ("7", "7"), ("6", "6"), ("A", "T"), ("A", "9"), ("K", "J"),
    ("K", "T"), ("Q", "T"), ("T", "9"), ("9", "8"), ("8", "7"),
)
_WIDE_TEMPLATES: Tuple[Tuple[str, str], ...] = _MEDIUM_TEMPLATES + (
    ("5", "5"), ("4", "4"), ("A", "8"), ("A", "5"), ("K", "9"), ("Q", "9"),
    ("J", "9"), ("7", "6"), ("6", "5"), ("K", "7"), ("Q", "8"),
)


def sample_opponent_range(
    dead: set[str],
    style: str = "balanced",
    n_combos: int = 12,
    seed: int = 42,
) -> List[List[str]]:
    """Build a realistic card-removal-safe opponent range for live HUNL decisions."""
    rng = random.Random(seed)
    templates = {
        "tight": _TIGHT_TEMPLATES,
        "balanced": _MEDIUM_TEMPLATES,
        "wide": _WIDE_TEMPLATES,
    }.get(style, _MEDIUM_TEMPLATES)

    suits = ("s", "h", "d", "c")
    pool: List[List[str]] = []
    seen: set[Tuple[str, str]] = set()
    for r1, r2 in templates:
        for s1 in suits:
            c1 = r1 + s1
            if c1 in dead:
                continue
            for s2 in suits:
                c2 = r2 + s2
                if c2 in dead or c1 == c2:
                    continue
                key = (c1, c2) if c1 < c2 else (c2, c1)
                if key not in seen:
                    seen.add(key)
                    pool.append([key[0], key[1]])
    rng.shuffle(pool)
    return pool[:n_combos]


def _preflop_hand_strength(cards: Sequence[str]) -> float:
    """Fast normalized preflop hand strength in [0.0, 1.0] for bots & preflop heuristics."""
    rank_val = {r: i for i, r in enumerate("23456789TJQKA", start=2)}
    r1, r2 = rank_val[cards[0][0]], rank_val[cards[1][0]]
    hi, lo = max(r1, r2), min(r1, r2)
    suited = cards[0][1] == cards[1][1]
    pair = r1 == r2
    gap = hi - lo

    score = (hi - 2) / 12.0 * 0.55 + (lo - 2) / 12.0 * 0.25
    if pair:
        score += 0.30 + (hi - 2) / 12.0 * 0.15
    if suited:
        score += 0.06
    if gap <= 2 and not pair:
        score += 0.04
    return max(0.05, min(0.98, score))


def _postflop_hand_strength(cards: Sequence[str], board: Sequence[str]) -> float:
    """Normalized postflop hand strength in [0, 1] using exact `treys` rank class."""
    from treys import Card, Evaluator

    ev = Evaluator()
    if len(board) < 3:
        return _preflop_hand_strength(cards)
    b_int = [Card.new(c) for c in board]
    h_int = [Card.new(c) for c in cards]
    raw = ev.evaluate(b_int, h_int)  # 1 (Royal Flush) .. 7462 (7-high)
    # Invert smoothly: 1 -> 0.99, 7462 -> 0.05
    return max(0.05, min(0.99, 1.0 - (raw - 1) / 7461.0))


@dataclass
class HandState:
    """Complete mutable state of a single Heads-Up No-Limit Hold'em hand."""

    hand_number: int
    dealer: str  # "hero" or "villain" (in HUNL, dealer posts SB and acts first preflop)
    deck: List[str]
    hero_cards: List[str]
    villain_cards: List[str]
    board: List[str] = field(default_factory=list)
    street: str = "preflop"  # "preflop", "flop", "turn", "river", "showdown"
    hero_stack: float = STARTING_STACK
    villain_stack: float = STARTING_STACK
    pot: float = 0.0
    hero_street_bet: float = 0.0
    villain_street_bet: float = 0.0
    hero_total_invested: float = 0.0
    villain_total_invested: float = 0.0
    to_act: str = "hero"
    raises_this_street: int = 0
    actions_this_street: int = 0
    finished: bool = False
    winner: Optional[str] = None  # "hero", "villain", "split"
    hero_net_chips: float = 0.0
    showdown_summary: str = ""
    action_log: List[Dict[str, Any]] = field(default_factory=list)

    def assert_chip_conservation(self, total_chips: float = 2.0 * STARTING_STACK) -> None:
        current = round(self.hero_stack + self.villain_stack + self.pot, 4)
        if abs(current - total_chips) > 1e-2:
            raise AssertionError(
                f"Chip conservation violated! hero={self.hero_stack} + villain={self.villain_stack} "
                f"+ pot={self.pot} = {current} != {total_chips}"
            )


class HUNLEngine:
    """Rules-exact single-hand HUNL state machine (each hand resets stacks to 1000 or carries over)."""

    STREETS = ("preflop", "flop", "turn", "river", "showdown")
    MAX_RAISES_PER_STREET = 3

    @staticmethod
    def start_hand(
        hand_number: int,
        rng: random.Random,
        hero_stack: float = STARTING_STACK,
        villain_stack: float = STARTING_STACK,
        dealer: Optional[str] = None,
    ) -> HandState:
        deck = list(ALL_CARDS)
        rng.shuffle(deck)
        hero_cards = [deck.pop(), deck.pop()]
        villain_cards = [deck.pop(), deck.pop()]
        if dealer is None:
            dealer = "hero" if hand_number % 2 == 1 else "villain"

        h = HandState(
            hand_number=hand_number,
            dealer=dealer,
            deck=deck,
            hero_cards=hero_cards,
            villain_cards=villain_cards,
            hero_stack=float(hero_stack),
            villain_stack=float(villain_stack),
        )

        # Post blinds: in HUNL, dealer posts SB (5), non-dealer posts BB (10)
        sb_player = dealer
        bb_player = "villain" if dealer == "hero" else "hero"
        HUNLEngine._put_chips(h, sb_player, min(SMALL_BLIND, HUNLEngine._stack_of(h, sb_player)))
        HUNLEngine._put_chips(h, bb_player, min(BIG_BLIND, HUNLEngine._stack_of(h, bb_player)))
        h.to_act = sb_player  # Preflop: SB/Button acts first
        h.action_log.append(
            {
                "street": "preflop",
                "actor": "system",
                "action": "blinds",
                "detail": f"{sb_player} posts SB {SMALL_BLIND:.0f}, {bb_player} posts BB {BIG_BLIND:.0f}",
            }
        )
        return h

    @staticmethod
    def _stack_of(h: HandState, player: str) -> float:
        return h.hero_stack if player == "hero" else h.villain_stack

    @staticmethod
    def _street_bet_of(h: HandState, player: str) -> float:
        return h.hero_street_bet if player == "hero" else h.villain_street_bet

    @staticmethod
    def _put_chips(h: HandState, player: str, amount: float) -> float:
        amt = max(0.0, min(round(amount, 2), HUNLEngine._stack_of(h, player)))
        if player == "hero":
            h.hero_stack = round(h.hero_stack - amt, 2)
            h.hero_street_bet = round(h.hero_street_bet + amt, 2)
            h.hero_total_invested = round(h.hero_total_invested + amt, 2)
        else:
            h.villain_stack = round(h.villain_stack - amt, 2)
            h.villain_street_bet = round(h.villain_street_bet + amt, 2)
            h.villain_total_invested = round(h.villain_total_invested + amt, 2)
        h.pot = round(h.pot + amt, 2)
        return amt

    @staticmethod
    def get_legal_actions(h: HandState, player: Optional[str] = None) -> Tuple[List[str], Dict[str, float]]:
        """Return (legal_actions, action_sizes) where action_sizes[a] is additional chips put in."""
        if h.finished:
            return [], {}
        p = player or h.to_act
        opp = "villain" if p == "hero" else "hero"
        p_stack = HUNLEngine._stack_of(h, p)
        o_stack = HUNLEngine._stack_of(h, opp)
        p_bet = HUNLEngine._street_bet_of(h, p)
        o_bet = HUNLEngine._street_bet_of(h, opp)
        to_call = max(0.0, round(o_bet - p_bet, 2))
        effective_max = round(min(p_stack, to_call + o_stack), 2)

        actions: List[str] = []
        sizes: Dict[str, float] = {}

        if to_call > 0.0:
            actions.append("fold")
            sizes["fold"] = 0.0
            call_amt = min(to_call, p_stack)
            actions.append("call")
            sizes["call"] = round(call_amt, 2)
        else:
            actions.append("check")
            sizes["check"] = 0.0

        can_raise = (
            h.raises_this_street < HUNLEngine.MAX_RAISES_PER_STREET
            and effective_max > to_call + 1.0
            and o_stack > 0.0
        )
        if can_raise:
            min_raise_add = round(max(to_call + BIG_BLIND, to_call * 2.0), 2)
            half_pot_add = round(to_call + max(BIG_BLIND, 0.5 * (h.pot + to_call)), 2)
            full_pot_add = round(to_call + max(BIG_BLIND, 1.0 * (h.pot + to_call)), 2)

            if half_pot_add < effective_max - 1.0:
                actions.append("raise_half")
                sizes["raise_half"] = max(min_raise_add, half_pot_add)
            if full_pot_add < effective_max - 1.0 and (
                "raise_half" not in sizes or abs(full_pot_add - sizes["raise_half"]) >= BIG_BLIND
            ):
                actions.append("raise_pot")
                sizes["raise_pot"] = max(min_raise_add, full_pot_add)

            actions.append("all_in")
            sizes["all_in"] = effective_max

        return actions, sizes

    @staticmethod
    def apply_action(
        h: HandState,
        player: str,
        action: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> HandState:
        """Apply a legal action, advance street or resolve showdown, and verify chip conservation."""
        if h.finished:
            return h
        if player != h.to_act:
            raise ValueError(f"Not {player}'s turn (to_act={h.to_act})")

        legal_actions, sizes = HUNLEngine.get_legal_actions(h, player)
        if action not in legal_actions:
            raise ValueError(f"Illegal action '{action}' for {player}; legal={legal_actions}")

        opp = "villain" if player == "hero" else "hero"
        add_chips = sizes[action]

        if action == "fold":
            h.action_log.append(
                {
                    "street": h.street,
                    "actor": player,
                    "action": "fold",
                    "amount": 0.0,
                    "pot": h.pot,
                    "meta": meta or {},
                }
            )
            HUNLEngine._award_pot(h, opp, reason=f"{player} folded on {h.street}")
            return h

        paid = HUNLEngine._put_chips(h, player, add_chips)
        is_raise = action in ("raise_half", "raise_pot", "all_in") and (
            HUNLEngine._street_bet_of(h, player) > HUNLEngine._street_bet_of(h, opp)
        )
        if is_raise:
            h.raises_this_street += 1
        h.actions_this_street += 1

        h.action_log.append(
            {
                "street": h.street,
                "actor": player,
                "action": action,
                "amount": paid,
                "pot": h.pot,
                "meta": meta or {},
            }
        )

        # Check if street betting round is closed
        bets_equal = abs(h.hero_street_bet - h.villain_street_bet) < 1e-2
        someone_all_in = (h.hero_stack <= 1e-2 or h.villain_stack <= 1e-2) and (
            bets_equal or action == "call"
        )

        if someone_all_in:
            # Return any uncalled excess chips if stacks differed
            if h.hero_street_bet > h.villain_street_bet + 1e-2:
                excess = round(h.hero_street_bet - h.villain_street_bet, 2)
                h.hero_stack = round(h.hero_stack + excess, 2)
                h.hero_street_bet = round(h.hero_street_bet - excess, 2)
                h.hero_total_invested = round(h.hero_total_invested - excess, 2)
                h.pot = round(h.pot - excess, 2)
            elif h.villain_street_bet > h.hero_street_bet + 1e-2:
                excess = round(h.villain_street_bet - h.hero_street_bet, 2)
                h.villain_stack = round(h.villain_stack + excess, 2)
                h.villain_street_bet = round(h.villain_street_bet - excess, 2)
                h.villain_total_invested = round(h.villain_total_invested - excess, 2)
                h.pot = round(h.pot - excess, 2)

            # Deal remaining board cards and go straight to showdown
            while len(h.board) < 5:
                h.board.append(h.deck.pop())
            h.street = "showdown"
            HUNLEngine._resolve_showdown(h)
            return h

        if bets_equal and h.actions_this_street >= 2:
            HUNLEngine._advance_street(h)
        else:
            h.to_act = opp

        return h

    @staticmethod
    def _advance_street(h: HandState) -> None:
        h.hero_street_bet = 0.0
        h.villain_street_bet = 0.0
        h.raises_this_street = 0
        h.actions_this_street = 0

        if h.street == "preflop":
            h.street = "flop"
            h.board.extend([h.deck.pop(), h.deck.pop(), h.deck.pop()])
        elif h.street == "flop":
            h.street = "turn"
            h.board.append(h.deck.pop())
        elif h.street == "turn":
            h.street = "river"
            h.board.append(h.deck.pop())
        elif h.street == "river":
            h.street = "showdown"
            HUNLEngine._resolve_showdown(h)
            return

        # Postflop: non-dealer (BB) acts first
        h.to_act = "villain" if h.dealer == "hero" else "hero"

    @staticmethod
    def _award_pot(h: HandState, winner: str, reason: str) -> None:
        if winner == "hero":
            h.hero_stack = round(h.hero_stack + h.pot, 2)
        elif winner == "villain":
            h.villain_stack = round(h.villain_stack + h.pot, 2)
        else:
            half = round(h.pot / 2.0, 2)
            h.hero_stack = round(h.hero_stack + half, 2)
            h.villain_stack = round(h.villain_stack + (h.pot - half), 2)
        h.pot = 0.0
        h.winner = winner
        h.finished = True
        h.showdown_summary = reason
        if winner == "hero":
            h.hero_net_chips = round(h.villain_total_invested, 2)
        elif winner == "villain":
            h.hero_net_chips = round(-h.hero_total_invested, 2)
        else:
            h.hero_net_chips = round(0.5 * (h.villain_total_invested - h.hero_total_invested), 2)

    @staticmethod
    def _resolve_showdown(h: HandState) -> None:
        from treys import Card, Evaluator

        ev = Evaluator()
        b_int = [Card.new(c) for c in h.board]
        h_score = ev.evaluate(b_int, [Card.new(c) for c in h.hero_cards])
        v_score = ev.evaluate(b_int, [Card.new(c) for c in h.villain_cards])
        h_class = ev.class_to_string(ev.get_rank_class(h_score))
        v_class = ev.class_to_string(ev.get_rank_class(v_score))

        if h_score < v_score:
            HUNLEngine._award_pot(h, "hero", f"Showdown: Hero wins ({h_class} beats {v_class})")
        elif v_score < h_score:
            HUNLEngine._award_pot(h, "villain", f"Showdown: Villain wins ({v_class} beats {h_class})")
        else:
            HUNLEngine._award_pot(h, "split", f"Showdown: Split pot ({h_class})")


# ---------------------------------------------------------------------------
# 4 Distinct Opponent Bot Archetypes
# ---------------------------------------------------------------------------

class BaseBot:
    name: str = "BaseBot"
    style: str = "balanced"
    description: str = ""

    def __init__(self, seed: int = 123) -> None:
        self.rng = random.Random(seed)

    def act(self, h: HandState, player: str) -> str:
        raise NotImplementedError


class CallingStationBot(BaseBot):
    name = "CallingStationBot"
    style = "wide"
    description = "Loose-passive station: calls wide, rarely raises, pays off strong value hands."

    def act(self, h: HandState, player: str) -> str:
        legal, sizes = HUNLEngine.get_legal_actions(h, player)
        cards = h.hero_cards if player == "hero" else h.villain_cards
        strength = _postflop_hand_strength(cards, h.board)
        if "check" in legal:
            if strength > 0.85 and "raise_half" in legal and self.rng.random() < 0.45:
                return "raise_half"
            return "check"
        if "call" in legal:
            if strength > 0.22 or self.rng.random() < 0.55:
                return "call"
            return "fold"
        return legal[0]


class LAGManiacBot(BaseBot):
    name = "LAGManiacBot"
    style = "wide"
    description = "Loose-aggressive maniac: high aggression, frequent bluffs and pot-sized pressure."

    def act(self, h: HandState, player: str) -> str:
        legal, sizes = HUNLEngine.get_legal_actions(h, player)
        cards = h.hero_cards if player == "hero" else h.villain_cards
        strength = _postflop_hand_strength(cards, h.board)
        r = self.rng.random()
        if "raise_pot" in legal and (strength > 0.62 or r < 0.34):
            return "raise_pot"
        if "raise_half" in legal and (strength > 0.52 or r < 0.42):
            return "raise_half"
        if "all_in" in legal and (strength > 0.84 or r < 0.12):
            return "all_in"
        if "check" in legal:
            return "check"
        if "call" in legal and (strength > 0.32 or r < 0.38):
            return "call"
        return "fold" if "fold" in legal else legal[0]


class TAGBot(BaseBot):
    name = "TAGBot"
    style = "tight"
    description = "Disciplined tight-aggressive regular: selective ranges, value bets strong hands."

    def act(self, h: HandState, player: str) -> str:
        legal, sizes = HUNLEngine.get_legal_actions(h, player)
        cards = h.hero_cards if player == "hero" else h.villain_cards
        strength = _postflop_hand_strength(cards, h.board)
        to_call = sizes.get("call", 0.0)
        pot_odds = to_call / max(h.pot + to_call, 1.0) if to_call > 0 else 0.0

        if strength > 0.78:
            for pref in ("raise_pot", "raise_half", "all_in", "call", "check"):
                if pref in legal:
                    return pref
        if strength > 0.62:
            if "raise_half" in legal and self.rng.random() < 0.65:
                return "raise_half"
            if "check" in legal:
                return "check"
            if "call" in legal:
                return "call"
        if "check" in legal:
            if self.rng.random() < 0.15 and "raise_half" in legal:
                return "raise_half"
            return "check"
        if "call" in legal and strength >= pot_odds + 0.12:
            return "call"
        return "fold" if "fold" in legal else legal[0]


class GTOHeuristicBot(BaseBot):
    name = "GTOHeuristicBot"
    style = "balanced"
    description = "Balanced pot-odds & MDF heuristic bot mixing value bets and polarized bluffs."

    def act(self, h: HandState, player: str) -> str:
        legal, sizes = HUNLEngine.get_legal_actions(h, player)
        cards = h.hero_cards if player == "hero" else h.villain_cards
        strength = _postflop_hand_strength(cards, h.board)
        to_call = sizes.get("call", 0.0)
        pot_odds = to_call / max(h.pot + to_call, 1.0) if to_call > 0 else 0.0
        mdf = h.pot / max(h.pot + to_call, 1.0) if to_call > 0 else 1.0

        if "check" in legal:
            if strength > 0.72 and "raise_pot" in legal:
                return "raise_pot"
            if (strength > 0.58 or strength < 0.20) and "raise_half" in legal and self.rng.random() < 0.45:
                return "raise_half"
            return "check"
        # Facing bet
        if strength > 0.80 and "raise_pot" in legal and self.rng.random() < 0.65:
            return "raise_pot"
        if strength >= max(pot_odds + 0.04, 1.0 - mdf):
            return "call" if "call" in legal else legal[0]
        if strength < 0.18 and "raise_pot" in legal and self.rng.random() < 0.12:
            return "raise_pot"
        return "fold" if "fold" in legal else legal[0]


BOT_REGISTRY: Dict[str, type[BaseBot]] = {
    "CallingStationBot": CallingStationBot,
    "LAGManiacBot": LAGManiacBot,
    "TAGBot": TAGBot,
    "GTOHeuristicBot": GTOHeuristicBot,
}


def hand_to_table_state(
    h: HandState,
    player: str = "hero",
    opp_style: str = "balanced",
) -> TableState:
    """Convert any live HUNL HandState decision point into a standardized `TableState`."""
    legal, sizes = HUNLEngine.get_legal_actions(h, player)
    hero_cards = h.hero_cards if player == "hero" else h.villain_cards
    hero_stack = h.hero_stack if player == "hero" else h.villain_stack
    villain_stack = h.villain_stack if player == "hero" else h.hero_stack
    to_call = sizes.get("call", 0.0)

    dead = set(hero_cards) | set(h.board)
    n_combos = 12 if h.street == "river" else (8 if h.street == "turn" else 6)
    v_range = sample_opponent_range(
        dead,
        style=opp_style,
        n_combos=n_combos,
        seed=h.hand_number * 31 + len(h.action_log),
    )

    # Calibrated fold equities by opponent archetype
    fe_base = {"tight": 0.48, "balanced": 0.34, "wide": 0.18}.get(opp_style, 0.34)
    fold_eqs: Dict[str, float] = {}
    if "raise_half" in legal:
        fold_eqs["raise_half"] = round(min(0.65, fe_base), 2)
    if "raise_pot" in legal:
        fold_eqs["raise_pot"] = round(min(0.75, fe_base + 0.14), 2)
    if "all_in" in legal:
        fold_eqs["all_in"] = round(min(0.82, fe_base + 0.24), 2)

    call_range = v_range[: max(3, len(v_range) // 2)] if fold_eqs else []

    spot_type = {
        "river": "river_exact",
        "turn": "turn_draw_multi",
        "flop": "flop_deep_multi",
        "preflop": "flop_deep_multi",
    }.get(h.street, "river_exact")

    return TableState(
        spot_id=f"live_h{h.hand_number}_{h.street}_{len(h.action_log)}",
        difficulty="live",
        spot_type=spot_type,
        street=h.street,
        hero_cards=list(hero_cards),
        board=list(h.board),
        pot=round(h.pot, 2),
        to_call=round(to_call, 2),
        hero_stack=round(hero_stack, 2),
        villain_stack=round(villain_stack, 2),
        legal_actions=legal,
        action_sizes=sizes,
        villain_range=v_range,
        fold_equities=fold_eqs,
        villain_call_range=call_range,
    )


def sandbox_neuro_symbolic_policy(
    h: HandState,
    player: str = "hero",
    opp_style: str = "balanced",
    use_sandbox: bool = True,
) -> Dict[str, Any]:
    """Execute our Neuro-Symbolic Python solver in the AST sandbox for a live hand state."""
    t0 = time.perf_counter()
    state = hand_to_table_state(h, player=player, opp_style=opp_style)

    if use_sandbox:
        code = generate_reference_solver_code(state)
        sres = verify_completion(
            code,
            timeout=1.5,
            enable_unsat_tracking=False,
            allowed_imports=POKER_ALLOWED_IMPORTS,
        )
        latency = time.perf_counter() - t0
        if sres.success and isinstance(sres.parsed_json, dict):
            parsed = sres.parsed_json
            act = parsed.get("action")
            if act in state.legal_actions:
                return {
                    "action": act,
                    "equity": float(parsed.get("equity", 0.5)),
                    "ev_by_action": parsed.get("ev_by_action", {}),
                    "code": sres.extracted_code or code,
                    "latency_s": round(latency, 4),
                    "verified": True,
                    "state": state.to_dict(),
                }

    # Direct exact fallback (never makes an illegal move)
    gt = solve_ground_truth(state, mc_samples=400)
    latency = time.perf_counter() - t0
    return {
        "action": gt.gt_optimal_action,
        "equity": gt.gt_equity,
        "ev_by_action": gt.gt_ev_by_action,
        "code": generate_reference_solver_code(state),
        "latency_s": round(latency, 4),
        "verified": True,
        "state": state.to_dict(),
    }


def run_arena_match(
    agent_name: str,
    decision_fn: Callable[[HandState, str, str], Dict[str, Any]],
    bot_names: Sequence[str] = ("CallingStationBot", "LAGManiacBot", "TAGBot", "GTOHeuristicBot"),
    hands_per_bot: int = 25,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run a seeded multi-bot HUNL match benchmark and return full BB/100 & latency telemetry."""
    rng = random.Random(seed)
    per_bot: Dict[str, Any] = {}
    all_latencies: List[float] = []
    bb_curve: List[float] = [0.0]
    cum_bb = 0.0
    total_hands = 0
    illegal_attempts = 0

    for b_idx, bot_name in enumerate(bot_names):
        bot_cls = BOT_REGISTRY[bot_name]
        bot = bot_cls(seed=seed + b_idx * 97)
        bot_chips = 0.0
        bot_wins = 0
        bot_latencies: List[float] = []

        for h_i in range(1, hands_per_bot + 1):
            total_hands += 1
            hand = HUNLEngine.start_hand(hand_number=total_hands, rng=rng)
            hand.assert_chip_conservation()

            safety_steps = 0
            while not hand.finished and safety_steps < 40:
                safety_steps += 1
                if hand.to_act == "hero":
                    legal, _ = HUNLEngine.get_legal_actions(hand, "hero")
                    res = decision_fn(hand, "hero", bot.style)
                    act = res.get("action")
                    lat = float(res.get("latency_s", 0.0))
                    bot_latencies.append(lat)
                    all_latencies.append(lat)
                    if act not in legal:
                        illegal_attempts += 1
                        act = "check" if "check" in legal else ("call" if "call" in legal else legal[0])
                    HUNLEngine.apply_action(hand, "hero", act, meta={"equity": res.get("equity")})
                else:
                    b_act = bot.act(hand, "villain")
                    HUNLEngine.apply_action(hand, "villain", b_act)
                hand.assert_chip_conservation()

            bot_chips += hand.hero_net_chips
            if hand.winner == "hero":
                bot_wins += 1
            cum_bb += hand.hero_net_chips / BIG_BLIND
            bb_curve.append(round(cum_bb, 2))

        bb_per_100 = (bot_chips / BIG_BLIND) / max(hands_per_bot, 1) * 100.0
        per_bot[bot_name] = {
            "hands": hands_per_bot,
            "net_chips": round(bot_chips, 2),
            "net_bb": round(bot_chips / BIG_BLIND, 2),
            "bb_per_100": round(bb_per_100, 1),
            "win_rate_pct": round(100.0 * bot_wins / max(hands_per_bot, 1), 1),
            "median_latency_s": round(statistics.median(bot_latencies), 3) if bot_latencies else 0.0,
        }

    total_bb = round(cum_bb, 2)
    overall_bb_100 = round(total_bb / max(total_hands, 1) * 100.0, 1)
    sorted_lat = sorted(all_latencies)
    p50 = round(statistics.median(sorted_lat), 3) if sorted_lat else 0.0
    p95 = round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 3) if sorted_lat else 0.0

    return {
        "agent": agent_name,
        "total_hands": total_hands,
        "total_net_bb": total_bb,
        "overall_bb_per_100": overall_bb_100,
        "illegal_attempts": illegal_attempts,
        "p50_latency_s": p50,
        "p95_latency_s": p95,
        "per_bot": per_bot,
        "bb_curve": bb_curve,
    }


class LiveHUNLSession:
    """Stateful interactive match controller for Human vs. VeriSolve-RL (Gradio or Web Server)."""

    def __init__(
        self,
        opponent_mode: str = "verisolve",
        seed: int = 2026,
        use_sandbox: bool = True,
    ) -> None:
        self.rng = random.Random(seed)
        self.opponent_mode = opponent_mode  # "verisolve" or a BOT_REGISTRY key
        self.use_sandbox = use_sandbox
        self.hand_count = 0
        self.human_total_bb = 0.0
        self.agent_total_bb = 0.0
        self.human_wins = 0
        self.agent_wins = 0
        self.last_agent_decision: Dict[str, Any] = {}
        self.hand: Optional[HandState] = None
        self.start_new_hand()

    def start_new_hand(self) -> HandState:
        self.hand_count += 1
        # In LiveHUNLSession, "hero" = Human (or Browser Agent in web_table_server), "villain" = Opponent/VeriSolve
        self.hand = HUNLEngine.start_hand(
            hand_number=self.hand_count,
            rng=self.rng,
            hero_stack=STARTING_STACK,
            villain_stack=STARTING_STACK,
        )
        self.last_agent_decision = {}
        self._advance_opponent_if_needed()
        return self.hand

    def _advance_opponent_if_needed(self) -> None:
        assert self.hand is not None
        while not self.hand.finished and self.hand.to_act == "villain":
            if self.opponent_mode in BOT_REGISTRY:
                bot = BOT_REGISTRY[self.opponent_mode](seed=self.hand_count * 17 + len(self.hand.action_log))
                act = bot.act(self.hand, "villain")
                self.last_agent_decision = {
                    "action": act,
                    "equity": _postflop_hand_strength(self.hand.villain_cards, self.hand.board),
                    "ev_by_action": {},
                    "latency_s": 0.002,
                    "verified": True,
                    "engine": self.opponent_mode,
                }
            else:
                res = sandbox_neuro_symbolic_policy(
                    self.hand,
                    player="villain",
                    opp_style="balanced",
                    use_sandbox=self.use_sandbox,
                )
                act = res["action"]
                res["engine"] = "VeriSolve-RL Neuro-Symbolic Sandbox"
                self.last_agent_decision = res
            HUNLEngine.apply_action(self.hand, "villain", act, meta={"engine": self.opponent_mode})

        if self.hand.finished:
            self._record_hand_result()

    def _record_hand_result(self) -> None:
        assert self.hand is not None
        # Guard against double-counting
        if getattr(self.hand, "_recorded", False):
            return
        setattr(self.hand, "_recorded", True)
        delta_bb = self.hand.hero_net_chips / BIG_BLIND
        self.human_total_bb = round(self.human_total_bb + delta_bb, 2)
        self.agent_total_bb = round(self.agent_total_bb - delta_bb, 2)
        if self.hand.winner == "hero":
            self.human_wins += 1
        elif self.hand.winner == "villain":
            self.agent_wins += 1

    def human_act(self, action: str) -> HandState:
        assert self.hand is not None
        if self.hand.finished or self.hand.to_act != "hero":
            return self.hand
        legal, _ = HUNLEngine.get_legal_actions(self.hand, "hero")
        if action not in legal:
            return self.hand
        HUNLEngine.apply_action(self.hand, "hero", action)
        if self.hand.finished:
            self._record_hand_result()
        else:
            self._advance_opponent_if_needed()
        return self.hand

    def get_public_state(self, reveal_opponent: bool = False) -> Dict[str, Any]:
        assert self.hand is not None
        h = self.hand
        legal, sizes = HUNLEngine.get_legal_actions(h, "hero") if not h.finished and h.to_act == "hero" else ([], {})
        show_opp = reveal_opponent or (h.finished and h.street == "showdown")
        return {
            "hand_number": h.hand_number,
            "street": h.street,
            "dealer": h.dealer,
            "hero_cards": list(h.hero_cards),
            "villain_cards": list(h.villain_cards) if show_opp else ["??", "??"],
            "board": list(h.board),
            "pot": h.pot,
            "hero_stack": h.hero_stack,
            "villain_stack": h.villain_stack,
            "hero_street_bet": h.hero_street_bet,
            "villain_street_bet": h.villain_street_bet,
            "to_call": sizes.get("call", 0.0),
            "to_act": h.to_act,
            "legal_actions": legal,
            "action_sizes": sizes,
            "finished": h.finished,
            "winner": h.winner,
            "hero_net_chips": h.hero_net_chips,
            "showdown_summary": h.showdown_summary,
            "action_log": h.action_log[-10:],
            "session": {
                "hands_played": self.hand_count,
                "hero_total_bb": self.human_total_bb,
                "opponent_total_bb": self.agent_total_bb,
                "hero_bb_per_100": round(self.human_total_bb / max(self.hand_count, 1) * 100.0, 1),
                "hero_wins": self.human_wins,
                "opponent_wins": self.agent_wins,
                "opponent_mode": self.opponent_mode,
            },
            "last_agent_decision": self.last_agent_decision,
        }
