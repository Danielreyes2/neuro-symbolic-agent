"""Fast Rules-Exact Multi-Policy Blackjack Statistical Simulator with 95% CIs.

Compares 6 policies across tens of thousands of 6-deck S17 casino rounds (same seed):
  1. random
  2. always_stand
  3. mimic_dealer
  4. basic_strategy (flat $10 bet)
  5. basic_plus_i18 (Basic Strategy + Illustrious-18 count deviations, flat $10 bet)
  6. verisolve_count_spread_dp (Illustrious-18 + Exact Shoe DP on close calls + 1-8 Hi-Lo bet spread)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blackjack.engine import RANKS, SUITS, card_value, hand_total, hi_lo_tag, is_blackjack, solve_exact_shoe_dp


def basic_strategy_move(
    cards: Sequence[str],
    up_v: int,
    can_double: bool,
    can_split: bool,
    can_surrender: bool,
    true_count: float = 0.0,
    use_i18: bool = False,
) -> str:
    """Fast 6-deck S17 DAS Basic Strategy (+ optional Illustrious-18 Hi-Lo deviations)."""
    tot, soft = hand_total(cards)
    if tot >= 21:
        return "stand"

    # Pairs
    if can_split and len(cards) == 2 and card_value(cards[0]) == card_value(cards[1]):
        pv = card_value(cards[0])
        if pv in (1, 8):
            return "split"
        if pv == 9 and up_v in (2, 3, 4, 5, 6, 8, 9):
            return "split"
        if pv == 7 and 2 <= up_v <= 7:
            return "split"
        if pv == 6 and 2 <= up_v <= 6:
            return "split"
        if pv == 4 and up_v in (5, 6):
            return "split"
        if pv in (2, 3) and 2 <= up_v <= 7:
            return "split"
        if use_i18 and pv == 10:
            if up_v == 5 and true_count >= 5.0:
                return "split"
            if up_v == 6 and true_count >= 4.0:
                return "split"

    # Late surrender
    if can_surrender and not soft:
        if tot == 16 and up_v in (9, 10, 1):
            return "surrender"
        if tot == 15 and up_v == 10:
            if not (use_i18 and true_count >= 4.0):
                return "surrender"

    # Soft totals
    if soft:
        if tot >= 19:
            return "stand"
        if tot == 18:
            if 3 <= up_v <= 6 and can_double:
                return "double"
            if up_v in (2, 7, 8):
                return "stand"
            return "hit"
        if tot == 17 and 3 <= up_v <= 6 and can_double:
            return "double"
        if tot in (15, 16) and 4 <= up_v <= 6 and can_double:
            return "double"
        if tot in (13, 14) and up_v in (5, 6) and can_double:
            return "double"
        return "hit"

    # Hard totals + Illustrious-18 deviations
    if use_i18:
        if tot == 16 and up_v == 10 and true_count >= 0.0:
            return "stand"
        if tot == 16 and up_v == 9 and true_count >= 5.0:
            return "stand"
        if tot == 15 and up_v == 10 and true_count >= 4.0:
            return "stand"
        if tot == 13 and up_v == 2 and true_count < -1.0:
            return "hit"
        if tot == 13 and up_v == 3 and true_count < -2.0:
            return "hit"
        if tot == 12 and up_v == 3 and true_count >= 2.0:
            return "stand"
        if tot == 12 and up_v == 2 and true_count >= 3.0:
            return "stand"
        if tot == 12 and up_v == 4 and true_count < 0.0:
            return "hit"
        if tot == 11 and up_v == 1 and can_double and true_count >= 1.0:
            return "double"
        if tot == 10 and up_v == 10 and can_double and true_count >= 4.0:
            return "double"
        if tot == 10 and up_v == 1 and can_double and true_count >= 4.0:
            return "double"
        if tot == 9 and up_v == 2 and can_double and true_count >= 1.0:
            return "double"
        if tot == 9 and up_v == 7 and can_double and true_count >= 3.0:
            return "double"

    if tot >= 17:
        return "stand"
    if 13 <= tot <= 16:
        return "stand" if 2 <= up_v <= 6 else "hit"
    if tot == 12:
        return "stand" if 4 <= up_v <= 6 else "hit"
    if tot == 11:
        return "double" if (can_double and up_v != 1) else "hit"
    if tot == 10:
        return "double" if (can_double and 2 <= up_v <= 9) else "hit"
    if tot == 9:
        return "double" if (can_double and 3 <= up_v <= 6) else "hit"
    return "hit"


def simulate_policy(
    policy: str,
    n_rounds: int = 25000,
    seed: int = 2026,
    base_unit: float = 10.0,
) -> Dict[str, Any]:
    """Run `n_rounds` of 6-deck S17 3:2 Blackjack for `policy` with exact ±95% CI."""
    rng = random.Random(seed)
    num_decks = 6
    cut_cards = int(num_decks * 52 * 0.25)  # 75% penetration

    shoe: List[str] = []
    counts = [0] * 11
    rc = 0

    def reshuffle() -> None:
        nonlocal shoe, counts, rc
        shoe = [r + s for _ in range(num_decks) for r in RANKS for s in SUITS]
        rng.shuffle(shoe)
        counts = [0] + [num_decks * 4] * 9 + [num_decks * 16]
        rc = 0

    def draw(visible: bool = True) -> str:
        nonlocal rc
        if len(shoe) < 12:
            reshuffle()
        c = shoe.pop()
        counts[card_value(c)] -= 1
        if visible:
            rc += hi_lo_tag(c)
        return c

    reshuffle()
    total_wagered = 0.0
    total_net = 0.0
    sum_net_sq = 0.0
    dp_calls = 0

    for _ in range(n_rounds):
        if len(shoe) <= cut_cards:
            reshuffle()

        decks_rem = max(0.5, len(shoe) / 52.0)
        tc = rc / decks_rem

        if policy == "verisolve_count_spread_dp":
            if tc >= 4.0:
                bet = base_unit * 8.0
            elif tc >= 3.0:
                bet = base_unit * 6.0
            elif tc >= 2.0:
                bet = base_unit * 4.0
            elif tc >= 1.0:
                bet = base_unit * 2.0
            else:
                bet = base_unit
        else:
            bet = base_unit

        p1 = draw(True)
        d1 = draw(True)
        p2 = draw(True)
        d2 = draw(False)
        up_v = card_value(d1)

        round_wager = bet
        round_net = 0.0

        # Insurance when Dealer shows Ace (2:1)
        ins_bet = 0.0
        if up_v == 1 and policy in ("basic_plus_i18", "verisolve_count_spread_dp") and tc >= 3.0:
            ins_bet = bet * 0.5
            round_wager += ins_bet
            if card_value(d2) == 10:
                round_net += ins_bet * 2.0
            else:
                round_net -= ins_bet

        p_bj = is_blackjack([p1, p2])
        d_bj = is_blackjack([d1, d2])
        if p_bj or d_bj:
            rc += hi_lo_tag(d2)
            if p_bj and not d_bj:
                round_net += bet * 1.5
            elif d_bj and not p_bj:
                round_net -= bet
            total_wagered += round_wager
            total_net += round_net
            sum_net_sq += round_net * round_net
            continue

        # Play player hand(s)
        hands: List[Tuple[List[str], float, bool, bool]] = [([p1, p2], bet, False, False)]  # cards, hbet, from_split, surrendered
        idx = 0
        while idx < len(hands):
            h_cards, h_bet, from_split, _ = hands[idx]
            while True:
                tot, _ = hand_total(h_cards)
                if tot >= 21:
                    break
                can_dbl = len(h_cards) == 2
                can_spl = len(hands) == 1 and len(h_cards) == 2 and card_value(h_cards[0]) == card_value(h_cards[1])
                can_sur = len(hands) == 1 and len(h_cards) == 2 and not from_split

                if policy == "random":
                    opts = ["hit", "stand"] + (["double"] if can_dbl else []) + (["split"] if can_spl else [])
                    act = rng.choice(opts)
                elif policy == "always_stand":
                    act = "stand"
                elif policy == "mimic_dealer":
                    act = "hit" if tot < 17 else "stand"
                elif policy == "basic_strategy":
                    act = basic_strategy_move(h_cards, up_v, can_dbl, can_spl, can_sur, tc, use_i18=False)
                elif policy == "basic_plus_i18":
                    act = basic_strategy_move(h_cards, up_v, can_dbl, can_spl, can_sur, tc, use_i18=True)
                else:
                    # VeriSolve-RL: fast I18 + Exact Finite-Shoe DP on close-call borderline indices!
                    is_borderline = (tot in (12, 15, 16) and up_v in (2, 3, 4, 9, 10) and abs(tc) >= 1.5)
                    if is_borderline and dp_calls < 2500:
                        dp_calls += 1
                        # Restore dealer hole card into unknown counts for honest DP (zero peeking!)
                        unk = list(counts)
                        unk[card_value(d2)] += 1
                        act = solve_exact_shoe_dp(h_cards, d1, unk, can_dbl, can_spl, can_sur)["action"]
                    else:
                        act = basic_strategy_move(h_cards, up_v, can_dbl, can_spl, can_sur, tc, use_i18=True)

                if act == "stand":
                    break
                elif act == "surrender" and can_sur:
                    hands[idx] = (h_cards, h_bet, from_split, True)
                    break
                elif act == "hit":
                    h_cards.append(draw(True))
                elif act == "double" and can_dbl:
                    round_wager += h_bet
                    h_bet *= 2.0
                    h_cards.append(draw(True))
                    hands[idx] = (h_cards, h_bet, from_split, False)
                    break
                elif act == "split" and can_spl:
                    round_wager += h_bet
                    c0, c1 = h_cards[0], h_cards[1]
                    nh1 = [c0, draw(True)]
                    nh2 = [c1, draw(True)]
                    hands = [(nh1, h_bet, True, False), (nh2, h_bet, True, False)]
                    h_cards = nh1
                    from_split = True
                    if card_value(c0) == 1:
                        idx = 2  # Both split Aces stand immediately
                        break
                else:
                    break
            idx += 1

        # Dealer turn (S17)
        rc += hi_lo_tag(d2)
        d_cards = [d1, d2]
        need_dealer = any((not sur) and hand_total(hc)[0] <= 21 for hc, _, _, sur in hands)
        if need_dealer:
            while hand_total(d_cards)[0] < 17:
                d_cards.append(draw(True))
        d_tot, _ = hand_total(d_cards)

        for hc, hb, _, sur in hands:
            pt, _ = hand_total(hc)
            if sur:
                round_net -= hb * 0.5
            elif pt > 21:
                round_net -= hb
            elif d_tot > 21 or pt > d_tot:
                round_net += hb
            elif pt < d_tot:
                round_net -= hb

        total_wagered += round_wager
        total_net += round_net
        sum_net_sq += round_net * round_net

    mean_net = total_net / max(n_rounds, 1)
    var_net = max(0.0, sum_net_sq / max(n_rounds, 1) - mean_net * mean_net)
    ci95 = 1.96 * math.sqrt(var_net / max(n_rounds, 1))
    edge_pct = 100.0 * total_net / max(total_wagered, 1.0)
    avg_bet = total_wagered / max(n_rounds, 1)

    return {
        "policy": policy,
        "rounds": n_rounds,
        "edge_pct": round(edge_pct, 3),
        "net_per_round": round(mean_net, 4),
        "ci95": round(ci95, 4),
        "avg_bet": round(avg_bet, 2),
        "total_net": round(total_net, 2),
        "total_wagered": round(total_wagered, 2),
    }


def run_full_blackjack_benchmark(n_rounds: int = 30000, seed: int = 2026) -> Dict[str, Any]:
    """Run all 6 policies with the same seed and save results/blackjack_sim_results.json."""
    t0 = time.perf_counter()
    policies = [
        "random",
        "always_stand",
        "mimic_dealer",
        "basic_strategy",
        "basic_plus_i18",
        "verisolve_count_spread_dp",
    ]
    rows = [simulate_policy(p, n_rounds=n_rounds, seed=seed) for p in policies]
    out = {
        "rules": "6-Deck · S17 · 3:2 BJ · DAS · Late Surrender · 75% Penetration",
        "rounds_per_policy": n_rounds,
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "policies": rows,
    }
    out_path = ROOT / "results" / "blackjack_sim_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-policy statistical Blackjack benchmark.")
    parser.add_argument("--rounds", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    res = run_full_blackjack_benchmark(n_rounds=args.rounds, seed=args.seed)
    print(f"\n6-Policy Blackjack Benchmark ({res['rounds_per_policy']:,} rounds each, {res['elapsed_s']}s):")
    print(f"{'Policy':28s} | {'Edge %':>8s} | {'Net/Rd ($10u)':>14s} | {'±95% CI':>8s} | {'Avg Bet':>8s}")
    print("-" * 78)
    for r in res["policies"]:
        print(
            f"{r['policy']:28s} | {r['edge_pct']:+7.3f}% | {r['net_per_round']:+14.4f} | "
            f"±{r['ci95']:7.4f} | ${r['avg_bet']:7.2f}"
        )


if __name__ == "__main__":
    main()
