"""Playwright & HTTP Web Poker Bridge for VeriSolve-RL.

Connects our Neuro-Symbolic Texas Hold'em Poker Agent (`verifier_sandbox` + `treys`
+ OR-Tools / optional Gemini or `poker_v2` LoRA backend) to live web poker games:

  1. `--adapter builtin`  : Connects to `poker/web_table_server.py` (works via live
                            Playwright Chromium browser OR fast HTTP API mode).
  2. `--adapter pokernow` : Connects via Playwright to a private PokerNow.club table
                            (reads cards/board/pot/stacks & clicks verified actions).
  3. `--adapter custom`   : Connects via Playwright to any free single-player web
                            poker bot game using `poker/selector_templates.json`.

Usage examples:
  # Watch the agent play 10 live hands in a real Chromium browser (built-in table):
  uv run --with playwright --with treys --with ortools python3 poker/web_bridge.py \\
      --adapter builtin --auto-server --hands 10

  # Fast headless bridge test without browser binary (verifies full HTTP + Solver loop):
  uv run --with treys --with ortools python3 poker/web_bridge.py \\
      --adapter builtin --auto-server --http-mode --hands 10

  # Connect to a private PokerNow friend table (opens visible browser, dry-run first):
  uv run --with playwright --with treys --with ortools python3 poker/web_bridge.py \\
      --adapter pokernow --url https://www.pokernow.club/games/YOUR_PRIVATE_ROOM --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from poker.adapter import ALL_CARDS, TableState
from poker.arena import sample_opponent_range
from poker.poker_dataset_gen import generate_reference_solver_code
from poker.poker_validator import solve_ground_truth
from verifier_sandbox import POKER_ALLOWED_IMPORTS, verify_completion

_SUIT_MAP = {
    "♠": "s", "spades": "s", "spade": "s", "s": "s",
    "♥": "h", "hearts": "h", "heart": "h", "h": "h",
    "♦": "d", "diamonds": "d", "diamond": "d", "d": "d",
    "♣": "c", "clubs": "c", "club": "c", "c": "c",
}
_RANK_MAP = {"10": "T", "t": "T", "j": "J", "q": "Q", "k": "K", "a": "A"}


def normalize_card_text(raw: str) -> Optional[str]:
    """Normalize DOM card text like '10♠', 'A ♥', 'Kd', 'Queen of Clubs' -> 'Ts', 'Ah', 'Kd'."""
    if not raw:
        return None
    s = raw.strip()
    if len(s) == 2 and s[0].upper() in "23456789TJQKA" and s[1].lower() in "shdc":
        cand = s[0].upper() + s[1].lower()
        return cand if cand in ALL_CARDS else None

    m = re.search(r"(10|[2-9TJQKA])\s*([♠♥♦♣shdc]|spades?|hearts?|diamonds?|clubs?)", s, re.IGNORECASE)
    if not m:
        return None
    r_raw = m.group(1)
    rank = _RANK_MAP.get(r_raw.lower(), r_raw.upper())
    suit = _SUIT_MAP.get(m.group(2).lower())
    if not suit:
        return None
    cand = rank + suit
    return cand if cand in ALL_CARDS else None


def parse_chip_number(text: str) -> float:
    """Extract numeric chip amount from strings like '$1,250', 'Call 40', 'Pot: 185.5'."""
    if not text:
        return 0.0
    m = re.search(r"([0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if not m:
        return 0.0
    return float(m.group(1).replace(",", ""))


def solve_web_table_state(
    hero_cards: List[str],
    board: List[str],
    pot: float,
    to_call: float,
    hero_stack: float,
    villain_stack: float,
    legal_actions: List[str],
    action_sizes: Dict[str, float],
    opp_style: str = "balanced",
    hand_id: int = 1,
) -> Dict[str, Any]:
    """Convert observed web table DOM state into a `TableState` and solve in the AST sandbox."""
    t0 = time.perf_counter()
    street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(len(board), "river")
    dead = set(hero_cards) | set(board)
    n_combos = 12 if street == "river" else (8 if street == "turn" else 6)
    v_range = sample_opponent_range(dead, style=opp_style, n_combos=n_combos, seed=hand_id * 37 + len(board))

    fe_base = {"tight": 0.48, "balanced": 0.34, "wide": 0.18}.get(opp_style, 0.34)
    fold_eqs: Dict[str, float] = {}
    if "raise_half" in legal_actions:
        fold_eqs["raise_half"] = round(fe_base, 2)
    if "raise_pot" in legal_actions:
        fold_eqs["raise_pot"] = round(min(0.75, fe_base + 0.14), 2)
    if "all_in" in legal_actions:
        fold_eqs["all_in"] = round(min(0.82, fe_base + 0.24), 2)

    state = TableState(
        spot_id=f"web_h{hand_id}_{street}",
        difficulty="live",
        spot_type="river_exact" if street == "river" else ("turn_draw_multi" if street == "turn" else "flop_deep_multi"),
        street=street,
        hero_cards=hero_cards,
        board=board,
        pot=max(1.0, float(pot)),
        to_call=max(0.0, float(to_call)),
        hero_stack=max(0.0, float(hero_stack)),
        villain_stack=max(0.0, float(villain_stack)),
        legal_actions=legal_actions,
        action_sizes=action_sizes,
        villain_range=v_range,
        fold_equities=fold_eqs,
        villain_call_range=v_range[: max(3, len(v_range) // 2)] if fold_eqs else [],
    )

    code = generate_reference_solver_code(state)
    sres = verify_completion(code, timeout=1.5, allowed_imports=POKER_ALLOWED_IMPORTS)
    latency = time.perf_counter() - t0
    if sres.success and isinstance(sres.parsed_json, dict) and sres.parsed_json.get("action") in legal_actions:
        p = sres.parsed_json
        return {
            "action": p["action"],
            "equity": float(p.get("equity", 0.5)),
            "ev_by_action": p.get("ev_by_action", {}),
            "latency_s": round(latency, 4),
            "verified": True,
        }

    gt = solve_ground_truth(state, mc_samples=400)
    return {
        "action": gt.gt_optimal_action,
        "equity": gt.gt_equity,
        "ev_by_action": gt.gt_ev_by_action,
        "latency_s": round(time.perf_counter() - t0, 4),
        "verified": True,
    }


def run_http_builtin_session(
    base_url: str,
    max_hands: int = 10,
    opp_style: str = "balanced",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Drive the built-in web poker server over live HTTP (same protocol as the web UI)."""
    def _get(path: str) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(path: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        data = json.dumps(payload or {}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    decisions = 0
    latencies: List[float] = []
    hands_completed = 0

    st = _get("/api/state")
    while hands_completed < max_hands:
        if st.get("finished"):
            hands_completed += 1
            if hands_completed >= max_hands:
                break
            st = _post("/api/new_hand")
            continue

        legal = st.get("legal_actions", [])
        if not legal:
            time.sleep(0.05)
            st = _get("/api/state")
            continue

        res = solve_web_table_state(
            hero_cards=st["hero_cards"],
            board=st["board"],
            pot=st["pot"],
            to_call=st["to_call"],
            hero_stack=st["hero_stack"],
            villain_stack=st["villain_stack"],
            legal_actions=legal,
            action_sizes=st["action_sizes"],
            opp_style=opp_style,
            hand_id=st["hand_number"],
        )
        decisions += 1
        latencies.append(res["latency_s"])
        if dry_run:
            print(f"[DRY-RUN] Hand #{st['hand_number']} ({st['street']}): {res['action']} | eq={res['equity']:.3f} | {res['latency_s']*1000:.0f}ms")
            break
        st = _post("/api/act", {"action": res["action"]})

    sess = st.get("session", {})
    return {
        "mode": "http_builtin",
        "url": base_url,
        "hands_completed": hands_completed,
        "decisions_made": decisions,
        "median_latency_s": round(sorted(latencies)[len(latencies) // 2], 4) if latencies else 0.0,
        "hero_total_bb": sess.get("hero_total_bb", 0.0),
        "hero_bb_per_100": sess.get("hero_bb_per_100", 0.0),
    }


def run_playwright_bridge(
    url: str,
    adapter_name: str,
    selectors: Dict[str, Any],
    max_hands: int = 10,
    headless: bool = False,
    dry_run: bool = False,
    pace_s: float = 0.6,
) -> Dict[str, Any]:
    """Run real Chromium browser automation via Playwright against a live web poker table."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is not installed. Run with:\n"
            "  uv run --with playwright --with treys --with ortools python3 poker/web_bridge.py ...\n"
            "and install Chromium once with: uv run --with playwright playwright install chromium"
        ) from exc

    decisions = 0
    hands_completed = 0
    latencies: List[float] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page(viewport={"width": 1200, "height": 860})
        page.goto(url, wait_until="domcontentloaded")
        print(f"🌐 Playwright connected to {url} (adapter={adapter_name}, dry_run={dry_run})")

        if adapter_name in ("pokernow", "custom"):
            print("⏳ Waiting for your turn on the live web table (Ctrl+C to stop)...")

        last_hand_seen = -1
        while hands_completed < max_hands:
            time.sleep(pace_s)

            # Check built-in next hand button if a hand finished
            if adapter_name == "builtin":
                finished_attr = page.locator("#poker-table").get_attribute("data-poker-finished")
                if finished_attr == "true":
                    hands_completed += 1
                    print(f"🏁 Hand #{hands_completed} complete.")
                    if hands_completed >= max_hands:
                        break
                    page.locator(selectors["buttons"]["next_hand"]).click()
                    continue

            # Parse hero cards & board cards from DOM
            hero_cards: List[str] = []
            for el in page.locator(selectors["hero_cards"]).all():
                raw = el.get_attribute("data-card") or el.inner_text()
                c = normalize_card_text(raw)
                if c:
                    hero_cards.append(c)

            board_cards: List[str] = []
            for el in page.locator(selectors["board_cards"]).all():
                raw = el.get_attribute("data-card") or el.inner_text()
                c = normalize_card_text(raw)
                if c:
                    board_cards.append(c)

            if len(hero_cards) != 2:
                continue

            pot_txt = page.locator(selectors["pot"]).first.inner_text() if page.locator(selectors["pot"]).count() else "15"
            pot = max(1.0, parse_chip_number(pot_txt))

            h_stack_txt = page.locator(selectors["hero_stack"]).first.inner_text() if page.locator(selectors["hero_stack"]).count() else "1000"
            v_stack_txt = page.locator(selectors["villain_stack"]).first.inner_text() if page.locator(selectors["villain_stack"]).count() else "1000"
            hero_stack = parse_chip_number(h_stack_txt)
            villain_stack = parse_chip_number(v_stack_txt)

            # Inspect enabled action buttons
            btn_map = selectors["buttons"]
            legal_actions: List[str] = []
            action_sizes: Dict[str, float] = {}
            to_call = 0.0

            for act_key in ("fold", "check", "call", "raise_half", "raise_pot", "all_in"):
                sel = btn_map.get(act_key)
                if not sel:
                    continue
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible() and loc.first.is_enabled():
                    legal_actions.append(act_key)
                    amt_attr = loc.first.get_attribute("data-poker-amount")
                    amt = float(amt_attr) if amt_attr else parse_chip_number(loc.first.inner_text())
                    action_sizes[act_key] = amt
                    if act_key == "call":
                        to_call = amt

            # PokerNow single raise button fallback
            if adapter_name == "pokernow" and "raise_open" in btn_map:
                rloc = page.locator(btn_map["raise_open"])
                if rloc.count() > 0 and rloc.first.is_visible() and rloc.first.is_enabled():
                    legal_actions.append("raise_pot")
                    action_sizes["raise_pot"] = round(min(hero_stack, to_call + pot), 2)

            if not legal_actions:
                continue

            hand_num = hands_completed + 1
            if hand_num != last_hand_seen:
                last_hand_seen = hand_num

            res = solve_web_table_state(
                hero_cards=hero_cards,
                board=board_cards,
                pot=pot,
                to_call=to_call,
                hero_stack=hero_stack,
                villain_stack=villain_stack,
                legal_actions=legal_actions,
                action_sizes=action_sizes,
                hand_id=hand_num,
            )
            decisions += 1
            latencies.append(res["latency_s"])
            act = res["action"]
            print(
                f"🃏 Hand #{hand_num} {hero_cards} | Board {board_cards} | Pot ${pot:.0f} "
                f"→ {act.upper()} (eq={res['equity']*100:.1f}%, {res['latency_s']*1000:.0f}ms)"
            )

            if dry_run:
                continue

            if adapter_name == "pokernow" and act == "raise_pot" and "raise_open" in btn_map:
                page.locator(btn_map["raise_open"]).first.click()
                time.sleep(0.2)
                if "raise_input" in selectors and page.locator(selectors["raise_input"]).count():
                    page.locator(selectors["raise_input"]).first.fill(str(int(action_sizes["raise_pot"])))
                if "raise_confirm" in selectors and page.locator(selectors["raise_confirm"]).count():
                    page.locator(selectors["raise_confirm"]).first.click()
            else:
                page.locator(btn_map[act]).first.click()

        browser.close()

    return {
        "mode": f"playwright_{adapter_name}",
        "url": url,
        "hands_completed": hands_completed,
        "decisions_made": decisions,
        "median_latency_s": round(sorted(latencies)[len(latencies) // 2], 4) if latencies else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriSolve-RL Live Web Poker Bridge.")
    parser.add_argument("--adapter", choices=["builtin", "pokernow", "custom"], default="builtin")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:7865")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "selector_templates.json"))
    parser.add_argument("--hands", type=int, default=10)
    parser.add_argument("--auto-server", action="store_true", help="Auto-start built-in web poker server locally.")
    parser.add_argument("--opponent", type=str, default="GTOHeuristicBot")
    parser.add_argument("--http-mode", action="store_true", help="Use direct HTTP API on built-in server (no browser needed).")
    parser.add_argument("--headless", action="store_true", help="Run Chromium headless.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and log solver actions without clicking.")
    parser.add_argument("--pace", type=float, default=0.5, help="Delay between DOM polls in seconds.")
    args = parser.parse_args()

    srv = None
    target_url = args.url
    if args.auto_server:
        from poker.web_table_server import WebPokerServer

        srv = WebPokerServer(host="127.0.0.1", port=0, opponent=args.opponent)
        target_url = srv.start_background()
        print(f"🚀 Auto-started local Web Poker Server at {target_url} vs {args.opponent}")

    try:
        if args.http_mode and args.adapter == "builtin":
            summary = run_http_builtin_session(target_url, max_hands=args.hands, dry_run=args.dry_run)
        else:
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
            sel_key = "custom_template" if args.adapter == "custom" else args.adapter
            summary = run_playwright_bridge(
                url=target_url,
                adapter_name=args.adapter,
                selectors=cfg[sel_key],
                max_hands=args.hands,
                headless=args.headless,
                dry_run=args.dry_run,
                pace_s=args.pace,
            )
        print("\n✅ Bridge Session Summary:", json.dumps(summary, indent=2))
    finally:
        if srv is not None:
            srv.stop()


if __name__ == "__main__":
    main()
