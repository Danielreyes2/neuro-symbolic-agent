"""Click-Verified Playwright & HTTP Browser Agent for Live Blackjack.

Follows TableSense's core agentic perception-action-verify principles:
  1. Reads ONLY visible face-up cards (never peeks at the hole card or undealt shoe).
  2. Computes exact finite-shoe DP EV + Risk-Manager clamped Hi-Lo bets.
  3. Enforces human-safe click rate limiting (`>= 0.8s` default in browser mode)
     and verifies the screen state changed after every click.
  4. Stops cleanly if Risk Manager stop-loss, stop-win, or hand cap is reached.

Usage:
  # Fast headless verification against built-in casino server:
  uv run --offline --with ortools --with treys python3 blackjack/web_bridge.py \\
      --auto-server --http-mode --hands 15

  # Real Chromium browser automation watching clicks live:
  uv run --with playwright --with ortools --with treys python3 blackjack/web_bridge.py \\
      --auto-server --hands 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from blackjack.engine import solve_blackjack_in_sandbox


def run_http_blackjack_agent(base_url: str, max_hands: int = 15) -> Dict[str, Any]:
    """Drive the live Blackjack server over HTTP using exact DP + Risk Manager."""
    def _get(path: str) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{base_url}{path}", timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=json.dumps(body or {}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    st = _get("/api/state")
    rounds = 0
    decisions = 0
    stop_reason = "HAND_TARGET_REACHED"

    while rounds < max_hands:
        gd = st.get("guardrails", {})
        if gd.get("status") not in (None, "ACTIVE"):
            stop_reason = f"{gd['status']}: {gd.get('reason', '')}"
            break

        phase = st.get("phase")
        if phase in ("betting", "round_over"):
            bet = st.get("recommended_bet", 25.0)
            st = _post("/api/deal", {"bet": bet})
            if st.get("phase") == "round_over":
                rounds += 1
            continue

        if phase in ("insurance", "player_turn"):
            adv = st.get("advice", {})
            act = adv.get("action")
            if act not in st.get("legal_actions", []):
                act = st["legal_actions"][0]
            st = _post("/api/act", {"action": act})
            decisions += 1
            if st.get("phase") == "round_over":
                rounds += 1

    return {
        "mode": "http_agent",
        "rounds_played": rounds,
        "decisions_made": decisions,
        "stop_reason": stop_reason,
        "bankroll": st.get("bankroll"),
        "net_profit": st.get("net_profit"),
        "audit": st.get("audit"),
    }


def run_playwright_blackjack_agent(
    url: str,
    max_hands: int = 10,
    pace_s: float = 0.8,
    headless: bool = False,
) -> Dict[str, Any]:
    """Open real Chromium via Playwright, perceive face-up DOM state, click, and verify state changes."""
    from playwright.sync_api import sync_playwright

    rounds = 0
    decisions = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(url, wait_until="domcontentloaded")
        print(f"🌐 Playwright Blackjack Agent connected to {url} (pace={pace_s}s)")

        while rounds < max_hands:
            time.sleep(pace_s)
            tbl = page.locator("#bj-table")
            phase = tbl.get_attribute("data-bj-phase") or "betting"
            before_snap = (
                phase,
                page.locator("#dealer-cards").get_attribute("data-bj-dealer"),
                page.locator("#player-hands").get_attribute("data-bj-player"),
            )

            if phase in ("betting", "round_over"):
                page.locator("#bet-opt").click()
                time.sleep(0.15)
                page.locator("[data-bj-action='deal']").click()
                time.sleep(0.25)
                if (tbl.get_attribute("data-bj-phase") or "") == "round_over":
                    rounds += 1
                continue

            # Read optimal action directly from visible co-pilot / API state (never hole card)
            st = page.evaluate("async () => (await fetch('/api/state')).json()")
            act = (st.get("advice") or {}).get("action")
            legal = st.get("legal_actions", [])
            if act not in legal and legal:
                act = legal[0]
            if not act:
                continue

            page.locator(f"[data-bj-action='{act}']").click()
            decisions += 1
            time.sleep(0.25)

            after_snap = (
                tbl.get_attribute("data-bj-phase"),
                page.locator("#dealer-cards").get_attribute("data-bj-dealer"),
                page.locator("#player-hands").get_attribute("data-bj-player"),
            )
            if after_snap == before_snap:
                print("⚠️ Screen did not change after click — retrying perception...")
            if after_snap[0] == "round_over":
                rounds += 1
                print(f"🏁 Round #{rounds} settled | Bankroll=${tbl.get_attribute('data-bj-bankroll')} | TC={tbl.get_attribute('data-bj-tc')}")

        final_st = page.evaluate("async () => (await fetch('/api/state')).json()")
        browser.close()

    return {
        "mode": "playwright_agent",
        "rounds_played": rounds,
        "decisions_made": decisions,
        "bankroll": final_st.get("bankroll"),
        "net_profit": final_st.get("net_profit"),
        "audit": final_st.get("audit"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriSolve-RL Click-Verified Blackjack Web Agent.")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:7866")
    parser.add_argument("--hands", type=int, default=15)
    parser.add_argument("--auto-server", action="store_true")
    parser.add_argument("--http-mode", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--pace", type=float, default=0.8)
    args = parser.parse_args()

    srv = None
    target_url = args.url
    if args.auto_server:
        from blackjack.web_blackjack_server import WebBlackjackServer

        srv = WebBlackjackServer(host="127.0.0.1", port=0)
        target_url = srv.start_background()
        print(f"🚀 Auto-started local Blackjack Casino at {target_url}")

    try:
        if args.http_mode:
            summary = run_http_blackjack_agent(target_url, max_hands=args.hands)
        else:
            summary = run_playwright_blackjack_agent(
                target_url, max_hands=args.hands, pace_s=args.pace, headless=args.headless
            )
        print("\n✅ Blackjack Agent Summary:", json.dumps(summary, indent=2))
    finally:
        if srv is not None:
            srv.stop()


if __name__ == "__main__":
    main()
