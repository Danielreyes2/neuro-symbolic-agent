"""VeriSolve-RL Domain 3: Exact Finite-Shoe Dynamic Programming Blackjack Engine.

Includes:
- `engine.py`: 6-deck casino shoe (S17, 3:2 BJ, Double, Split, Late Surrender),
  Hi-Lo Running/True Count tracking, exact memoized DP EV solver (verified inside
  `verifier_sandbox.py`), and fast multi-hand benchmark simulator.
- `web_blackjack_server.py`: Standalone full-screen Casino Blackjack Web Table
  at `http://127.0.0.1:7866` with Live AI Co-Pilot & Auto-Play.
- `gradio_tab.py`: Tab 5 mount for the unified `app.py` Gradio showcase.
"""

from blackjack.engine import (
    BlackjackSession,
    solve_exact_shoe_dp,
    solve_blackjack_in_sandbox,
)

__all__ = [
    "BlackjackSession",
    "solve_exact_shoe_dp",
    "solve_blackjack_in_sandbox",
]
