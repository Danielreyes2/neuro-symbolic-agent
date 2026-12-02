"""VeriSolve-RL Poker Domain Package.

Self-contained Neuro-Symbolic Texas Hold'em Poker engine:
- `adapter.py`: Standardized `TableState` dataclass, exact EV math, prompt builders,
  and card formatting utilities.
- `poker_validator.py`: Independent anti-reward-hacking `treys` + OR-Tools Nash LP
  verifier and composite GRPO reward function.
- `poker_dataset_gen.py`: Procedural 3-stage curriculum + OOD dataset generator
  (600 train / 150 eval / 30 OOD).
- `arena.py`: Rules-exact Heads-Up No-Limit Hold'em (HUNL) engine + 4 bot
  archetypes for live match `BB/100` & latency benchmarking.
- `web_table_server.py` & `web_bridge.py`: Live browser-playable web poker table
  and Playwright bridge for online/private web poker games.
"""

from poker.adapter import (
    POKER_SYSTEM_PROMPT,
    TableState,
    build_poker_prompt,
    compute_exact_equity_treys,
    format_cards_pretty,
)

__all__ = [
    "POKER_SYSTEM_PROMPT",
    "TableState",
    "build_poker_prompt",
    "compute_exact_equity_treys",
    "format_cards_pretty",
]
