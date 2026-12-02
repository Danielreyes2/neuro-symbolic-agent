"""SQLite Persistent Hand & Decision Memory + Session EV-Regret Auditor."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "results" / "blackjack_memory.db"


class BlackjackMemory:
    """Persists sessions, hands, and per-decision EV regret to SQLite."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    player_cards TEXT NOT NULL,
                    dealer_upcard TEXT NOT NULL,
                    true_count REAL NOT NULL,
                    chosen_action TEXT NOT NULL,
                    optimal_action TEXT NOT NULL,
                    ev_regret REAL NOT NULL,
                    is_count_deviation INTEGER NOT NULL,
                    is_close_call INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    bet REAL NOT NULL,
                    true_count REAL NOT NULL,
                    outcome TEXT NOT NULL,
                    net_chips REAL NOT NULL,
                    bankroll_after REAL NOT NULL
                );
                """
            )

    def log_decision(
        self,
        session_id: str,
        actor: str,
        player_cards: List[str],
        dealer_upcard: str,
        true_count: float,
        chosen_action: str,
        optimal_action: str,
        ev_regret: float,
        is_count_deviation: bool,
        is_close_call: bool,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO decisions
                (session_id, ts, actor, player_cards, dealer_upcard, true_count,
                 chosen_action, optimal_action, ev_regret, is_count_deviation, is_close_call)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    time.time(),
                    actor,
                    json.dumps(player_cards),
                    dealer_upcard,
                    float(true_count),
                    chosen_action,
                    optimal_action,
                    round(max(0.0, float(ev_regret)), 5),
                    int(bool(is_count_deviation)),
                    int(bool(is_close_call)),
                ),
            )

    def log_hand(
        self,
        session_id: str,
        bet: float,
        true_count: float,
        outcome: str,
        net_chips: float,
        bankroll_after: float,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO hands
                (session_id, ts, bet, true_count, outcome, net_chips, bankroll_after)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    time.time(),
                    float(bet),
                    float(true_count),
                    outcome,
                    float(net_chips),
                    float(bankroll_after),
                ),
            )

    def get_session_audit(self, session_id: str) -> Dict[str, Any]:
        """Return end-of-session review: decision accuracy, total EV regret, worst leak, skill grade."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decisions WHERE session_id = ? ORDER BY id DESC",
                (session_id,),
            ).fetchall()

        if not rows:
            return {
                "decisions": 0,
                "optimal_pct": 100.0,
                "avg_ev_regret": 0.0,
                "total_ev_regret": 0.0,
                "close_calls": 0,
                "count_deviations": 0,
                "grade": "—",
                "worst_mistake": None,
            }

        n = len(rows)
        opt_cnt = sum(1 for r in rows if r["chosen_action"] == r["optimal_action"])
        tot_reg = sum(float(r["ev_regret"]) for r in rows)
        avg_reg = tot_reg / n
        close_cnt = sum(int(r["is_close_call"]) for r in rows)
        dev_cnt = sum(int(r["is_count_deviation"]) for r in rows)

        worst_row = max(rows, key=lambda r: float(r["ev_regret"]))
        worst_mistake: Optional[Dict[str, Any]] = None
        if float(worst_row["ev_regret"]) > 0.001:
            worst_mistake = {
                "cards": json.loads(worst_row["player_cards"]),
                "dealer": worst_row["dealer_upcard"],
                "chosen": worst_row["chosen_action"],
                "optimal": worst_row["optimal_action"],
                "ev_regret": round(float(worst_row["ev_regret"]), 4),
            }

        if avg_reg <= 0.002:
            grade = "A+"
        elif avg_reg <= 0.01:
            grade = "A"
        elif avg_reg <= 0.025:
            grade = "B"
        elif avg_reg <= 0.06:
            grade = "C"
        else:
            grade = "D"

        return {
            "decisions": n,
            "optimal_pct": round(100.0 * opt_cnt / n, 1),
            "avg_ev_regret": round(avg_reg, 4),
            "total_ev_regret": round(tot_reg, 4),
            "close_calls": close_cnt,
            "count_deviations": dev_cnt,
            "grade": grade,
            "worst_mistake": worst_mistake,
        }
