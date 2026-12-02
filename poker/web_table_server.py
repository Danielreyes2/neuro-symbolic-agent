"""Standalone Live Browser Web Poker Table Server (`http://127.0.0.1:7865`).

Serves a sleek, real-time green-felt Heads-Up No-Limit Hold'em web game against
any of the 4 built-in bots (`CallingStationBot`, `LAGManiacBot`, `TAGBot`,
`GTOHeuristicBot`) or `VeriSolve-RL`.

Exposes both:
  1. Interactive HTML/JS UI with semantic `data-poker-*` DOM attributes so
     humans OR `poker/web_bridge.py` (Playwright) can read cards, pot, stacks,
     and click Fold / Check / Call / Raise / All-In directly in Chromium.
  2. Clean REST JSON endpoints (`/api/state`, `/api/act`, `/api/new_hand`,
     `/api/reset`) for fast headless verification and external integrations.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from poker.arena import BOT_REGISTRY, LiveHUNLSession

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>VeriSolve-RL Live Web Poker Table</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --felt1: #0f5132; --felt2: #0a3622;
    --gold: #f5c451; --text: #eef2ff; --muted: #94a3b8;
    --red: #e11d48; --green: #10b981; --blue: #3b82f6; --purple: #8b5cf6;
  }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); min-height: 100vh; padding: 20px; }
  .wrap { max-width: 980px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 12px; }
  h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }
  .badge { background: rgba(245,196,81,0.15); color: var(--gold); border: 1px solid rgba(245,196,81,0.4); padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  .controls-bar { display: flex; gap: 10px; align-items: center; }
  select, button { border-radius: 10px; border: 1px solid rgba(255,255,255,0.14); background: var(--panel); color: var(--text); padding: 8px 14px; font-size: 0.9rem; font-weight: 600; cursor: pointer; }
  button:hover:not(:disabled) { filter: brightness(1.15); }
  button:disabled { opacity: 0.35; cursor: not-allowed; }
  .table {
    background: radial-gradient(ellipse at center, var(--felt1) 0%, var(--felt2) 75%);
    border: 10px solid #3b2416; border-radius: 140px; padding: 28px 36px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.55), inset 0 0 40px rgba(0,0,0,0.45);
    display: flex; flex-direction: column; align-items: center; gap: 22px; position: relative;
  }
  .seat { display: flex; flex-direction: column; align-items: center; gap: 8px; }
  .seat-header { display: flex; align-items: center; gap: 10px; font-size: 0.95rem; font-weight: 700; }
  .stack-pill { background: rgba(0,0,0,0.45); padding: 3px 10px; border-radius: 999px; color: var(--gold); border: 1px solid rgba(245,196,81,0.35); }
  .dealer-btn { background: #fff; color: #111; border-radius: 50%; width: 22px; height: 22px; display: inline-flex; align-items: center; justify-content: center; font-size: 0.75rem; font-weight: 800; }
  .cards { display: flex; gap: 10px; min-height: 82px; align-items: center; }
  .card {
    width: 58px; height: 82px; border-radius: 9px; background: #fff; color: #111827;
    display: flex; flex-direction: column; justify-content: space-between; padding: 6px 7px;
    font-weight: 800; font-size: 1.05rem; box-shadow: 0 6px 16px rgba(0,0,0,0.4); border: 1px solid #cbd5e1;
  }
  .card.red { color: #dc2626; }
  .card.back {
    background: repeating-linear-gradient(45deg, #1e3a8a, #1e3a8a 6px, #1d4ed8 6px, #1d4ed8 12px);
    color: rgba(255,255,255,0.75); justify-content: center; align-items: center; font-size: 1.2rem;
  }
  .card .suit-big { text-align: center; font-size: 1.45rem; line-height: 1; }
  .center-pot { display: flex; flex-direction: column; align-items: center; gap: 10px; }
  .pot-pill { background: rgba(0,0,0,0.55); border: 2px solid var(--gold); color: var(--gold); padding: 6px 18px; border-radius: 999px; font-size: 1.05rem; font-weight: 800; }
  .street-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.14em; color: rgba(255,255,255,0.78); }
  .action-bar { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin-top: 18px; }
  .btn-fold { background: #7f1d1d; border-color: #ef4444; }
  .btn-call { background: #065f46; border-color: #10b981; }
  .btn-raise { background: #1e3a8a; border-color: #60a5fa; }
  .btn-allin { background: #581c87; border-color: #c084fc; }
  .btn-next { background: #b45309; border-color: #fbbf24; }
  .grid-bottom { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; }
  .panel { background: var(--panel); border: 1px solid rgba(255,255,255,0.1); border-radius: 14px; padding: 14px 16px; }
  .panel h3 { margin: 0 0 10px 0; font-size: 0.92rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .kpi { background: rgba(255,255,255,0.04); border-radius: 10px; padding: 10px; text-align: center; }
  .kpi .v { font-size: 1.2rem; font-weight: 800; color: var(--gold); }
  .kpi .l { font-size: 0.74rem; color: var(--muted); margin-top: 2px; }
  .log-list { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem; color: #cbd5e1; max-height: 150px; overflow-y: auto; line-height: 1.5; }
  .banner { margin-top: 12px; padding: 10px 14px; border-radius: 10px; background: rgba(16,185,129,0.15); border: 1px solid rgba(16,185,129,0.45); font-weight: 700; text-align: center; display: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>🃏 VeriSolve-RL Live Web Poker Table</h1>
      <span class="badge">Heads-Up No-Limit Hold'em · 5/10 Blinds · Playwright Bridge Ready</span>
    </div>
    <div class="controls-bar">
      <select id="opponent-select">
        <option value="GTOHeuristicBot">Opponent: GTOHeuristicBot</option>
        <option value="TAGBot">Opponent: TAGBot</option>
        <option value="LAGManiacBot">Opponent: LAGManiacBot</option>
        <option value="CallingStationBot">Opponent: CallingStationBot</option>
        <option value="verisolve">Opponent: VeriSolve-RL Agent</option>
      </select>
      <button onclick="resetMatch()">New Match</button>
    </div>
  </header>

  <div class="table" id="poker-table" data-poker-street="preflop" data-poker-hand="1" data-poker-finished="false" data-poker-to-act="hero">
    <div class="seat">
      <div class="seat-header">
        <span id="villain-name">Opponent</span>
        <span class="stack-pill" data-poker-villain-stack="1000">$1000</span>
        <span class="dealer-btn" id="villain-dealer" style="display:none">D</span>
      </div>
      <div class="cards" id="villain-cards" data-poker-villain-cards=""></div>
    </div>

    <div class="center-pot">
      <div class="street-label" id="street-label">PREFLOP · HAND #1</div>
      <div class="pot-pill">POT: $<span id="pot-amount" data-poker-pot="15">15</span></div>
      <div class="cards" id="board-cards" data-poker-board=""></div>
    </div>

    <div class="seat">
      <div class="cards" id="hero-cards" data-poker-hero-cards=""></div>
      <div class="seat-header">
        <span>Hero (Player / Web Agent)</span>
        <span class="stack-pill" data-poker-hero-stack="1000">$1000</span>
        <span class="dealer-btn" id="hero-dealer" style="display:none">D</span>
      </div>
    </div>
  </div>

  <div class="banner" id="result-banner" data-poker-result=""></div>

  <div class="action-bar" id="action-bar">
    <button class="btn-fold" data-poker-action="fold" onclick="sendAction('fold')" disabled>Fold</button>
    <button class="btn-call" data-poker-action="check" onclick="sendAction('check')" disabled>Check</button>
    <button class="btn-call" data-poker-action="call" onclick="sendAction('call')" disabled>Call</button>
    <button class="btn-raise" data-poker-action="raise_half" onclick="sendAction('raise_half')" disabled>Raise 1/2 Pot</button>
    <button class="btn-raise" data-poker-action="raise_pot" onclick="sendAction('raise_pot')" disabled>Raise Pot</button>
    <button class="btn-allin" data-poker-action="all_in" onclick="sendAction('all_in')" disabled>All-In</button>
    <button class="btn-next" data-poker-action="next_hand" onclick="nextHand()" style="display:none">Deal Next Hand →</button>
  </div>

  <div class="grid-bottom">
    <div class="panel">
      <h3>Live Session Bankroll</h3>
      <div class="kpi-row">
        <div class="kpi"><div class="v" id="kpi-hands">0</div><div class="l">Hands</div></div>
        <div class="kpi"><div class="v" id="kpi-bb">0.0 BB</div><div class="l">Hero Net</div></div>
        <div class="kpi"><div class="v" id="kpi-bb100">0.0</div><div class="l">BB / 100</div></div>
      </div>
    </div>
    <div class="panel">
      <h3>Action Feed</h3>
      <div class="log-list" id="action-log"></div>
    </div>
  </div>
</div>

<script>
const SUITS = {s: '♠', h: '♥', d: '♦', c: '♣'};
function renderCard(code) {
  if (!code || code === '??') return '<div class="card back">★</div>';
  const r = code[0] === 'T' ? '10' : code[0];
  const s = code[1];
  const isRed = (s === 'h' || s === 'd');
  return `<div class="card ${isRed ? 'red' : ''}" data-card="${code}"><div>${r}</div><div class="suit-big">${SUITS[s] || s}</div></div>`;
}
function renderState(st) {
  const tbl = document.getElementById('poker-table');
  tbl.dataset.pokerStreet = st.street;
  tbl.dataset.pokerHand = st.hand_number;
  tbl.dataset.pokerFinished = String(st.finished);
  tbl.dataset.pokerToAct = st.to_act;
  tbl.dataset.pokerToCall = String(st.to_call);

  document.getElementById('villain-name').textContent = st.session.opponent_mode;
  const vStack = document.querySelector('[data-poker-villain-stack]');
  vStack.textContent = '$' + st.villain_stack.toFixed(0);
  vStack.dataset.pokerVillainStack = st.villain_stack;

  const hStack = document.querySelector('[data-poker-hero-stack]');
  hStack.textContent = '$' + st.hero_stack.toFixed(0);
  hStack.dataset.pokerHeroStack = st.hero_stack;

  document.getElementById('hero-dealer').style.display = st.dealer === 'hero' ? 'inline-flex' : 'none';
  document.getElementById('villain-dealer').style.display = st.dealer === 'villain' ? 'inline-flex' : 'none';

  document.getElementById('street-label').textContent = `${st.street.toUpperCase()} · HAND #${st.hand_number}`;
  const potEl = document.getElementById('pot-amount');
  potEl.textContent = st.pot.toFixed(0);
  potEl.dataset.pokerPot = st.pot;

  const hc = document.getElementById('hero-cards');
  hc.dataset.pokerHeroCards = st.hero_cards.join(',');
  hc.innerHTML = st.hero_cards.map(renderCard).join('');

  const vc = document.getElementById('villain-cards');
  vc.dataset.pokerVillainCards = st.villain_cards.join(',');
  vc.innerHTML = st.villain_cards.map(renderCard).join('');

  const bc = document.getElementById('board-cards');
  bc.dataset.pokerBoard = st.board.join(',');
  bc.innerHTML = st.board.length ? st.board.map(renderCard).join('') : '<span style="color:rgba(255,255,255,0.45);font-size:0.85rem;">Pre-Flop (No Board Cards Yet)</span>';

  const legal = new Set(st.legal_actions || []);
  const sizes = st.action_sizes || {};
  const labels = {
    fold: 'Fold',
    check: 'Check',
    call: `Call $${(sizes.call || 0).toFixed(0)}`,
    raise_half: `Raise 1/2 ($${(sizes.raise_half || 0).toFixed(0)})`,
    raise_pot: `Raise Pot ($${(sizes.raise_pot || 0).toFixed(0)})`,
    all_in: `All-In ($${(sizes.all_in || 0).toFixed(0)})`
  };
  for (const act of Object.keys(labels)) {
    const btn = document.querySelector(`[data-poker-action="${act}"]`);
    btn.textContent = labels[act];
    btn.disabled = st.finished || !legal.has(act);
    btn.dataset.pokerAmount = sizes[act] || 0;
  }

  const nextBtn = document.querySelector('[data-poker-action="next_hand"]');
  nextBtn.style.display = st.finished ? 'inline-block' : 'none';

  const banner = document.getElementById('result-banner');
  if (st.finished) {
    const sign = st.hero_net_chips >= 0 ? '+' : '';
    banner.textContent = `${st.showdown_summary} (${sign}${st.hero_net_chips.toFixed(0)} chips)`;
    banner.dataset.pokerResult = st.showdown_summary;
    banner.style.display = 'block';
  } else {
    banner.style.display = 'none';
  }

  document.getElementById('kpi-hands').textContent = st.session.hands_played;
  document.getElementById('kpi-bb').textContent = `${st.session.hero_total_bb >= 0 ? '+' : ''}${st.session.hero_total_bb.toFixed(1)} BB`;
  document.getElementById('kpi-bb100').textContent = `${st.session.hero_bb_per_100 >= 0 ? '+' : ''}${st.session.hero_bb_per_100.toFixed(1)}`;

  const logEl = document.getElementById('action-log');
  logEl.innerHTML = (st.action_log || []).map(x => {
    const amt = x.amount ? ` ($${Number(x.amount).toFixed(0)})` : '';
    const det = x.detail ? ` — ${x.detail}` : '';
    return `<div>[${x.street.toUpperCase()}] <b>${x.actor}</b>: ${x.action}${amt}${det}</div>`;
  }).join('');
}

async function fetchState() {
  const r = await fetch('/api/state');
  renderState(await r.json());
}
async function sendAction(act) {
  const r = await fetch('/api/act', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action: act})
  });
  renderState(await r.json());
}
async function nextHand() {
  const r = await fetch('/api/new_hand', {method: 'POST'});
  renderState(await r.json());
}
async function resetMatch() {
  const opp = document.getElementById('opponent-select').value;
  const r = await fetch('/api/reset', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({opponent: opp})
  });
  renderState(await r.json());
}
fetchState();
</script>
</body>
</html>
"""


class WebPokerServer:
    """Thread-safe HTTP server hosting the live browser web poker table."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7865,
        opponent: str = "GTOHeuristicBot",
        seed: int = 2026,
    ) -> None:
        self.host = host
        self.port = port
        self.lock = threading.Lock()
        self.session = LiveHUNLSession(opponent_mode=opponent, seed=seed, use_sandbox=True)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass  # Keep stdout clean

            def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_html(self, html: str) -> None:
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> Dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length).decode("utf-8")
                return json.loads(raw) if raw.strip() else {}

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    self._send_html(_HTML_PAGE)
                elif self.path == "/api/state":
                    with parent.lock:
                        self._send_json(parent.session.get_public_state())
                else:
                    self._send_json({"error": "not found"}, code=404)

            def do_POST(self) -> None:
                body = self._read_json_body()
                with parent.lock:
                    if self.path == "/api/act":
                        act = str(body.get("action", ""))
                        parent.session.human_act(act)
                        self._send_json(parent.session.get_public_state())
                    elif self.path == "/api/new_hand":
                        parent.session.start_new_hand()
                        self._send_json(parent.session.get_public_state())
                    elif self.path == "/api/reset":
                        opp = str(body.get("opponent", "GTOHeuristicBot"))
                        if opp not in BOT_REGISTRY and opp != "verisolve":
                            opp = "GTOHeuristicBot"
                        seed = int(body.get("seed", 2026))
                        parent.session = LiveHUNLSession(opponent_mode=opp, seed=seed, use_sandbox=True)
                        self._send_json(parent.session.get_public_state())
                    else:
                        self._send_json({"error": "not found"}, code=404)

        return Handler

    def start_background(self) -> str:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        print(f"🃏 VeriSolve-RL Live Web Poker Table running at http://{self.host}:{self.port}")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriSolve-RL Live Web Poker Table Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument(
        "--opponent",
        type=str,
        default="GTOHeuristicBot",
        choices=["GTOHeuristicBot", "TAGBot", "LAGManiacBot", "CallingStationBot", "verisolve"],
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    srv = WebPokerServer(host=args.host, port=args.port, opponent=args.opponent, seed=args.seed)
    srv.serve_forever()


if __name__ == "__main__":
    main()
