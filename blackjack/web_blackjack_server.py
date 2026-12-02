"""Standalone Full-Screen Live Casino Blackjack Web Table (`http://127.0.0.1:7866`).

Upgraded with TableSense-inspired Agentic Architecture:
- Full 6-Deck S17 3:2 Casino Blackjack (Hit, Stand, Double, Split, Late Surrender, Insurance)
- Risk Manager HUD: Half-Kelly sizing, Clamped Hi-Lo Ramp, Risk-of-Ruin %, Stop-Loss / Stop-Win Guardrails
- Close-Call Escalation Detector: Fast Exact DP on clear moves vs Borderline Judge flagging
- Dealer Terminal Distribution (17/18/19/20/21/Bust) + Player Next-Card Bust Probability
- SQLite Persistent Memory (`results/blackjack_memory.db`) & Live EV-Regret Skill Grade (A+..D)
- Embedded 1.5M-Round (250k × 6 Policies) Statistical Edge Benchmark Table with ±95% CIs
- Semantic `data-bj-*` DOM hooks for `blackjack/web_bridge.py` (click-verified Playwright agent)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from blackjack.engine import BlackjackSession

_SIM_JSON = _ROOT / "results" / "blackjack_sim_results.json"

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>VeriSolve-RL · Live Exact-DP Blackjack Casino</title>
<style>
  :root {
    --bg: #070c17; --panel: #11192d; --felt1: #0c5938; --felt2: #062e1d;
    --gold: #f5c451; --text: #f1f5f9; --muted: #94a3b8;
    --green: #10b981; --red: #ef4444; --blue: #3b82f6; --purple: #a855f7;
  }
  * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); min-height: 100vh; padding: 18px; }
  .wrap { max-width: 1180px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 1.4rem; letter-spacing: -0.02em; }
  .badge { background: rgba(245,196,81,0.14); color: var(--gold); border: 1px solid rgba(245,196,81,0.4); padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }
  .layout { display: grid; grid-template-columns: 1.5fr 1fr; gap: 18px; align-items: start; }
  @media (max-width: 920px) { .layout { grid-template-columns: 1fr; } }

  .table {
    background: radial-gradient(ellipse at center, var(--felt1) 0%, var(--felt2) 82%);
    border: 10px solid #3f2616; border-radius: 44px; padding: 22px 24px;
    box-shadow: 0 22px 55px rgba(0,0,0,0.55), inset 0 0 42px rgba(0,0,0,0.45);
    display: flex; flex-direction: column; align-items: center; gap: 16px;
  }
  .hud-bar {
    width: 100%; display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    background: rgba(0,0,0,0.42); padding: 8px 14px; border-radius: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem;
  }
  .zone { display: flex; flex-direction: column; align-items: center; gap: 8px; width: 100%; }
  .zone-title { font-size: 0.88rem; font-weight: 700; color: #dcfce7; display: flex; align-items: center; gap: 8px; }
  .tot-pill { background: rgba(0,0,0,0.55); border: 1px solid rgba(245,196,81,0.45); color: var(--gold); padding: 2px 10px; border-radius: 999px; font-weight: 800; font-size: 0.85rem; }
  .cards { display: flex; gap: 10px; min-height: 92px; align-items: center; justify-content: center; flex-wrap: wrap; }
  .card {
    width: 62px; height: 90px; border-radius: 9px; background: #fff; color: #0f172a;
    display: flex; flex-direction: column; justify-content: space-between; padding: 6px 8px;
    font-weight: 800; font-size: 1.08rem; box-shadow: 0 6px 16px rgba(0,0,0,0.42); border: 1px solid #cbd5e1;
  }
  .card.red { color: #dc2626; }
  .card.back {
    background: repeating-linear-gradient(45deg, #1e3a8a, #1e3a8a 6px, #2563eb 6px, #2563eb 12px);
    color: rgba(255,255,255,0.85); justify-content: center; align-items: center; font-size: 1.35rem;
  }
  .card .suit { text-align: center; font-size: 1.55rem; line-height: 1; }
  .split-hands { display: flex; gap: 16px; justify-content: center; flex-wrap: wrap; width: 100%; }
  .hand-box {
    padding: 10px 14px; border-radius: 16px; background: rgba(0,0,0,0.22);
    border: 2px solid transparent; display: flex; flex-direction: column; align-items: center; gap: 8px;
  }
  .hand-box.active { border-color: var(--gold); background: rgba(245,196,81,0.08); }
  .banner {
    width: 100%; padding: 10px 14px; border-radius: 12px; text-align: center;
    background: rgba(0,0,0,0.52); border: 1px solid rgba(255,255,255,0.18); font-weight: 700; font-size: 0.94rem;
  }
  .ins-bar {
    display: none; gap: 10px; justify-content: center; width: 100%; padding: 10px;
    border-radius: 12px; background: rgba(245,196,81,0.16); border: 1px solid rgba(245,196,81,0.6);
  }

  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 12px; }
  button {
    border-radius: 10px; border: 1px solid rgba(255,255,255,0.16); background: var(--panel); color: var(--text);
    padding: 9px 14px; font-size: 0.86rem; font-weight: 700; cursor: pointer; transition: all 0.12s;
  }
  button:hover:not(:disabled) { filter: brightness(1.18); transform: translateY(-1px); }
  button:disabled { opacity: 0.32; cursor: not-allowed; }
  .btn-hit { background: #065f46; border-color: #10b981; }
  .btn-stand { background: #7f1d1d; border-color: #ef4444; }
  .btn-double { background: #1e3a8a; border-color: #60a5fa; }
  .btn-split { background: #581c87; border-color: #c084fc; }
  .btn-surr { background: #334155; border-color: #94a3b8; }
  .btn-deal { background: linear-gradient(135deg, #d97706, #eab308); color: #0f172a; border: none; }
  .btn-ai { background: linear-gradient(135deg, #0284c7, #6366f1); border: none; }
  .chip-btn.selected { border: 2px solid var(--gold); background: rgba(245,196,81,0.18); color: var(--gold); }

  .panel { background: var(--panel); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 15px 16px; margin-bottom: 14px; }
  .panel h3 { margin: 0 0 10px 0; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .kpi-grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .kpi { background: rgba(255,255,255,0.04); border-radius: 10px; padding: 8px; text-align: center; }
  .kpi .v { font-size: 1.05rem; font-weight: 800; color: var(--gold); }
  .kpi .l { font-size: 0.7rem; color: var(--muted); margin-top: 2px; }
  .ev-row { margin-bottom: 7px; padding: 6px 10px; border-radius: 8px; background: #091020; border: 1px solid #1e293b; }
  .ev-row.best { border-color: var(--gold); }
  .ev-head { display: flex; justify-content: space-between; font-family: monospace; font-size: 0.78rem; margin-bottom: 4px; }
  .ev-track { height: 6px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .ev-fill { height: 100%; border-radius: 999px; }
  .dev-alert { padding: 7px 10px; border-radius: 8px; background: rgba(168,85,247,0.16); border: 1px solid rgba(168,85,247,0.5); color: #e9d5ff; font-size: 0.78rem; font-weight: 700; margin-bottom: 8px; }
  .judge-pill { font-size: 0.72rem; padding: 2px 8px; border-radius: 999px; font-weight: 700; }
  .judge-fast { background: rgba(16,185,129,0.16); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
  .judge-close { background: rgba(245,196,81,0.18); color: #f5c451; border: 1px solid rgba(245,196,81,0.5); }
  .dist-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-top: 8px; }
  .dist-cell { background: #091020; border: 1px solid #1e293b; border-radius: 8px; padding: 5px; text-align: center; font-family: monospace; }
  .dist-cell .p { font-size: 0.8rem; font-weight: 800; color: #38bdf8; }
  .dist-cell .k { font-size: 0.68rem; color: var(--muted); }
  table.sim-tbl { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-family: monospace; }
  table.sim-tbl th, table.sim-tbl td { padding: 7px 10px; border-bottom: 1px solid rgba(255,255,255,0.08); text-align: right; }
  table.sim-tbl th:first-child, table.sim-tbl td:first-child { text-align: left; }
  table.sim-tbl tr.highlight { background: rgba(16,185,129,0.14); font-weight: 800; color: #34d399; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>🂡 VeriSolve-RL · Exact-DP Blackjack Casino &amp; Risk Manager</h1>
      <span class="badge">6-Deck S17 · 3:2 BJ · Insurance · Kelly / Risk-of-Ruin · SQLite EV-Regret Audit · Playwright Ready</span>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="btn-ai" onclick="aiPlayHand()">🤖 Let AI Play Hand</button>
      <button class="btn-ai" onclick="aiAutoPlay(25)">⚡ AI Auto-Play 25 Hands</button>
      <button onclick="resetShoe()">🔄 Reset Shoe</button>
    </div>
  </header>

  <div class="layout">
    <div>
      <div class="table" id="bj-table" data-bj-phase="betting" data-bj-bankroll="1000" data-bj-tc="0">
        <div class="hud-bar">
          <span>💰 Bankroll: <b id="hud-bankroll" style="color:#34d399">$1,000</b></span>
          <span>📊 Hi-Lo RC: <b id="hud-rc">0</b> · TC: <b id="hud-tc" style="color:#f5c451">+0.0</b></span>
          <span>🃏 Shoe: <b id="hud-decks">6.0</b> decks (<span id="hud-pen">0%</span>)</span>
        </div>

        <div class="zone">
          <div class="zone-title">🎩 Dealer <span class="tot-pill" id="dealer-total">0</span></div>
          <div class="cards" id="dealer-cards" data-bj-dealer=""></div>
        </div>

        <div class="banner" id="round-banner">Choose your bet below and click Deal Hand!</div>

        <div class="ins-bar" id="ins-bar">
          <button class="btn-deal" data-bj-action="take_insurance" onclick="sendAct('take_insurance')">🛡️ Take Insurance (2:1)</button>
          <button class="btn-stand" data-bj-action="decline_insurance" onclick="sendAct('decline_insurance')">✖ Decline Insurance</button>
        </div>

        <div class="zone">
          <div class="split-hands" id="player-hands" data-bj-player=""></div>
        </div>
      </div>

      <!-- Betting & Action Controls -->
      <div class="btn-row" id="bet-bar">
        <button class="chip-btn" onclick="selectBet(10)" id="bet-10">$10</button>
        <button class="chip-btn selected" onclick="selectBet(25)" id="bet-25">$25</button>
        <button class="chip-btn" onclick="selectBet(50)" id="bet-50">$50</button>
        <button class="chip-btn" onclick="selectBet(100)" id="bet-100">$100</button>
        <button class="chip-btn" onclick="useOptimalBet()" id="bet-opt">🎯 Risk-Clamped Bet ($25)</button>
        <button class="btn-deal" id="btn-deal" data-bj-action="deal" onclick="dealHand()">🃏 Deal Hand</button>
      </div>

      <div class="btn-row" id="action-bar">
        <button class="btn-hit" id="act-hit" data-bj-action="hit" onclick="sendAct('hit')" disabled>Hit</button>
        <button class="btn-stand" id="act-stand" data-bj-action="stand" onclick="sendAct('stand')" disabled>Stand</button>
        <button class="btn-double" id="act-double" data-bj-action="double" onclick="sendAct('double')" disabled>Double Down</button>
        <button class="btn-split" id="act-split" data-bj-action="split" onclick="sendAct('split')" disabled>Split Pair</button>
        <button class="btn-surr" id="act-surrender" data-bj-action="surrender" onclick="sendAct('surrender')" disabled>Surrender</button>
      </div>

      <details class="panel" style="margin-top:16px;" id="sim-panel">
        <summary style="cursor:pointer;font-weight:700;font-size:0.86rem;color:#cbd5e1;">📊 Show 1.5M-Round Statistical Benchmark (250k × 6 Policies)</summary>
        <div id="sim-table-wrap" style="margin-top:12px;color:var(--muted);font-size:0.82rem;">Loading simulation benchmark…</div>
      </details>
    </div>

    <div>
      <div class="panel">
        <h3>
          <span>🧠 AI Co-Pilot</span>
          <span id="judge-pill" class="judge-pill judge-fast">FAST DP</span>
        </h3>
        <div id="copilot-meta" style="font-size:0.84rem;color:#cbd5e1;margin-bottom:8px;">
          Deal a hand to see exact shoe-aware EVs!
        </div>
        <div id="close-call-note" style="font-size:0.75rem;color:#94a3b8;margin-bottom:8px;"></div>
        <div id="deviation-box" style="display:none" class="dev-alert"></div>
        <div id="ev-bars"></div>
        <div style="margin-top:10px;display:flex;justify-content:space-between;font-size:0.76rem;color:var(--muted);">
          <span id="audit-grade" style="color:#f5c451;font-weight:700;">Skill Grade: —</span>
          <span id="player-bust-lbl" style="color:#fb7185;font-weight:700;"></span>
        </div>
      </div>

      <details class="panel">
        <summary style="cursor:pointer;font-weight:700;font-size:0.82rem;color:#cbd5e1;">🛡️ Risk Manager, Dealer Odds &amp; Session Audit</summary>
        <div style="margin-top:12px;">
          <div style="font-size:0.72rem;color:var(--muted);margin-bottom:4px;">DEALER OUTCOME DISTRIBUTION</div>
          <div class="dist-grid" id="dealer-dist"></div>
          <div style="font-size:0.72rem;color:var(--muted);margin:12px 0 6px;display:flex;justify-content:space-between;">
            <span>KELLY &amp; RISK GUARDRAILS</span>
            <span id="guardrail-pill" class="judge-pill judge-fast">ACTIVE</span>
          </div>
          <div class="kpi-grid-4">
            <div class="kpi"><div class="v" id="rk-edge">-0.4%</div><div class="l">Edge</div></div>
            <div class="kpi"><div class="v" id="rk-kelly">$25</div><div class="l">½-Kelly</div></div>
            <div class="kpi"><div class="v" id="rk-ror">100%</div><div class="l">RoR</div></div>
            <div class="kpi"><div class="v" id="rk-cap">$120</div><div class="l">Cap</div></div>
          </div>
          <div id="guardrail-note" style="margin-top:6px;font-size:0.74rem;color:var(--muted);text-align:center;"></div>
          <div class="kpi-grid" style="margin-top:10px;">
            <div class="kpi"><div class="v" id="st-hands">0</div><div class="l">Hands</div></div>
            <div class="kpi"><div class="v" id="st-net">$0</div><div class="l">Net</div></div>
            <div class="kpi"><div class="v" id="st-opt">100%</div><div class="l">Optimal</div></div>
          </div>
          <div style="margin-top:6px;font-size:0.74rem;color:var(--muted);text-align:center;" id="st-wlp"></div>
          <div id="worst-leak" style="margin-top:5px;font-size:0.74rem;color:#fca5a5;text-align:center;"></div>
          <div id="bankroll-svg" style="margin-top:8px;"></div>
        </div>
      </details>
    </div>
  </div>
</div>

<script>
const SUITS = {s:'♠', h:'♥', d:'♦', c:'♣'};
let chosenBet = 25;

function cardHtml(code) {
  if (!code || code === '??') return '<div class="card back" data-card="??">★</div>';
  const r = code[0] === 'T' ? '10' : code[0];
  const s = code[1];
  const red = (s === 'h' || s === 'd') ? 'red' : '';
  return `<div class="card ${red}" data-card="${code}"><div>${r}</div><div class="suit">${SUITS[s] || s}</div></div>`;
}

function selectBet(amt) {
  chosenBet = amt;
  [10,25,50,100].forEach(v => document.getElementById('bet-' + v).classList.toggle('selected', v === amt));
  document.getElementById('bet-opt').classList.remove('selected');
}
function useOptimalBet() {
  const rec = Number(document.getElementById('bet-opt').dataset.rec || 25);
  chosenBet = rec;
  [10,25,50,100].forEach(v => document.getElementById('bet-' + v).classList.remove('selected'));
  document.getElementById('bet-opt').classList.add('selected');
}

function renderBankrollSvg(curve) {
  if (!curve || curve.length < 2) return '';
  const W = 380, H = 96, pad = 14;
  const mn = Math.min(...curve, 950), mx = Math.max(...curve, 1050);
  const span = Math.max(mx - mn, 10);
  const pts = curve.map((v, i) => {
    const x = pad + (W - 2*pad) * (i / (curve.length - 1));
    const y = H - pad - (H - 2*pad) * ((v - mn) / span);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  const y0 = H - pad - (H - 2*pad) * ((1000 - mn) / span);
  const col = curve[curve.length - 1] >= 1000 ? '#10b981' : '#ef4444';
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;background:#091020;border:1px solid #1e293b;border-radius:10px;">
    <line x1="${pad}" y1="${y0.toFixed(1)}" x2="${W-pad}" y2="${y0.toFixed(1)}" stroke="#475569" stroke-dasharray="4,4"/>
    <polyline fill="none" stroke="${col}" stroke-width="2.4" points="${pts}"/>
  </svg>`;
}

function renderState(st) {
  const tbl = document.getElementById('bj-table');
  tbl.dataset.bjPhase = st.phase;
  tbl.dataset.bjBankroll = st.bankroll;
  tbl.dataset.bjTc = st.shoe.true_count;

  document.getElementById('hud-bankroll').textContent = '$' + st.bankroll.toLocaleString();
  document.getElementById('hud-rc').textContent = (st.shoe.running_count >= 0 ? '+' : '') + st.shoe.running_count;
  const tc = st.shoe.true_count;
  const tcEl = document.getElementById('hud-tc');
  tcEl.textContent = (tc >= 0 ? '+' : '') + tc.toFixed(1);
  tcEl.style.color = tc >= 2 ? '#34d399' : (tc <= -2 ? '#fb7185' : '#f5c451');
  document.getElementById('hud-decks').textContent = st.shoe.decks_remaining.toFixed(1);
  document.getElementById('hud-pen').textContent = st.shoe.penetration_pct.toFixed(0) + '%';

  const optBtn = document.getElementById('bet-opt');
  optBtn.dataset.rec = st.recommended_bet;
  optBtn.textContent = `🎯 Risk-Clamped Bet ($${st.recommended_bet.toFixed(0)})`;

  document.getElementById('dealer-total').textContent = st.dealer_total || '—';
  const dcEl = document.getElementById('dealer-cards');
  dcEl.dataset.bjDealer = st.dealer_cards.join(',');
  dcEl.innerHTML = st.dealer_cards.length
    ? st.dealer_cards.map(cardHtml).join('')
    : '<span style="color:rgba(255,255,255,0.45);font-size:0.85rem;">Waiting for deal…</span>';

  document.getElementById('round-banner').textContent = st.round_summary || (st.phase === 'player_turn' ? 'Your turn — follow Exact-DP Co-Pilot or make your own call!' : 'Place your bet and click Deal Hand!');
  document.getElementById('ins-bar').style.display = (st.phase === 'insurance') ? 'flex' : 'none';

  const phEl = document.getElementById('player-hands');
  const activeHand = st.player_hands.find(h => h.active) || st.player_hands[0];
  phEl.dataset.bjPlayer = activeHand ? activeHand.cards.join(',') : '';
  if (!st.player_hands.length) {
    phEl.innerHTML = '<div style="color:rgba(255,255,255,0.45);font-size:0.85rem;padding:22px 0;">Click <b>Deal Hand</b> to start!</div>';
  } else {
    phEl.innerHTML = st.player_hands.map((h, i) => {
      const label = st.player_hands.length > 1 ? `Hand ${i+1}` : 'Your Hand';
      const soft = h.is_soft ? 'Soft ' : '';
      const out = h.outcome ? ` · ${h.outcome.toUpperCase()}` : '';
      return `<div class="hand-box ${h.active ? 'active' : ''}">
        <div class="cards">${h.cards.map(cardHtml).join('')}</div>
        <div class="zone-title">${label} <span class="tot-pill">${soft}${h.total}</span> <span style="color:#93c5fd;font-size:0.8rem;">Bet $${h.bet.toFixed(0)}${out}</span></div>
      </div>`;
    }).join('');
  }

  const legal = new Set(st.legal_actions || []);
  ['hit','stand','double','split','surrender'].forEach(a => {
    document.getElementById('act-' + a).disabled = !legal.has(a);
  });
  document.getElementById('btn-deal').disabled = (st.phase === 'player_turn' || st.phase === 'insurance');

  // Co-pilot + Close-Call + Dealer Distribution
  const adv = st.advice || {};
  const devEl = document.getElementById('deviation-box');
  const jPill = document.getElementById('judge-pill');
  const cc = adv.close_call || {};
  if (cc.is_close_call) {
    jPill.className = 'judge-pill judge-close';
    jPill.textContent = '⚠️ CLOSE CALL';
  } else {
    jPill.className = 'judge-pill judge-fast';
    jPill.textContent = '⚡ FAST DP';
  }
  document.getElementById('close-call-note').textContent = cc.reason || '';

  if (adv.action && adv.ev_by_action) {
    const ms = ((adv.latency_s || 0) * 1000).toFixed(1);
    document.getElementById('copilot-meta').innerHTML =
      `Optimal Move: <b style="color:#f5c451;font-size:1.05rem;">${adv.action.toUpperCase()}</b> · Solve: <b>${ms} ms</b>`;
    if (adv.is_count_deviation) {
      devEl.style.display = 'block';
      devEl.textContent = `🔥 COUNT DEVIATION! Live shoe DP says ${adv.action.toUpperCase()} (Basic Strategy says ${(adv.basic_strategy_action || '').toUpperCase()})`;
    } else {
      devEl.style.display = 'none';
    }
    const entries = Object.entries(adv.ev_by_action).sort((a,b) => b[1] - a[1]);
    document.getElementById('ev-bars').innerHTML = entries.map(([act, ev]) => {
      const isBest = act === adv.action;
      const pct = Math.min(100, Math.max(5, ((ev + 1.0) / 2.0) * 100));
      const col = ev > 0 ? '#10b981' : (ev > -0.25 ? '#f5c451' : '#ef4444');
      return `<div class="ev-row ${isBest ? 'best' : ''}">
        <div class="ev-head">
          <span><b>${act.toUpperCase()}</b> ${isBest ? '★ BEST' : ''}</span>
          <span style="color:${col};font-weight:700;">${ev >= 0 ? '+' : ''}${ev.toFixed(4)} u</span>
        </div>
        <div class="ev-track"><div class="ev-fill" style="width:${pct.toFixed(1)}%;background:${col};"></div></div>
      </div>`;
    }).join('');

    const dd = adv.dealer_dist || {};
    if (Object.keys(dd).length) {
      document.getElementById('dealer-dist').innerHTML = ['17','18','19','20','21','bust'].map(k =>
        `<div class="dist-cell"><div class="p" style="color:${k==='bust'?'#34d399':'#38bdf8'}">${((dd[k]||0)*100).toFixed(0)}%</div><div class="k">${k.toUpperCase()}</div></div>`
      ).join('');
    }
    const pb = adv.player_bust_prob;
    document.getElementById('player-bust-lbl').textContent = (pb !== undefined) ? `Hit Bust Risk: ${(pb*100).toFixed(1)}%` : '';
  } else {
    devEl.style.display = 'none';
    document.getElementById('ev-bars').innerHTML = '<div style="color:#64748b;font-size:0.8rem;">Deal a hand to run live exact shoe DP!</div>';
  }

  // Risk Manager Card
  const rk = st.risk || {};
  const gd = st.guardrails || {};
  document.getElementById('rk-edge').textContent = `${(rk.estimated_edge_pct||0) >= 0 ? '+' : ''}${(rk.estimated_edge_pct||0).toFixed(2)}%`;
  document.getElementById('rk-edge').style.color = (rk.estimated_edge_pct||0) > 0 ? '#34d399' : '#fb7185';
  document.getElementById('rk-kelly').textContent = '$' + (rk.half_kelly_bet || 10).toFixed(0);
  document.getElementById('rk-ror').textContent = (rk.risk_of_ruin_pct || 100).toFixed(1) + '%';
  document.getElementById('rk-cap').textContent = '$' + (rk.hard_cap || 120).toFixed(0);
  const gPill = document.getElementById('guardrail-pill');
  gPill.textContent = gd.status || 'ACTIVE';
  gPill.className = 'judge-pill ' + ((gd.status === 'ACTIVE') ? 'judge-fast' : 'judge-close');
  document.getElementById('guardrail-note').textContent =
    `Stop-Loss: $${(gd.stop_loss_floor||700).toFixed(0)} · Stop-Win: $${(gd.stop_win_ceiling||1600).toFixed(0)} · ${gd.reason || ''}`;

  // Audit & Session Telemetry
  const aud = st.audit || {};
  document.getElementById('audit-grade').textContent = `Skill Grade: ${aud.grade || '—'}`;
  document.getElementById('st-hands').textContent = st.stats.hands_played;
  const np = st.net_profit;
  const npEl = document.getElementById('st-net');
  npEl.textContent = (np >= 0 ? '+$' : '-$') + Math.abs(np).toFixed(0);
  npEl.style.color = np >= 0 ? '#34d399' : '#fb7185';
  document.getElementById('st-opt').textContent = (aud.optimal_pct !== undefined ? aud.optimal_pct.toFixed(1) : '100.0') + '%';
  document.getElementById('st-wlp').textContent =
    `W:${st.stats.wins} L:${st.stats.losses} P:${st.stats.pushes} BJ:${st.stats.blackjacks} · Avg Regret: ${(aud.avg_ev_regret||0).toFixed(4)}u · Close Calls: ${aud.close_calls||0}`;
  const wl = aud.worst_mistake;
  document.getElementById('worst-leak').textContent = wl
    ? `Worst Leak: ${wl.cards.join(' ')} vs ${wl.dealer} — played ${wl.chosen.toUpperCase()} instead of ${wl.optimal.toUpperCase()} (-${wl.ev_regret.toFixed(3)}u)`
    : (aud.decisions > 0 ? '✅ Zero EV mistakes logged in SQLite so far!' : '');
  document.getElementById('bankroll-svg').innerHTML = renderBankrollSvg(st.bankroll_curve);
}

async function loadSim() {
  try {
    const r = await fetch('/api/sim');
    const data = await r.json();
    if (!data.policies) return;
    let html = `<div style="font-size:0.74rem;margin-bottom:8px;color:#94a3b8;">${data.rules} · ${data.rounds_per_policy.toLocaleString()} rounds/policy (${data.elapsed_s}s)</div>`;
    html += `<table class="sim-tbl"><thead><tr><th>Policy</th><th>Edge %</th><th>Net/Rd ($10u)</th><th>±95% CI</th><th>Avg Bet</th></tr></thead><tbody>`;
    for (const row of data.policies) {
      const hi = row.policy === 'verisolve_count_spread_dp' ? 'highlight' : '';
      html += `<tr class="${hi}"><td>${row.policy}</td><td>${row.edge_pct >= 0 ? '+' : ''}${row.edge_pct.toFixed(3)}%</td><td>${row.net_per_round >= 0 ? '+' : ''}${row.net_per_round.toFixed(4)}</td><td>±${row.ci95.toFixed(4)}</td><td>$${row.avg_bet.toFixed(2)}</td></tr>`;
    }
    html += `</tbody></table>`;
    document.getElementById('sim-table-wrap').innerHTML = html;
  } catch (e) {}
}

async function api(path, body) {
  const r = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {});
  renderState(await r.json());
}
function dealHand() { api('/api/deal', {bet: chosenBet}); }
function sendAct(a) { api('/api/act', {action: a}); }
function aiPlayHand() { api('/api/ai_hand', {}); }
function aiAutoPlay(n) { api('/api/ai_autoplay', {n: n}); }
function resetShoe() { api('/api/reset', {}); }
api('/api/state');
loadSim();
</script>
</body>
</html>
"""


class WebBlackjackServer:
    """Thread-safe HTTP server hosting the live full-screen Blackjack Casino Table."""

    def __init__(self, host: str = "127.0.0.1", port: int = 7866, seed: int = 2026) -> None:
        self.host = host
        self.port = port
        self.lock = threading.Lock()
        self.session = BlackjackSession(num_decks=6, starting_bankroll=1000.0, seed=seed)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _make_handler(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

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

            def _read_json(self) -> Dict[str, Any]:
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0:
                    return {}
                raw = self.rfile.read(n).decode("utf-8")
                return json.loads(raw) if raw.strip() else {}

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    self._send_html(_HTML_PAGE)
                elif self.path == "/download/VeriSolve_RL_Presentation.pptx":
                    pptx_path = _ROOT / "VeriSolve_RL_Presentation.pptx"
                    if pptx_path.exists():
                        data = pptx_path.read_bytes()
                        self.send_response(200)
                        self.send_header(
                            "Content-Type",
                            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                        )
                        self.send_header(
                            "Content-Disposition",
                            'attachment; filename="VeriSolve_RL_Presentation.pptx"',
                        )
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        self._send_json({"error": "pptx not found"}, code=404)
                elif self.path == "/api/state":
                    with parent.lock:
                        self._send_json(parent.session.get_public_state())
                elif self.path == "/api/sim":
                    if _SIM_JSON.exists():
                        self._send_json(json.loads(_SIM_JSON.read_text(encoding="utf-8")))
                    else:
                        self._send_json({"policies": []})
                else:
                    self._send_json({"error": "not found"}, code=404)

            def do_POST(self) -> None:
                body = self._read_json()
                with parent.lock:
                    if self.path == "/api/deal":
                        self._send_json(parent.session.deal_round(bet=body.get("bet", 25)))
                    elif self.path == "/api/act":
                        self._send_json(parent.session.act(str(body.get("action", "")), actor="human"))
                    elif self.path == "/api/ai_hand":
                        self._send_json(parent.session.ai_play_current_hand())
                    elif self.path == "/api/ai_autoplay":
                        n = max(1, min(200, int(body.get("n", 25))))
                        self._send_json(parent.session.ai_autoplay_n_hands(n_hands=n, use_count_spread=True))
                    elif self.path == "/api/reset":
                        parent.session = BlackjackSession(num_decks=6, starting_bankroll=1000.0)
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
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def serve_forever(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        print(f"🂡 VeriSolve-RL Live Exact-DP Blackjack Table running at http://{self.host}:{self.port}")
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriSolve-RL Live Blackjack Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7866)
    args = parser.parse_args()
    WebBlackjackServer(host=args.host, port=args.port).serve_forever()


if __name__ == "__main__":
    main()
