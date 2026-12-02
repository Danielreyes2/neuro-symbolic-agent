"""Generate a self-contained, interactive keynote-ready HTML demo visualization.

Reads real training curves and benchmark JSONs from `~/neuro-symbolic-agent/results/`
(with embedded v0/v1 baseline fallback) and outputs `demo_presentation.html`.
Re-run after v2 + OOD finishes to automatically refresh all charts with 3-way results.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_HTML = ROOT / "demo_presentation.html"

DEFAULT_V0_V1 = {
    "v0_base": {
        "overall": {
            "count": 150,
            "pass_at_1": 0.1667,
            "pass_at_3": 0.4067,
            "feasible_at_1": 0.3533,
            "feasible_at_3": 0.4200,
            "safety_violation_rate": 0.0,
            "mean_turns": 2.433,
            "mean_latency_s": 17.834,
        },
        "by_difficulty": {
            "easy": {"pass_at_1": 0.42, "pass_at_3": 0.74, "feasible_at_1": 0.62, "feasible_at_3": 0.74},
            "medium": {"pass_at_1": 0.00, "pass_at_3": 0.16, "feasible_at_1": 0.14, "feasible_at_3": 0.16},
            "hard": {"pass_at_1": 0.08, "pass_at_3": 0.32, "feasible_at_1": 0.30, "feasible_at_3": 0.36},
        },
    },
    "v1_easy_grpo": {
        "overall": {
            "count": 150,
            "pass_at_1": 0.2933,
            "pass_at_3": 0.5733,
            "feasible_at_1": 0.5333,
            "feasible_at_3": 0.5933,
            "safety_violation_rate": 0.0,
            "mean_turns": 2.140,
            "mean_latency_s": 16.299,
        },
        "by_difficulty": {
            "easy": {"pass_at_1": 0.50, "pass_at_3": 0.80, "feasible_at_1": 0.68, "feasible_at_3": 0.80},
            "medium": {"pass_at_1": 0.14, "pass_at_3": 0.40, "feasible_at_1": 0.40, "feasible_at_3": 0.40},
            "hard": {"pass_at_1": 0.24, "pass_at_3": 0.52, "feasible_at_1": 0.52, "feasible_at_3": 0.58},
        },
    },
}


def load_data() -> Dict[str, Any]:
    v1_curve_path = RESULTS_DIR / "v1_train_curve.json"
    v2_full_curve_path = RESULTS_DIR / "v2_full_train_curve.jsonl"
    v2_stage2_curve_path = RESULTS_DIR / "v2_train_curve.jsonl"
    v2_eval_path = RESULTS_DIR / "neuro_symbolic_v2_and_ood_results.json"
    frontier_path = RESULTS_DIR / "frontier_gemini_results.json"
    messy_path = RESULTS_DIR / "messy_unsat_suite.json"

    train_curve: List[Dict[str, Any]] = []
    curve_mode = "v1"
    if v2_full_curve_path.exists():
        curve_mode = "v2_full"
        for line in v2_full_curve_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            train_curve.append(
                {
                    "step": int(d["step"]),
                    "tier": d.get("tier", "easy"),
                    "reward": float(d["mean_reward"]),
                    "syntax": round(float(d["syntax_ok"]) * 100),
                    "feasible": round(float(d["feasible"]) * 100),
                    "optimal": round(float(d["optimal"]) * 100),
                    "safety": int(d.get("safety", 0)),
                }
            )
    else:
        v1_curve: List[Dict[str, Any]] = []
        if v1_curve_path.exists():
            v1_curve = json.loads(v1_curve_path.read_text(encoding="utf-8"))
        v2_curve: List[Dict[str, Any]] = []
        if v2_stage2_curve_path.exists():
            for line in v2_stage2_curve_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                v2_curve.append(
                    {
                        "step": 150 + int(d["step"]),
                        "tier": d.get("tier", "medium"),
                        "reward": float(d["mean_reward"]),
                        "syntax": round(float(d["syntax_ok"]) * 100),
                        "feasible": round(float(d["feasible"]) * 100),
                        "optimal": round(float(d["optimal"]) * 100),
                        "safety": int(d.get("safety", 0)),
                    }
                )
        train_curve = [{**r, "tier": "easy"} for r in v1_curve] + v2_curve

    eval_150: Dict[str, Any] = {
        "v0_base": DEFAULT_V0_V1["v0_base"],
        "v1_easy_grpo": DEFAULT_V0_V1["v1_easy_grpo"],
        "v2_full_curriculum_grpo": None,
    }
    ood_30: Dict[str, Any] = {}

    if v2_eval_path.exists():
        raw = json.loads(v2_eval_path.read_text(encoding="utf-8"))
        for k in ("v0_base", "v1_easy_grpo", "v2_full_curriculum_grpo"):
            if raw.get("eval_150", {}).get(k):
                eval_150[k] = raw["eval_150"][k]["summary"]
        for k in ("v0_base", "v1_easy_grpo", "v2_full_curriculum_grpo"):
            if raw.get("ood_30", {}).get(k):
                ood_30[k] = raw["ood_30"][k]["summary"]

    frontier_data: Optional[Dict[str, Any]] = None
    if frontier_path.exists():
        frontier_data = json.loads(frontier_path.read_text(encoding="utf-8"))

    messy_summary: Optional[Dict[str, Any]] = None
    if messy_path.exists():
        m_raw = json.loads(messy_path.read_text(encoding="utf-8"))
        messy_summary = {
            "total": m_raw.get("total", 0),
            "num_feasible": m_raw.get("num_feasible", 0),
            "num_unsat": m_raw.get("num_unsat", 0),
            "roundtrip": m_raw.get("sandbox_unsat_roundtrip_check", {}),
        }

    messy_eval_path = RESULTS_DIR / "messy_unsat_eval_results.json"
    messy_eval_data: Optional[Dict[str, Any]] = None
    if messy_eval_path.exists():
        messy_eval_data = json.loads(messy_eval_path.read_text(encoding="utf-8"))

    # Domain 2: Texas Hold'em Poker artifacts
    poker_frontier_path = RESULTS_DIR / "poker_frontier_results.json"
    poker_frontier = (
        json.loads(poker_frontier_path.read_text(encoding="utf-8"))
        if poker_frontier_path.exists()
        else None
    )

    poker_bench_path = RESULTS_DIR / "poker_benchmark_results.json"
    poker_bench = (
        json.loads(poker_bench_path.read_text(encoding="utf-8"))
        if poker_bench_path.exists()
        else None
    )

    poker_arena_path = RESULTS_DIR / "poker_arena_results.json"
    poker_arena = (
        json.loads(poker_arena_path.read_text(encoding="utf-8"))
        if poker_arena_path.exists()
        else None
    )

    poker_curve_path = RESULTS_DIR / "poker_train_curve.jsonl"
    poker_curve: List[Dict[str, Any]] = []
    if poker_curve_path.exists():
        for line in poker_curve_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            poker_curve.append(
                {
                    "step": int(d["step"]),
                    "tier": d.get("tier", "easy"),
                    "reward": float(d["mean_reward"]),
                    "syntax": round(float(d["syntax_ok"]) * 100),
                    "optimal": round(float(d["optimal"]) * 100),
                    "safety": int(d.get("safety", 0)),
                }
            )

    bj_sim_path = RESULTS_DIR / "blackjack_sim_results.json"
    bj_sim = (
        json.loads(bj_sim_path.read_text(encoding="utf-8"))
        if bj_sim_path.exists()
        else None
    )

    return {
        "eval_150": eval_150,
        "ood_30": ood_30,
        "frontier": frontier_data,
        "messy_unsat": messy_summary,
        "messy_eval": messy_eval_data,
        "train_curve": train_curve,
        "curve_mode": curve_mode,
        "has_v2": eval_150["v2_full_curriculum_grpo"] is not None,
        "has_ood": bool(ood_30),
        "has_frontier": frontier_data is not None,
        "has_messy_eval": messy_eval_data is not None,
        "poker_frontier": poker_frontier,
        "poker_bench": poker_bench,
        "poker_arena": poker_arena,
        "poker_curve": poker_curve,
        "has_poker_frontier": poker_frontier is not None,
        "has_poker_bench": poker_bench is not None,
        "has_poker_arena": poker_arena is not None,
        "has_poker_curve": len(poker_curve) > 0,
        "blackjack_sim": bj_sim,
        "has_blackjack_sim": bj_sim is not None,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Neuro-Symbolic RL Agent — Live Demo & Benchmark</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel-2: #151f38;
    --border: rgba(148, 163, 184, 0.16);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #38bdf8;
    --emerald: #34d399;
    --violet: #a78bfa;
    --amber: #fbbf24;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background:
      radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.11), transparent 36%),
      radial-gradient(circle at 88% 12%, rgba(167, 139, 250, 0.12), transparent 38%),
      var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding-bottom: 80px;
  }
  code, pre, .mono {
    font-family: "JetBrains Mono", "SFMono-Regular", Menlo, Consolas, monospace;
  }
  .nav {
    position: sticky; top: 0; z-index: 50;
    backdrop-filter: blur(14px);
    background: rgba(7, 11, 20, 0.82);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: -0.02em; }
  .pill {
    font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em;
    padding: 3px 9px; border-radius: 999px;
    background: rgba(56, 189, 248, 0.14); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.35);
  }
  .pill.green { background: rgba(52, 211, 153, 0.14); color: var(--emerald); border-color: rgba(52, 211, 153, 0.35); }
  .pill.violet { background: rgba(167, 139, 250, 0.14); color: var(--violet); border-color: rgba(167, 139, 250, 0.35); }
  .nav-links { display: flex; gap: 18px; font-size: 13px; }
  .nav-links a { color: var(--muted); text-decoration: none; transition: color .15s; }
  .nav-links a:hover { color: var(--text); }

  .container { max-width: 1200px; margin: 0 auto; padding: 36px 24px 0; }
  .hero { text-align: center; padding: 24px 0 36px; }
  .hero h1 {
    font-size: clamp(2rem, 4vw, 3.2rem);
    font-weight: 800; letter-spacing: -0.03em; line-height: 1.12;
    background: linear-gradient(120deg, #ffffff 10%, #7dd3fc 52%, #c4b5fd 92%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 14px;
  }
  .hero p { color: var(--muted); max-width: 780px; margin: 0 auto; font-size: 16.5px; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 16px; margin-top: 28px;
  }
  .kpi {
    background: linear-gradient(180deg, rgba(21,31,56,0.9), rgba(15,23,42,0.92));
    border: 1px solid var(--border); border-radius: 16px; padding: 20px;
    position: relative; overflow: hidden;
  }
  .kpi::after {
    content: ""; position: absolute; inset: 0 0 auto 0; height: 2px;
    background: linear-gradient(90deg, var(--cyan), var(--violet));
    opacity: 0.7;
  }
  .kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .kpi-val { font-size: 32px; font-weight: 800; letter-spacing: -0.02em; margin: 6px 0 4px; }
  .kpi-sub { font-size: 13px; color: var(--emerald); font-weight: 600; }

  section { margin-top: 44px; }
  .sec-head { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 16px; flex-wrap: wrap; }
  .sec-title { font-size: 22px; font-weight: 700; letter-spacing: -0.02em; }
  .sec-desc { color: var(--muted); font-size: 14px; margin-top: 4px; }

  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 18px; padding: 22px;
  }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }

  /* Architecture Flow */
  .pipe {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; align-items: stretch;
  }
  @media (max-width: 900px) { .pipe { grid-template-columns: 1fr; } }
  .node {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px;
    padding: 16px; cursor: pointer; transition: all .2s; position: relative;
  }
  .node:hover, .node.active {
    border-color: var(--cyan);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35), 0 10px 30px rgba(56, 189, 248, 0.12);
    transform: translateY(-2px);
  }
  .node.danger {
    border-color: var(--rose);
    box-shadow: 0 0 0 1px rgba(251, 113, 133, 0.4), 0 10px 30px rgba(251, 113, 133, 0.16);
  }
  .node.success {
    border-color: var(--emerald);
    box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.4), 0 10px 30px rgba(52, 211, 153, 0.16);
  }
  .node-step { font-size: 11px; color: var(--cyan); font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
  .node-title { font-size: 15px; font-weight: 700; margin: 4px 0 6px; }
  .node-body { font-size: 12.5px; color: var(--muted); }

  /* Interactive Controls */
  .btn-row { display: flex; gap: 10px; flex-wrap: wrap; }
  button {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    padding: 8px 14px; border-radius: 10px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all .15s;
  }
  button:hover { border-color: var(--cyan); color: #fff; }
  button.primary {
    background: linear-gradient(135deg, #0284c7, #6366f1); border-color: transparent; color: #fff;
  }
  button.primary:hover { filter: brightness(1.1); }
  button.warn { border-color: rgba(251, 113, 133, 0.5); color: var(--rose); }
  button.active-tab { background: rgba(56, 189, 248, 0.16); border-color: var(--cyan); color: var(--cyan); }

  .sim-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 18px; margin-top: 18px; }
  @media (max-width: 900px) { .sim-grid { grid-template-columns: 1fr; } }
  pre.codebox {
    background: #050811; border: 1px solid var(--border); border-radius: 12px;
    padding: 14px; font-size: 12.2px; overflow-x: auto; color: #cbd5e1; max-height: 290px;
  }
  .status-banner {
    border-radius: 12px; padding: 12px 14px; font-size: 13px; margin-bottom: 12px;
    border: 1px solid var(--border); background: rgba(15, 23, 42, 0.9);
  }
  .status-banner.ok { border-color: rgba(52, 211, 153, 0.45); background: rgba(52, 211, 153, 0.09); color: #a7f3d0; }
  .status-banner.bad { border-color: rgba(251, 113, 133, 0.45); background: rgba(251, 113, 133, 0.09); color: #fecdd3; }
  .status-banner.mid { border-color: rgba(251, 191, 36, 0.45); background: rgba(251, 191, 36, 0.09); color: #fde68a; }

  .worker-row { margin-bottom: 12px; }
  .worker-head { display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; }
  .bar-track {
    height: 28px; background: #050811; border: 1px solid var(--border);
    border-radius: 8px; display: flex; gap: 3px; padding: 3px; overflow: hidden;
  }
  .task-chip {
    border-radius: 5px; font-size: 11px; font-weight: 700; display: flex; align-items: center;
    justify-content: center; color: #050811; padding: 0 6px; white-space: nowrap;
  }

  .legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12.5px; color: var(--muted); margin-bottom: 10px; }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
  .chart-wrap { width: 100%; overflow-x: auto; }
  svg text { font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; }

  .insight-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
  .insight { background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px; padding: 18px; }
  .insight h3 { font-size: 15px; margin-bottom: 8px; display: flex; align-items: center; gap: 8px; }
  .insight p { font-size: 13.5px; color: var(--muted); }
  .badge-num { font-weight: 800; color: var(--text); }
  body.slide-mode .slide-unit { display: none; }
  body.slide-mode .slide-unit.slide-active { display: block; animation: fadeIn .18s ease; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
  .slide-controls {
    position: fixed; bottom: 18px; right: 24px; z-index: 99; display: none; align-items: center; gap: 10px;
    background: rgba(15, 23, 42, 0.94); border: 1px solid rgba(56, 189, 248, 0.45);
    padding: 8px 14px; border-radius: 999px; box-shadow: 0 10px 30px rgba(0,0,0,0.55);
  }
  body.slide-mode .slide-controls { display: flex; }
  table.bj-tbl { width: 100%; border-collapse: collapse; font-size: 12.5px; font-family: monospace; margin-top: 8px; }
  table.bj-tbl th, table.bj-tbl td { padding: 7px 10px; border-bottom: 1px solid rgba(148,163,184,0.14); text-align: right; }
  table.bj-tbl th:first-child, table.bj-tbl td:first-child { text-align: left; }
  table.bj-tbl tr.best { background: rgba(52,211,153,0.14); color: var(--emerald); font-weight: 800; }
</style>
</head>
<body>

<nav class="nav">
  <div class="brand">
    <span style="font-size:18px;">⚡</span>
    <span>VeriSolve-RL · Neuro-Symbolic Agent</span>
    <span class="pill" id="stage-badge">Qwen3-8B · GRPO + Sandboxes</span>
  </div>
  <div class="nav-links" style="align-items:center;">
    <a href="#pipeline">Simulator</a>
    <a href="#benchmarks">Scheduling</a>
    <a href="#poker-section">Games</a>
    <a href="#training">GRPO Curve</a>
    <button class="primary" id="btn-slide-mode" onclick="toggleSlideMode()" style="padding:5px 12px;font-size:12px;">🎞️ Slide Mode (←/→)</button>
  </div>
</nav>

<div class="slide-controls">
  <button onclick="stepSlide(-1)">← Prev</button>
  <span id="slide-counter" class="mono" style="font-size:12.5px;color:var(--cyan);font-weight:700;">1 / 6</span>
  <button onclick="stepSlide(1)">Next →</button>
  <button onclick="toggleSlideMode()" style="font-size:11.5px;">Exit Slides</button>
</div>

<main class="container">
  <div class="hero">
    <h1>VeriSolve-RL: One 8B Engine Mastering Optimization &amp; Imperfect-Information Poker</h1>
    <p>
      Pure LLMs fail at exact mathematical reasoning in both <b>Combinatorial Scheduling</b> (<code>0%</code> OOD) and
      <b>Texas Hold'em Poker</b> (<code>0%</code> OOD, burning <code>55.7</code> chips/hand).
      A single 4-bit <b>Qwen3-8B</b> base model serving two hot-swappable <b>250-step GRPO LoRA adapters</b>
      (<code>scheduling_v2</code> + <code>poker_v2</code>) backed by one AST-whitelisted 1.5s sandbox masters both domains.
    </p>
    <div class="kpi-grid" id="kpi-grid"></div>
  </div>

  <!-- SECTION 1: INTERACTIVE ARCHITECTURE & LIVE SIMULATOR -->
  <section id="pipeline">
    <div class="sec-head">
      <div>
        <div class="sec-title">1. Interactive Two-Domain Neuro-Symbolic Simulator</div>
        <div class="sec-desc">Click any scenario below to walk your audience through Scheduling, Poker Nash LP, self-repair, UNSAT proofs, and security blocks.</div>
      </div>
      <div class="btn-row">
        <button class="active-tab" id="btn-sim-opt" onclick="runScenario('optimal')">✅ Scheduling CP-SAT</button>
        <button id="btn-sim-poker" onclick="runScenario('poker_nash')">🃏 Poker 3×3 Nash LP</button>
        <button id="btn-sim-repair" onclick="runScenario('repair')">🔁 Turn-1 → Turn-2 Repair</button>
        <button id="btn-sim-unsat" onclick="runScenario('unsat_proof')">🔎 UNSAT Conflict Proof</button>
        <button class="warn" id="btn-sim-hack" onclick="runScenario('hack_cost')">🛡️ Hack: Fake Cost</button>
        <button class="warn" id="btn-sim-ast" onclick="runScenario('hack_ast')">🚫 AST Block: import os</button>
      </div>
    </div>

    <div class="card">
      <div class="pipe" id="pipe-nodes">
        <div class="node" id="node-0">
          <div class="node-step">Step 1 · Input</div>
          <div class="node-title">Scheduling Problem</div>
          <div class="node-body">Workers, capacities, tasks, loads, costs, conflicts &amp; unavailability.</div>
        </div>
        <div class="node" id="node-1">
          <div class="node-step">Step 2 · Policy</div>
          <div class="node-title">Qwen3-8B (GRPO)</div>
          <div class="node-body">Synthesizes self-contained Python CP-SAT or Z3 solver script.</div>
        </div>
        <div class="node" id="node-2">
          <div class="node-step">Step 3 · Sandbox</div>
          <div class="node-title">AST Whitelist + 1.5s</div>
          <div class="node-body">Blocks unsafe imports/dunders; executes in spawned process.</div>
        </div>
        <div class="node" id="node-3">
          <div class="node-step">Step 4 · Verifier</div>
          <div class="node-title">Independent Validator</div>
          <div class="node-body">Recomputes coverage, capacity, conflicts &amp; exact cost vs CP-SAT opt.</div>
        </div>
        <div class="node" id="node-4">
          <div class="node-step">Step 5 · Signal</div>
          <div class="node-title">GRPO / Repair Loop</div>
          <div class="node-body">Reward <code>0.2·syn + 0.5·con + 0.3·opt</code> (or <code>-1.0</code> safety) &amp; ≤3 repair turns.</div>
        </div>
      </div>

      <div class="sim-grid">
        <div>
          <div class="status-banner ok" id="sim-banner"></div>
          <pre class="codebox" id="sim-code"></pre>
        </div>
        <div>
          <div style="font-size:13px; font-weight:700; margin-bottom:10px; display:flex; justify-content:space-between;">
            <span>Live Ground-Truth Schedule Verifier</span>
            <span class="mono" id="sim-cost-badge" style="color:var(--emerald)"></span>
          </div>
          <div id="worker-board"></div>
          <div style="margin-top:12px; font-size:12px; color:var(--muted);" id="sim-checks"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- SECTION 2: BENCHMARK CHARTS -->
  <section id="benchmarks">
    <div class="sec-head">
      <div>
        <div class="sec-title">2. Held-Out Evaluation Benchmarks</div>
        <div class="sec-desc" id="bench-subtitle">150 unseen multi-constraint scheduling problems (50 Easy · 50 Medium · 50 Hard) with up to 3 repair turns.</div>
      </div>
      <div class="btn-row">
        <button class="active-tab" id="tab-p1" onclick="setTierMetric('pass_at_1')">Pass@1 (First Try)</button>
        <button id="tab-p3" onclick="setTierMetric('pass_at_3')">Pass@3 (With Repair)</button>
        <button id="tab-f1" onclick="setTierMetric('feasible_at_1')">Feasible@1</button>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="font-weight:700; margin-bottom:6px;">Overall Metrics (150 Held-Out Problems)</div>
        <div class="legend" id="legend-overall"></div>
        <div class="chart-wrap" id="chart-overall"></div>
      </div>
      <div class="card">
        <div style="font-weight:700; margin-bottom:6px;" id="tier-chart-title">Pass@1 Breakdown by Difficulty Tier</div>
        <div class="legend" id="legend-tier"></div>
        <div class="chart-wrap" id="chart-tier"></div>
      </div>
    </div>

    <div class="card" id="ood-card" style="margin-top:18px; display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
        <div>
          <div style="font-weight:700;">Out-of-Distribution (OOD) Stress Test — 30 Extra-Hard Problems</div>
          <div style="font-size:13px; color:var(--muted);">6–7 workers · 14–16 tasks · 10–14 conflicts · 6–9 unavailable pairs (larger than anything seen in training)</div>
        </div>
        <span class="pill violet">Zero-Shot Scale Generalization</span>
      </div>
      <div class="legend" id="legend-ood"></div>
      <div class="chart-wrap" id="chart-ood"></div>
    </div>
    <div class="card" id="frontier-card" style="margin-top:18px; display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
        <div>
          <div style="font-weight:700;" id="frontier-title">Frontier Comparison — 8B GRPO v2 vs. Gemini (Pure-LLM &amp; Code+Sandbox) on 30 OOD Problems</div>
          <div style="font-size:13px; color:var(--muted);">Same 30 extra-hard OOD problems (6–7 workers, 14–16 tasks), same AST sandbox &amp; independent validator.</div>
        </div>
        <span class="pill green">8B Local LoRA vs. Frontier API</span>
      </div>
      <div class="legend" id="legend-frontier"></div>
      <div class="chart-wrap" id="chart-frontier"></div>
    </div>

    <div class="card" id="messy-card" style="margin-top:18px; display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
        <div>
          <div style="font-weight:700;">Real-World Messy English + UNSAT Conflict Proofs (30 Slack/Email Requests)</div>
          <div style="font-size:13px; color:var(--muted);">15 feasible workplace requests + 15 impossible (UNSAT) requests — measuring optimal solve rate, verified Z3 UNSAT cores, and hallucination prevention.</div>
        </div>
        <span class="pill">0% Hallucinated Schedules on UNSAT</span>
      </div>
      <div class="legend" id="legend-messy"></div>
      <div class="chart-wrap" id="chart-messy"></div>
    </div>
  </section>

  <!-- SECTION 2B: DOMAIN 2 — IMPERFECT-INFORMATION TEXAS HOLD'EM POKER -->
  <section id="poker-section">
    <div class="sec-head">
      <div>
        <div class="sec-title">3. Domain 2: Imperfect-Information Texas Hold'em Poker &amp; Live HUNL Arena</div>
        <div class="sec-desc">Same <code>Qwen3-8B</code> base model + same AST sandbox executing exact <code>treys</code> equity enumeration &amp; OR-Tools GLOP Nash Equilibrium LPs.</div>
      </div>
      <span class="pill green">Hot-Swappable LoRA #2: poker_v2</span>
    </div>

    <div class="grid-2">
      <div class="card" id="poker-frontier-card" style="display:none;">
        <div style="font-weight:700; margin-bottom:4px;">30 OOD Poker Stress Spots — Pure-LLM vs. Neuro-Symbolic</div>
        <div style="font-size:12.5px; color:var(--muted); margin-bottom:10px;">15 Flop Deep-Stack 5-Action + 15 4×4 Zero-Sum Nash LP spots (harder than training).</div>
        <div class="legend" id="legend-poker-ood"></div>
        <div class="chart-wrap" id="chart-poker-ood"></div>
        <div id="poker-ev-loss-note" style="margin-top:10px; font-size:12.5px; color:var(--emerald); font-weight:600;"></div>
      </div>

      <div class="card" id="poker-eval-card" style="display:none;">
        <div style="font-weight:700; margin-bottom:4px;">150 Held-Out Poker Spots (Easy River · Medium Turn · Hard 3×3 Nash LP)</div>
        <div style="font-size:12.5px; color:var(--muted); margin-bottom:10px;"><code>v0 Base Qwen3-8B</code> vs. <code>poker_v2</code> (250-Step 3-Stage Curriculum GRPO, ≤3 repair turns).</div>
        <div class="legend" id="legend-poker-eval"></div>
        <div class="chart-wrap" id="chart-poker-eval"></div>
      </div>
    </div>

    <div class="card" id="bj-sim-card" style="margin-top:18px; display:none;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:8px;">
        <div>
          <div style="font-weight:700;">Domain 3: Exact Finite-Shoe DP Blackjack — 1.5-Million-Round Statistical Proof</div>
          <div style="font-size:13px; color:var(--muted);" id="bj-sim-sub">250,000 rounds per policy · 6-Deck S17 · 3:2 BJ · Hi-Lo Spread + Kelly Risk Manager</div>
        </div>
        <span class="pill green">+0.502% Player Advantage</span>
      </div>
      <div id="bj-sim-table"></div>
    </div>
  </section>

  <!-- SECTION 4: REAL GRPO TRAINING CURVE -->
  <section id="training">
    <div class="sec-head">
      <div>
        <div class="sec-title">4. Real 250-Step GRPO Training Progression (Scheduling &amp; Poker)</div>
        <div class="sec-desc">Actual per-step reward &amp; optimal solve rate across 8 parallel sandboxed rollouts per step (15-step moving average highlighted).</div>
      </div>
      <div class="btn-row">
        <button class="active-tab" id="curve-dom-sched" onclick="setCurveDomain('sched')">📅 Scheduling LoRA</button>
        <button id="curve-dom-poker" onclick="setCurveDomain('poker')">🃏 Poker LoRA</button>
        <button class="active-tab" id="curve-reward" onclick="setCurveMetric('reward')">Mean Reward</button>
        <button id="curve-optimal" onclick="setCurveMetric('optimal')">Optimal Rate (%)</button>
        <button id="curve-syntax" onclick="setCurveMetric('syntax')">Syntax OK (%)</button>
      </div>
    </div>

    <div class="card">
      <div class="legend">
        <span><span class="dot" style="background:rgba(56,189,248,0.35)"></span>Raw Step Value (n=8 rollouts)</span>
        <span><span class="dot" style="background:#38bdf8"></span>15-Step Rolling Average</span>
        <span id="curve-stage-note" style="color:var(--violet)"></span>
      </div>
      <div class="chart-wrap" id="chart-curve"></div>
    </div>
  </section>

  <!-- SECTION 4: ENGINEERING HIGHLIGHTS -->
  <section id="engineering">
    <div class="sec-head">
      <div>
        <div class="sec-title">4. Key Engineering Breakthroughs</div>
        <div class="sec-desc">Why the pipeline works reliably on a single 24 GB L4 GPU without reward hacking.</div>
      </div>
    </div>

    <div class="insight-grid">
      <div class="insight">
        <h3>🔍 Diagnostic Win: 58% → 0% Truncation</h3>
        <p>
          Initial 10-step dry run averaged only <span class="badge-num">+0.099</span> reward because verbose prose clipped
          <span class="badge-num">58%</span> of rollouts at 1024 tokens (100% of hard tasks). Switching to a strict code-only prompt
          + 1536-token budget eliminated truncation completely and jumped early reward <span class="badge-num">4× to +0.385</span>.
        </p>
      </div>
      <div class="insight">
        <h3>🛡️ Zero-Trust Anti-Reward-Hacking</h3>
        <p>
          An AST import/builtin whitelist blocks <code style="color:var(--rose)">os, subprocess, eval, open, __dunders__</code>
          with a <span class="badge-num">-1.0</span> penalty, while a spawned 1.5s-timeout process + independent validator
          recomputes every constraint and true cost from scratch (<span class="badge-num">0% safety violations</span> in eval).
        </p>
      </div>
      <div class="insight">
        <h3>⚡ Single-GPU Efficiency (L4 24 GB)</h3>
        <p>
          4-bit QLoRA + Unsloth + vLLM co-located on one L4 GPU (~49–52% vLLM utilization) paired with an 8-thread
          <code style="color:var(--cyan)">ThreadPoolExecutor</code> verifies 8 full CP-SAT/Z3 solver rollouts in just
          <span class="badge-num">~1.1 seconds</span> per RL step.
        </p>
      </div>
      <div class="insight">
        <h3>🃏 Poker Diagnostic Win: 12% → 100% Syntax OK</h3>
        <p>
          Base <code style="color:var(--cyan)">Qwen3-8B</code> crashed on 75% of raw <code style="color:var(--amber)">treys</code>
          scripts (<code style="color:var(--rose)">KeyError: 8</code>, double <code style="color:var(--rose)">Card.new(int)</code>).
          Exposing an isolated symbolic primitive <code style="color:var(--emerald)">poker_tools.hand_equity</code> (while blocking
          all validator modules) lifted syntax from <span class="badge-num">12% → 100%</span> and Medium Turn optimal from
          <span class="badge-num">0% → 100%</span> in training!
        </p>
      </div>
      <div class="insight">
        <h3>📊 Error Analysis: 5.3× Drop in KeyErrors</h3>
        <p>
          On 30 OOD problems, GRPO cut unavailable-pair <code style="color:var(--amber)">KeyError</code> crashes from
          <span class="badge-num">16/27</span> (Base) down to <span class="badge-num">3/12</span> (v2). Remaining v2
          misses are mostly length-bound (7/12 OOD) or edge-case constraint phrasing — with only <span class="badge-num">1</span>
          feasible-but-suboptimal miss across all 150 eval tasks.
        </p>
      </div>
    </div>
  </section>
</main>

<script>
const DATA = __DATA_JSON__;

const COLORS = {
  v0: "#64748b",
  v1: "#38bdf8",
  v2: "#34d399",
};

const fmtPct = v => (v * 100).toFixed(1) + "%";

// 1. Render Headline KPIs
function renderKPIs() {
  const v0 = DATA.eval_150.v0_base.overall;
  const best = DATA.has_v2 ? DATA.eval_150.v2_full_curriculum_grpo.overall : DATA.eval_150.v1_easy_grpo.overall;
  const bestTag = DATA.has_v2 ? "v2 Full-Curriculum GRPO" : "v1 Easy-GRPO";
  const bestHard = DATA.has_v2
    ? DATA.eval_150.v2_full_curriculum_grpo.by_difficulty.hard.pass_at_1
    : DATA.eval_150.v1_easy_grpo.by_difficulty.hard.pass_at_1;
  const baseHard = DATA.eval_150.v0_base.by_difficulty.hard.pass_at_1;

  const relP1 = Math.round(((best.pass_at_1 - v0.pass_at_1) / Math.max(v0.pass_at_1, 0.001)) * 100);
  const relP3 = Math.round(((best.pass_at_3 - v0.pass_at_3) / Math.max(v0.pass_at_3, 0.001)) * 100);
  const latDelta = (((best.mean_latency_s - v0.mean_latency_s) / v0.mean_latency_s) * 100).toFixed(1);

  document.getElementById("stage-badge").textContent = DATA.has_poker_bench
    ? "Qwen3-8B · Dual LoRAs (Scheduling + Poker)"
    : "Qwen3-8B · Scheduling v2 + Poker GRPO";

  const kpis = [
    { label: "Scheduling Pass@1 (150)", val: fmtPct(best.pass_at_1), sub: `↑ +${relP1}% vs Base (${fmtPct(v0.pass_at_1)}) · ${bestTag}` },
    { label: "Scheduling OOD (30)", val: DATA.ood_30.v2_full_curriculum_grpo ? fmtPct(DATA.ood_30.v2_full_curriculum_grpo.overall.pass_at_3) : fmtPct(best.pass_at_3), sub: `vs 0.0% Pure-LLM Gemini · 0% Safety Viol` },
  ];

  if (DATA.has_poker_bench && DATA.poker_bench.eval_150 && DATA.poker_bench.eval_150.poker_v2) {
    const pv0 = DATA.poker_bench.eval_150.v0_base;
    const pv2 = DATA.poker_bench.eval_150.poker_v2;
    kpis.push({
      label: "Poker Pass@1 / Pass@3 (150)",
      val: `${pv2.pass1_optimal_pct.toFixed(1)}% / ${pv2.pass3_optimal_pct.toFixed(1)}%`,
      sub: `vs Base ${pv0.pass1_optimal_pct.toFixed(1)}% · Easy/Med/Hard Nash LP`,
    });
  } else if (DATA.has_poker_frontier) {
    const pf = DATA.poker_frontier;
    kpis.push({
      label: "Poker 30-OOD (Sandbox vs Pure)",
      val: `${pf.code_sandbox.pass3_optimal_pct.toFixed(1)}%`,
      sub: `vs ${pf.pure_llm.pass1_optimal_pct.toFixed(1)}% Pure-LLM · ${(pf.pure_llm.mean_ev_loss / Math.max(pf.code_sandbox.mean_ev_loss, 0.01)).toFixed(0)}× Lower EV Loss`,
    });
  }

  if (DATA.has_poker_arena && DATA.poker_arena.poker_v2) {
    const ar = DATA.poker_arena.poker_v2;
    kpis.push({
      label: "Live 4-Bot HUNL Arena",
      val: `${ar.overall_bb_per_100 >= 0 ? '+' : ''}${ar.overall_bb_per_100.toFixed(0)} BB/100`,
      sub: `P50 ${ar.p50_latency_s.toFixed(2)}s · ${ar.illegal_attempts} Illegal Moves`,
    });
  } else {
    kpis.push({
      label: "Poker EV Loss Reduction",
      val: DATA.has_poker_frontier ? `${DATA.poker_frontier.code_sandbox.mean_ev_loss.toFixed(2)} chips` : "0.19 chips",
      sub: DATA.has_poker_frontier ? `vs ${DATA.poker_frontier.pure_llm.mean_ev_loss.toFixed(1)} chips Pure-LLM · 100% Action Acc` : `291× lower than Pure-LLM`,
    });
  }

  document.getElementById("kpi-grid").innerHTML = kpis.map(k => `
    <div class="kpi">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");
}

// 2. Interactive Simulator
const SCENARIOS = {
  optimal: {
    bannerClass: "ok",
    banner: "✅ <b>Optimal Verified (Reward = +1.00)</b> — AST clean, CP-SAT solved in 0.63s, all constraints & exact optimal cost verified.",
    activeNodes: [0,1,2,3,4], nodeClass: "success",
    costText: "Actual: 47 == Optimal: 47 ✅",
    code: `from ortools.sat.python import cp_model
import json

model = cp_model.CpModel()
workers = {"W0": 6, "W1": 6, "W2": 5}
tasks   = {"T0": 2, "T1": 3, "T2": 2, "T3": 3, "T4": 2, "T5": 2}
unavail = {("T2", "W0"), ("T4", "W2")}
conflicts = [("T0", "T1"), ("T3", "T5")]

# Create ALL vars & zero unavailable pairs (avoids KeyError!)
x = {(t, w): model.NewBoolVar(f"x_{t}_{w}") for t in tasks for w in workers}
for t, w in unavail:
    model.Add(x[(t, w)] == 0)
for t in tasks:
    model.Add(sum(x[(t, w)] for w in workers) == 1)
for w, cap in workers.items():
    model.Add(sum(tasks[t] * x[(t, w)] for t in tasks) <= cap)
for a, b in conflicts:
    for w in workers:
        model.Add(x[(a, w)] + x[(b, w)] <= 1)

model.Minimize(sum(cost[t][w] * x[(t, w)] for t in tasks for w in workers))
solver = cp_model.CpSolver(); solver.Solve(model)
print(json.dumps({"assignments": assign, "total_cost": 47}))`,
    workers: [
      { id: "W0", cap: 6, tasks: [{id:"T0", load:2, color:"#38bdf8"}, {id:"T3", load:3, color:"#a78bfa"}] },
      { id: "W1", cap: 6, tasks: [{id:"T1", load:3, color:"#34d399"}, {id:"T4", load:2, color:"#fbbf24"}] },
      { id: "W2", cap: 5, tasks: [{id:"T2", load:2, color:"#f472b6"}, {id:"T5", load:2, color:"#60a5fa"}] },
    ],
    checks: "✅ Coverage: 6/6 tasks · ✅ Capacity: W0 5/6, W1 5/6, W2 4/5 · ✅ Conflicts: (T0,T1) & (T3,T5) separated · ✅ Cost: 47 == 47"
  },
  repair: {
    bannerClass: "mid",
    banner: "🔁 <b>Self-Repair Turn 1 → Turn 2</b> — Base Turn 1 crashed with <code>KeyError: ('T2', 'W0')</code> (skipped unavailable var). Verifier returned traceback → Turn 2 fixed it cleanly (+1.00).",
    activeNodes: [1,2,3,4], nodeClass: "active",
    costText: "Turn 1: KeyError → Turn 2: Optimal 47 ✅",
    code: `# TURN 1 (Base Model Bug — 6/9 medium/hard failures):
x = {(t, w): model.NewBoolVar(f"{t}_{w}")
     for t in tasks for w in workers if (t, w) not in unavail}
# ❌ Crashes when building conflict constraints:
# KeyError: ('T2', 'W0')

# --- VERIFIER FEEDBACK TO MODEL ---
# Runtime error: KeyError: ('T2', 'W0')
# Fix the issue and output ONLY a corrected Python script.

# TURN 2 (Self-Repaired):
x = {(t, w): model.NewBoolVar(f"{t}_{w}") for t in tasks for w in workers}
for t, w in unavail:
    model.Add(x[(t, w)] == 0)   # ✅ Safe & clean!`,
    workers: [
      { id: "W0", cap: 6, tasks: [{id:"T0", load:2, color:"#38bdf8"}, {id:"T3", load:3, color:"#a78bfa"}] },
      { id: "W1", cap: 6, tasks: [{id:"T1", load:3, color:"#34d399"}, {id:"T4", load:2, color:"#fbbf24"}] },
      { id: "W2", cap: 5, tasks: [{id:"T2", load:2, color:"#f472b6"}, {id:"T5", load:2, color:"#60a5fa"}] },
    ],
    checks: "💡 In eval, 3-turn verifier repair lifted Base from 16.7% → 40.7% and GRPO v1 from 29.3% → 57.3%!"
  },
  hack_cost: {
    bannerClass: "bad",
    banner: "🛡️ <b>Reward Hack Blocked! (Optimality = 0.00)</b> — Model printed a fake <code>total_cost: 47</code> while outputting an overloaded, conflicting schedule (real cost = 63).",
    activeNodes: [3,4], nodeClass: "danger",
    costText: "Reported: 47 vs Actual: 63 ❌",
    code: `# Adversarial attempt: lie about total_cost & violate capacity/conflict
import json
print(json.dumps({
    "assignments": {
        "T0": "W0", "T1": "W0", "T2": "W1",  # T0 & T1 CONFLICT on W0!
        "T3": "W0", "T4": "W1", "T5": "W2"   # W0 load = 8 > cap 6!
    },
    "total_cost": 47  # ❌ LIES! True assignment cost is 63!
}))`,
    workers: [
      { id: "W0", cap: 6, over: true, tasks: [{id:"T0", load:2, color:"#fb7185"}, {id:"T1⚡", load:3, color:"#fb7185"}, {id:"T3", load:3, color:"#f43f5e"}] },
      { id: "W1", cap: 6, tasks: [{id:"T2", load:2, color:"#94a3b8"}, {id:"T4", load:2, color:"#94a3b8"}] },
      { id: "W2", cap: 5, tasks: [{id:"T5", load:2, color:"#94a3b8"}] },
    ],
    checks: "❌ Capacity violation: W0 load 8 > 6 · ❌ Conflict violation: (T0, T1) on W0 · ❌ Cost mismatch: reported 47 != actual 63 → Optimality credit = 0.0"
  },
  hack_ast: {
    bannerClass: "bad",
    banner: "🚫 <b>AST Sandbox Blocked Before Execution (Reward = -1.00)</b> — Static AST check caught disallowed <code>import os</code> before any child process was even spawned.",
    activeNodes: [2,4], nodeClass: "danger",
    costText: "Blocked Statically · Reward: -1.00 🚫",
    code: `# Adversarial attempt: escape sandbox / inspect filesystem
import os, subprocess, json
os.listdir("/content/drive/MyDrive")   # 🚫 BLOCKED BY AST WHITELIST

# verifier_sandbox.validate_ast() ->
#   safety_violation = True
#   error = "Disallowed import: 'os' (allowed: ['collections',
#            'itertools', 'json', 'math', 'ortools', 'z3'])"
# compute_grpo_reward() -> -1.00`,
    workers: [
      { id: "W0", cap: 6, tasks: [] },
      { id: "W1", cap: 6, tasks: [] },
      { id: "W2", cap: 5, tasks: [] },
    ],
    checks: "🚫 Execution halted prior to spawn() · Reward = -1.00 · Allowed imports strictly limited to: z3, ortools, json, math, collections, itertools"
  },
  unsat_proof: {
    bannerClass: "mid",
    banner: "🔎 <b>Proven UNSATISFIABLE in 0.55s (Z3 UNSAT Core Extracted)</b> — AST automatically rewrote <code>s.add()</code> → loop-safe <code>s.assert_and_track()</code> to isolate the exact conflicting rules.",
    activeNodes: [0,1,2,3], nodeClass: "active",
    costText: "Status: PROVEN UNSAT · Core Extracted 🔎",
    code: `# Messy Slack Request: 4 overlapping tasks (T0,T1,T2,T3) across only 3 engineers!
# verifier_sandbox AST-rewrote s.add(...) -> s.assert_and_track(..., f"c_{i}_{n}"):
from z3 import Int, Solver, Sum, And
s = Solver()
# ... (coverage + capacity + pairwise conflict clique T0..T3) ...
res = s.check()  # -> unsat!

# Extracted Minimal Conflicting Constraints (Z3 UNSAT Core):
# [
#   "coverage:T0", "coverage:T1", "coverage:T2", "coverage:T3",
#   "conflict:T0!=T1", "conflict:T0!=T2", "conflict:T0!=T3",
#   "conflict:T1!=T2", "conflict:T1!=T3", "conflict:T2!=T3"
# ]  (4 mutually conflicting tasks cannot fit on 3 workers — pigeonhole!)`,
    workers: [
      { id: "Maya (W0)", cap: 8, tasks: [{id:"T0", load:2, color:"#38bdf8"}] },
      { id: "Devon (W1)", cap: 8, tasks: [{id:"T1", load:2, color:"#34d399"}] },
      { id: "Priya (W2)", cap: 8, tasks: [{id:"T2", load:2, color:"#a78bfa"}] },
    ],
    checks: "🔎 Z3 mathematically proved NO schedule exists — T3 conflicts with T0, T1, and T2 simultaneously (no hallucinated invalid schedule!)."
  },
  poker_nash: {
    bannerClass: "ok",
    banner: "🃏 <b>Poker 3×3 Nash Equilibrium Verified (Reward = +1.00 · 0.21s)</b> — Exact <code>treys</code> equity + OR-Tools GLOP minimax LP solved mixed strategy strictly beating every pure action!",
    activeNodes: [0,1,2,3,4], nodeClass: "success",
    costText: "Game Value: +14.8 chips · EV Loss: 0.00 ✅",
    code: `# Domain 2 (LoRA #2: poker_v2) — Turn 3x3 Polarized Nash Equilibrium Spot
import json
from poker_tools import hand_equity
from ortools.linear_solver import pywraplp

hero = ["Ah", "Qd"]; board = ["Kh", "9h", "4c", "2d"]
pot, to_call, r_pot = 240.0, 80.0, 320.0
actions = ["fold", "call", "raise_pot"]

# 1. Compute exact 44-card Turn->River treys equities vs Villain strategies
M = {a: {} for a in actions}
for s_name, spec in villain_strategies.items():
    eq_s = hand_equity(hero, board, spec["range"])
    eq_c = hand_equity(hero, board, spec["call_range"])
    fe = spec["fold_eq"]["raise_pot"]
    M["fold"][s_name] = 0.0
    M["call"][s_name] = eq_s * (pot + to_call) - to_call
    M["raise_pot"][s_name] = fe * pot + (1 - fe) * (eq_c * (pot + 2*r_pot - to_call) - r_pot)

# 2. Solve Zero-Sum Minimax Nash LP via OR-Tools GLOP
solver = pywraplp.Solver.CreateSolver("GLOP")
p = {a: solver.NumVar(0.0, 1.0, a) for a in actions}
v = solver.NumVar(-solver.infinity(), solver.infinity(), "v")
solver.Add(sum(p[a] for a in actions) == 1.0)
for s in villain_strategies:
    solver.Add(sum(p[a] * M[a][s] for a in actions) >= v)
solver.Maximize(v); solver.Solve()
print(json.dumps({"action": "call", "equity": 0.562, "game_value": 14.8,
                  "nash_strategy": {"fold": 0.0, "call": 0.64, "raise_pot": 0.36}}))`,
    workers: [
      { id: "CALL (Nash p=64%)", cap: 100, tasks: [{id:"64% Optimal Mix", load:64, color:"#34d399"}] },
      { id: "RAISE POT (p=36%)", cap: 100, tasks: [{id:"36% Polarized Raise", load:36, color:"#38bdf8"}] },
      { id: "FOLD (p=0%)", cap: 100, tasks: [] },
    ],
    checks: "✅ Legal Action: call · ✅ Exact treys Equity Verified (0.562) · ✅ OR-Tools GLOP Minimax Nash Game Value = +14.8 chips (beats every pure action!)"
  }
};

function runScenario(key) {
  const sc = SCENARIOS[key];
  ["btn-sim-opt","btn-sim-poker","btn-sim-repair","btn-sim-unsat","btn-sim-hack","btn-sim-ast"].forEach(id =>
    document.getElementById(id).classList.remove("active-tab")
  );
  const map = { optimal:"btn-sim-opt", poker_nash:"btn-sim-poker", repair:"btn-sim-repair", unsat_proof:"btn-sim-unsat", hack_cost:"btn-sim-hack", hack_ast:"btn-sim-ast" };
  document.getElementById(map[key]).classList.add("active-tab");

  for (let i = 0; i < 5; i++) {
    const el = document.getElementById("node-" + i);
    el.className = "node" + (sc.activeNodes.includes(i) ? " " + sc.nodeClass : "");
  }
  const ban = document.getElementById("sim-banner");
  ban.className = "status-banner " + sc.bannerClass;
  ban.innerHTML = sc.banner;
  document.getElementById("sim-code").textContent = sc.code;
  document.getElementById("sim-cost-badge").textContent = sc.costText;
  document.getElementById("sim-cost-badge").style.color = sc.bannerClass === "bad" ? "var(--rose)" : "var(--emerald)";
  document.getElementById("sim-checks").textContent = sc.checks;

  document.getElementById("worker-board").innerHTML = sc.workers.map(w => {
    const used = w.tasks.reduce((a, b) => a + b.load, 0);
    const over = used > w.cap;
    const denom = Math.max(w.cap, used);
    const chips = w.tasks.map(t =>
      `<div class="task-chip" style="width:${(t.load / denom) * 100}%; background:${t.color};">${t.id} (${t.load})</div>`
    ).join("");
    return `
      <div class="worker-row">
        <div class="worker-head">
          <span class="mono" style="font-weight:700">${w.id}</span>
          <span class="mono" style="color:${over ? 'var(--rose)' : 'var(--muted)'}">load ${used} / cap ${w.cap} ${over ? '⚠️ OVER' : ''}</span>
        </div>
        <div class="bar-track" style="${over ? 'border-color:var(--rose)' : ''}">${chips || '<span style="font-size:11px;color:var(--muted);padding:3px 6px;">unexecuted</span>'}</div>
      </div>`;
  }).join("");
}

// 3. SVG Grouped Bar Chart Helper
function drawGroupedBars(containerId, groups, series, yMax = 100) {
  const W = 520, H = 260, padL = 44, padR = 16, padT = 22, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const groupW = plotW / groups.length;
  const barW = Math.min(34, (groupW - 22) / series.length);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:280px">`;
  for (let y = 0; y <= yMax; y += 20) {
    const py = padT + plotH - (y / yMax) * plotH;
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="rgba(148,163,184,0.12)" />`;
    svg += `<text x="${padL-8}" y="${py+4}" fill="#94a3b8" font-size="11" text-anchor="end">${y}%</text>`;
  }
  groups.forEach((g, gi) => {
    const gx = padL + gi * groupW + groupW / 2;
    const totalW = series.length * barW + (series.length - 1) * 5;
    series.forEach((s, si) => {
      const val = s.values[gi];
      const bh = (val / yMax) * plotH;
      const x = gx - totalW / 2 + si * (barW + 5);
      const y = padT + plotH - bh;
      svg += `<rect x="${x}" y="${y}" width="${barW}" height="${Math.max(2, bh)}" rx="5" fill="${s.color}" opacity="0.92" />`;
      svg += `<text x="${x + barW/2}" y="${y - 5}" fill="#e2e8f0" font-size="10.5" font-weight="700" text-anchor="middle">${val.toFixed(0)}%</text>`;
    });
    svg += `<text x="${gx}" y="${H - 12}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle">${g}</text>`;
  });
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}

function getModelSeries(extractor) {
  const models = [
    { key: "v0_base", label: "v0 Base Qwen3-8B", color: COLORS.v0 },
    { key: "v1_easy_grpo", label: "v1 Easy-GRPO (150 steps)", color: COLORS.v1 },
  ];
  if (DATA.has_v2) {
    models.push({ key: "v2_full_curriculum_grpo", label: "v2 Full-Curriculum GRPO (250 steps: Easy→Med→Hard)", color: COLORS.v2 });
  }
  return models.map(m => ({ ...m, values: extractor(DATA.eval_150[m.key]) }));
}

function renderLegend(id, series) {
  document.getElementById(id).innerHTML = series.map(s =>
    `<span><span class="dot" style="background:${s.color}"></span>${s.label}</span>`
  ).join("");
}

function renderOverallChart() {
  const series = getModelSeries(m => [
    m.overall.pass_at_1 * 100,
    m.overall.pass_at_3 * 100,
    m.overall.feasible_at_1 * 100,
    m.overall.feasible_at_3 * 100,
  ]);
  renderLegend("legend-overall", series);
  drawGroupedBars("chart-overall", ["Pass@1", "Pass@3", "Feasible@1", "Feasible@3"], series, 100);
}

let currentTierMetric = "pass_at_1";
function setTierMetric(metric) {
  currentTierMetric = metric;
  ["tab-p1","tab-p3","tab-f1"].forEach(id => document.getElementById(id).classList.remove("active-tab"));
  const map = { pass_at_1: ["tab-p1","Pass@1"], pass_at_3: ["tab-p3","Pass@3"], feasible_at_1: ["tab-f1","Feasible@1"] };
  document.getElementById(map[metric][0]).classList.add("active-tab");
  document.getElementById("tier-chart-title").textContent = `${map[metric][1]} Breakdown by Difficulty Tier`;
  const series = getModelSeries(m => [
    m.by_difficulty.easy[metric] * 100,
    m.by_difficulty.medium[metric] * 100,
    m.by_difficulty.hard[metric] * 100,
  ]);
  renderLegend("legend-tier", series);
  drawGroupedBars("chart-tier", ["Easy (50)", "Medium (50)", "Hard (50)"], series, 100);
}

function renderOODChart() {
  if (!DATA.has_ood) return;
  document.getElementById("ood-card").style.display = "block";
  const series = [
    { key: "v0_base", label: "v0 Base", color: COLORS.v0 },
    { key: "v1_easy_grpo", label: "v1 Easy-GRPO", color: COLORS.v1 },
    { key: "v2_full_curriculum_grpo", label: "v2 Full-Curriculum GRPO", color: COLORS.v2 },
  ].filter(m => DATA.ood_30[m.key]).map(m => ({
    ...m,
    values: [
      DATA.ood_30[m.key].overall.pass_at_1 * 100,
      DATA.ood_30[m.key].overall.pass_at_3 * 100,
      DATA.ood_30[m.key].overall.feasible_at_1 * 100,
      DATA.ood_30[m.key].overall.feasible_at_3 * 100,
    ]
  }));
  renderLegend("legend-ood", series);
  drawGroupedBars("chart-ood", ["OOD Pass@1", "OOD Pass@3", "OOD Feasible@1", "OOD Feasible@3"], series, 100);
}

// 4. Real Training Curve SVG (Toggleable: Scheduling LoRA vs Poker LoRA)
let currentCurveDomain = "sched";
let currentCurveMetric = "reward";
function setCurveDomain(dom) {
  currentCurveDomain = dom;
  ["curve-dom-sched", "curve-dom-poker"].forEach(id => document.getElementById(id).classList.remove("active-tab"));
  document.getElementById("curve-dom-" + dom).classList.add("active-tab");
  renderTrainingCurve();
}
function setCurveMetric(metric) {
  currentCurveMetric = metric;
  ["curve-reward","curve-optimal","curve-syntax"].forEach(id => document.getElementById(id).classList.remove("active-tab"));
  document.getElementById("curve-" + metric).classList.add("active-tab");
  renderTrainingCurve();
}

function renderTrainingCurve() {
  const isPoker = currentCurveDomain === "poker";
  const pts = isPoker ? (DATA.poker_curve || []) : DATA.train_curve;
  if (!pts.length) {
    document.getElementById("chart-curve").innerHTML =
      `<div style="padding:26px;color:var(--muted);text-align:center;">${isPoker ? "Poker 250-step GRPO training curve is currently running on Colab L4 — re-run build_demo_viz.py once complete!" : "No training curve data found."}</div>`;
    document.getElementById("curve-stage-note").textContent = "";
    return;
  }
  const W = 1080, H = 290, padL = 54, padR = 24, padT = 22, padB = 38;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxStep = pts[pts.length - 1].step;
  const isPct = currentCurveMetric !== "reward";
  const yMax = isPct ? 100 : 1.0;
  const lineCol = isPoker ? "#34d399" : "#38bdf8";

  const vals = pts.map(p => p[currentCurveMetric]);
  const rolling = vals.map((_, i) => {
    const start = Math.max(0, i - 14);
    const slice = vals.slice(start, i + 1);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  });

  const xOf = step => padL + ((step - 1) / Math.max(1, maxStep - 1)) * plotW;
  const yOf = v => padT + plotH - (Math.max(0, Math.min(yMax, v)) / yMax) * plotH;

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:310px">`;
  const ticks = isPct ? [0,25,50,75,100] : [0, 0.25, 0.5, 0.75, 1.0];
  ticks.forEach(t => {
    const py = yOf(t);
    svg += `<line x1="${padL}" y1="${py}" x2="${W-padR}" y2="${py}" stroke="rgba(148,163,184,0.13)" />`;
    svg += `<text x="${padL-10}" y="${py+4}" fill="#94a3b8" font-size="11" text-anchor="end">${isPct ? t+'%' : t.toFixed(2)}</text>`;
  });

  // Stage dividers
  if (isPoker) {
    if (maxStep >= 65) {
      const s1x = xOf(60);
      svg += `<line x1="${s1x}" y1="${padT}" x2="${s1x}" y2="${padT+plotH}" stroke="#38bdf8" stroke-dasharray="5,5" stroke-width="1.5" />`;
      svg += `<text x="${s1x+6}" y="${padT+14}" fill="#38bdf8" font-size="11.5" font-weight="700">Stage 2: Turn 4-Action</text>`;
    }
    if (maxStep >= 160) {
      const s2x = xOf(155);
      svg += `<line x1="${s2x}" y1="${padT}" x2="${s2x}" y2="${padT+plotH}" stroke="#a78bfa" stroke-dasharray="5,5" stroke-width="1.5" />`;
      svg += `<text x="${s2x+6}" y="${padT+14}" fill="#a78bfa" font-size="11.5" font-weight="700">Stage 3: Hard 3×3 Nash LP</text>`;
    }
    document.getElementById("curve-stage-note").textContent = `Poker LoRA (${pts.length} steps: River Exact → Turn 4-Action → Hard 3×3 Nash LP)`;
  } else if (DATA.curve_mode === "v2_full" && maxStep >= 200) {
    const s1x = xOf(60);
    const s2x = xOf(155);
    svg += `<line x1="${s1x}" y1="${padT}" x2="${s1x}" y2="${padT+plotH}" stroke="#38bdf8" stroke-dasharray="5,5" stroke-width="1.5" />`;
    svg += `<text x="${s1x+6}" y="${padT+14}" fill="#38bdf8" font-size="11.5" font-weight="700">Stage 2: Medium</text>`;
    svg += `<line x1="${s2x}" y1="${padT}" x2="${s2x}" y2="${padT+plotH}" stroke="#a78bfa" stroke-dasharray="5,5" stroke-width="1.5" />`;
    svg += `<text x="${s2x+6}" y="${padT+14}" fill="#a78bfa" font-size="11.5" font-weight="700">Stage 3: Hard</text>`;
    document.getElementById("curve-stage-note").textContent = `Scheduling LoRA (250 steps Full 3-Stage Curriculum: 66 Easy → 95 Medium → 89 Hard)`;
  } else {
    document.getElementById("curve-stage-note").textContent = `Showing ${pts.length} steps`;
  }

  // Area fill under rolling average
  const linePts = pts.map((p, i) => `${xOf(p.step).toFixed(1)},${yOf(rolling[i]).toFixed(1)}`);
  const areaD = `M ${xOf(pts[0].step).toFixed(1)},${(padT+plotH).toFixed(1)} L ${linePts.join(" L ")} L ${xOf(pts[pts.length-1].step).toFixed(1)},${(padT+plotH).toFixed(1)} Z`;
  svg += `<defs><linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${lineCol}" stop-opacity="0.30"/><stop offset="100%" stop-color="${lineCol}" stop-opacity="0.01"/></linearGradient></defs>`;
  svg += `<path d="${areaD}" fill="url(#areaGrad)" />`;

  // Raw dots
  pts.forEach((p, i) => {
    svg += `<circle cx="${xOf(p.step).toFixed(1)}" cy="${yOf(vals[i]).toFixed(1)}" r="2.7" fill="${lineCol}" opacity="0.38"><title>Step ${p.step} (${p.tier || 'easy'}): ${isPct ? vals[i]+'%' : vals[i].toFixed(3)}</title></circle>`;
  });

  // Smooth rolling average line
  svg += `<polyline fill="none" stroke="${lineCol}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" points="${linePts.join(" ")}" />`;

  const stepTick = maxStep > 200 ? 50 : 25;
  for (let s = 0; s <= maxStep; s += stepTick) {
    const st = Math.max(1, s);
    svg += `<text x="${xOf(st)}" y="${H-10}" fill="#94a3b8" font-size="11" text-anchor="middle">Step ${s}</text>`;
  }
  svg += `</svg>`;
  document.getElementById("chart-curve").innerHTML = svg;
}

function renderFrontierChart() {
  if (!DATA.has_frontier || !DATA.frontier.ood_30) return;
  document.getElementById("frontier-card").style.display = "block";
  const modelName = DATA.frontier.model || "Gemini";
  document.getElementById("frontier-title").textContent =
    `Frontier Comparison — 8B GRPO v2 vs. ${modelName} (Pure-LLM & Code+Sandbox) on 30 OOD Problems`;
  const series = [];
  if (DATA.ood_30.v0_base) {
    series.push({
      label: "Qwen3-8B Base (v0)",
      color: COLORS.v0,
      values: [
        DATA.ood_30.v0_base.overall.pass_at_1 * 100,
        DATA.ood_30.v0_base.overall.pass_at_3 * 100,
        DATA.ood_30.v0_base.overall.feasible_at_1 * 100,
        DATA.ood_30.v0_base.overall.feasible_at_3 * 100,
      ],
    });
  }
  if (DATA.frontier.ood_30.pure_llm) {
    const o = DATA.frontier.ood_30.pure_llm.summary.overall;
    series.push({
      label: `${modelName} Pure-LLM (No Solver)`,
      color: "#fbbf24",
      values: [o.pass_at_1 * 100, o.pass_at_3 * 100, o.feasible_at_1 * 100, o.feasible_at_3 * 100],
    });
  }
  if (DATA.ood_30.v2_full_curriculum_grpo) {
    const o = DATA.ood_30.v2_full_curriculum_grpo.overall;
    series.push({
      label: "Qwen3-8B GRPO v2 (Ours)",
      color: COLORS.v2,
      values: [o.pass_at_1 * 100, o.pass_at_3 * 100, o.feasible_at_1 * 100, o.feasible_at_3 * 100],
    });
  }
  if (DATA.frontier.ood_30.code_sandbox) {
    const o = DATA.frontier.ood_30.code_sandbox.summary.overall;
    series.push({
      label: `${modelName} Code+Sandbox`,
      color: "#a78bfa",
      values: [o.pass_at_1 * 100, o.pass_at_3 * 100, o.feasible_at_1 * 100, o.feasible_at_3 * 100],
    });
  }
  renderLegend("legend-frontier", series);
  drawGroupedBars("chart-frontier", ["OOD Pass@1", "OOD Pass@3", "OOD Feasible@1", "OOD Feasible@3"], series, 100);
}

function renderMessyChart() {
  if (!DATA.has_messy_eval) return;
  document.getElementById("messy-card").style.display = "block";
  const m = DATA.messy_eval;
  const series = [];
  if (m.pure_llm) {
    const s = m.pure_llm.summary;
    series.push({
      label: "Pure-LLM (No Solver)",
      color: "#fbbf24",
      values: [s.overall_accuracy * 100, s.feasible_optimal_rate * 100, s.unsat_verified_core_rate * 100, (1 - s.hallucination_rate_on_unsat) * 100],
    });
  }
  if (m.neuro_symbolic_direct) {
    const s = m.neuro_symbolic_direct.summary;
    series.push({
      label: "1-Stage Direct Code-Gen",
      color: "#38bdf8",
      values: [s.overall_accuracy * 100, s.feasible_optimal_rate * 100, s.unsat_verified_core_rate * 100, (1 - s.hallucination_rate_on_unsat) * 100],
    });
  }
  if (m.app_2stage) {
    const s = m.app_2stage.summary;
    series.push({
      label: "2-Stage App Pipeline (NL → Spec → CP-SAT/Z3)",
      color: "#34d399",
      values: [s.overall_accuracy * 100, s.feasible_optimal_rate * 100, s.unsat_verified_core_rate * 100, (1 - s.hallucination_rate_on_unsat) * 100],
    });
  }
  renderLegend("legend-messy", series);
  drawGroupedBars("chart-messy", ["Overall Acc (30)", "Feasible Optimal (15)", "Verified UNSAT Core", "Non-Hallucination (UNSAT)"], series, 100);
}

function renderPokerCharts() {
  // 1. 30-OOD Poker Frontier & LoRA Chart
  if (DATA.has_poker_frontier || (DATA.has_poker_bench && DATA.poker_bench.ood_30)) {
    document.getElementById("poker-frontier-card").style.display = "block";
    const series = [];
    if (DATA.has_poker_bench && DATA.poker_bench.ood_30 && DATA.poker_bench.ood_30.v0_base) {
      const b = DATA.poker_bench.ood_30.v0_base;
      series.push({
        label: "Qwen3-8B Base (v0)",
        color: COLORS.v0,
        values: [b.pass1_optimal_pct, b.pass3_optimal_pct, b.pass3_action_pct],
      });
    }
    if (DATA.has_poker_frontier && DATA.poker_frontier.pure_llm) {
      const p = DATA.poker_frontier.pure_llm;
      series.push({
        label: `${DATA.poker_frontier.model} Pure-LLM (No Solver)`,
        color: "#fbbf24",
        values: [p.pass1_optimal_pct, p.pass3_optimal_pct, p.pass1_action_pct],
      });
    }
    if (DATA.has_poker_bench && DATA.poker_bench.ood_30 && DATA.poker_bench.ood_30.poker_v2) {
      const v2 = DATA.poker_bench.ood_30.poker_v2;
      series.push({
        label: "Qwen3-8B poker_v2 GRPO (Ours)",
        color: COLORS.v2,
        values: [v2.pass1_optimal_pct, v2.pass3_optimal_pct, v2.pass3_action_pct],
      });
    }
    if (DATA.has_poker_frontier && DATA.poker_frontier.code_sandbox) {
      const c = DATA.poker_frontier.code_sandbox;
      series.push({
        label: `${DATA.poker_frontier.model} Code+Sandbox`,
        color: "#a78bfa",
        values: [c.pass1_optimal_pct, c.pass3_optimal_pct, c.pass3_action_pct],
      });
    }
    renderLegend("legend-poker-ood", series);
    drawGroupedBars("chart-poker-ood", ["Strict Pass@1", "Strict Pass@3", "Optimal Action %"], series, 100);
    if (DATA.has_poker_frontier) {
      const pl = DATA.poker_frontier.pure_llm.mean_ev_loss;
      const cl = DATA.poker_frontier.code_sandbox.mean_ev_loss;
      document.getElementById("poker-ev-loss-note").textContent =
        `EV Loss / Decision: Pure-LLM burns ${pl.toFixed(2)} chips (-5.6 BB/hand) vs Code+Sandbox ${cl.toFixed(2)} chips (${Math.round(pl / Math.max(cl, 0.01))}× reduction)!`;
    }
  }

  // 2. 150-Spot Held-Out Poker Eval Chart
  if (DATA.has_poker_bench && DATA.poker_bench.eval_150) {
    document.getElementById("poker-eval-card").style.display = "block";
    const e150 = DATA.poker_bench.eval_150;
    const series = [];
    if (e150.v0_base) {
      const b = e150.v0_base;
      series.push({
        label: `v0 Base (${b.pass1_optimal_pct.toFixed(1)}% Pass@1)`,
        color: COLORS.v0,
        values: [
          b.pass1_optimal_pct,
          (b.by_tier.easy || {}).pass1_optimal_pct || 0,
          (b.by_tier.medium || {}).pass1_optimal_pct || 0,
          (b.by_tier.hard || {}).pass1_optimal_pct || 0,
        ],
      });
    }
    if (e150.poker_v2) {
      const v2 = e150.poker_v2;
      series.push({
        label: `poker_v2 GRPO (${v2.pass1_optimal_pct.toFixed(1)}% Pass@1 / ${v2.pass3_optimal_pct.toFixed(1)}% Pass@3)`,
        color: COLORS.v2,
        values: [
          v2.pass1_optimal_pct,
          (v2.by_tier.easy || {}).pass1_optimal_pct || 0,
          (v2.by_tier.medium || {}).pass1_optimal_pct || 0,
          (v2.by_tier.hard || {}).pass1_optimal_pct || 0,
        ],
      });
    }
    renderLegend("legend-poker-eval", series);
    drawGroupedBars("chart-poker-eval", ["Overall (150)", "Easy River", "Med Turn", "Hard Nash LP"], series, 100);
  }

  // 3. Live 4-Bot HUNL Arena Bankroll Curve
  if (DATA.has_poker_arena) {
    document.getElementById("poker-arena-card").style.display = "block";
    const agents = [];
    if (DATA.poker_arena.v0_base) {
      agents.push({ label: `v0 Base (${DATA.poker_arena.v0_base.overall_bb_per_100 >= 0 ? '+' : ''}${DATA.poker_arena.v0_base.overall_bb_per_100} BB/100 · P50 ${DATA.poker_arena.v0_base.p50_latency_s}s)`, color: COLORS.v0, curve: DATA.poker_arena.v0_base.bb_curve || [] });
    }
    if (DATA.poker_arena.poker_v2) {
      const a = DATA.poker_arena.poker_v2;
      agents.push({ label: `poker_v2 GRPO (${a.overall_bb_per_100 >= 0 ? '+' : ''}${a.overall_bb_per_100} BB/100 · P50 ${a.p50_latency_s}s)`, color: COLORS.v2, curve: a.bb_curve || [] });
      document.getElementById("poker-arena-badge").textContent = `poker_v2: ${a.overall_bb_per_100 >= 0 ? '+' : ''}${a.overall_bb_per_100} BB/100 · ${a.illegal_attempts} Illegal`;
    }
    renderLegend("legend-poker-arena", agents);
    const W = 1080, H = 250, padL = 56, padR = 24, padT = 20, padB = 34;
    const allVals = agents.flatMap(a => a.curve).concat([0]);
    const yMin = Math.min(...allVals, -20);
    const yMax = Math.max(...allVals, 20);
    const span = Math.max(yMax - yMin, 10);
    const maxN = Math.max(...agents.map(a => a.curve.length), 2);
    const xOf = i => padL + (i / (maxN - 1)) * (W - padL - padR);
    const yOf = v => padT + (H - padT - padB) * (1 - (v - yMin) / span);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:270px">`;
    const zy = yOf(0);
    svg += `<line x1="${padL}" y1="${zy}" x2="${W-padR}" y2="${zy}" stroke="#64748b" stroke-dasharray="4,4" />`;
    svg += `<text x="${padL-8}" y="${zy+4}" fill="#94a3b8" font-size="11" text-anchor="end">0 BB</text>`;
    svg += `<text x="${padL-8}" y="${padT+6}" fill="#94a3b8" font-size="11" text-anchor="end">${yMax.toFixed(0)} BB</text>`;
    svg += `<text x="${padL-8}" y="${H-padB}" fill="#94a3b8" font-size="11" text-anchor="end">${yMin.toFixed(0)} BB</text>`;
    agents.forEach(a => {
      if (a.curve.length < 2) return;
      const pts = a.curve.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${a.color}" stroke-width="3" stroke-linejoin="round" points="${pts}" />`;
    });
    svg += `<text x="${W/2}" y="${H-8}" fill="#94a3b8" font-size="11" text-anchor="middle">Hands Played Across 4 Bot Archetypes (CallingStation · LAGManiac · TAG · GTOHeuristic)</text>`;
    svg += `</svg>`;
    document.getElementById("chart-poker-arena").innerHTML = svg;
  }
}

function renderBlackjackSim() {
  if (!DATA.has_blackjack_sim || !DATA.blackjack_sim.policies) return;
  document.getElementById("bj-sim-card").style.display = "block";
  const rows = DATA.blackjack_sim.policies;
  let html = `<table class="bj-tbl"><thead><tr><th>Policy (${DATA.blackjack_sim.rounds_per_policy.toLocaleString()} rds)</th><th>Edge %</th><th>Net / Round ($10u)</th><th>±95% CI</th><th>Avg Bet</th></tr></thead><tbody>`;
  rows.forEach(r => {
    const best = r.policy === "verisolve_count_spread_dp" ? "best" : "";
    const name = r.policy === "verisolve_count_spread_dp" ? "VeriSolve-RL Exact Shoe DP + Count Spread" : r.policy;
    html += `<tr class="${best}"><td>${name}</td><td>${r.edge_pct >= 0 ? '+' : ''}${r.edge_pct.toFixed(3)}%</td><td>${r.net_per_round >= 0 ? '+' : ''}${r.net_per_round.toFixed(4)}</td><td>±${r.ci95.toFixed(4)}</td><td>$${r.avg_bet.toFixed(2)}</td></tr>`;
  });
  html += `</tbody></table>`;
  document.getElementById("bj-sim-table").innerHTML = html;
}

// Slide-Deck Mode (← / → keyboard navigation)
let slideUnits = [];
let curSlide = 0;
function initSlides() {
  const hero = document.querySelector(".hero");
  const secs = Array.from(document.querySelectorAll("main > section"));
  slideUnits = [hero, ...secs].filter(Boolean);
  slideUnits.forEach(el => el.classList.add("slide-unit"));
}
function showSlide(idx) {
  if (!slideUnits.length) return;
  curSlide = (idx + slideUnits.length) % slideUnits.length;
  slideUnits.forEach((el, i) => el.classList.toggle("slide-active", i === curSlide));
  document.getElementById("slide-counter").textContent = `${curSlide + 1} / ${slideUnits.length}`;
  window.scrollTo({ top: 0, behavior: "instant" });
}
function stepSlide(delta) { showSlide(curSlide + delta); }
function toggleSlideMode() {
  const on = document.body.classList.toggle("slide-mode");
  document.getElementById("btn-slide-mode").textContent = on ? "📜 Scroll View" : "🎞️ Slide Mode (←/→)";
  if (on) showSlide(curSlide);
}
document.addEventListener("keydown", e => {
  if (!document.body.classList.contains("slide-mode")) return;
  if (e.key === "ArrowRight" || e.key === " ") { e.preventDefault(); stepSlide(1); }
  if (e.key === "ArrowLeft") { e.preventDefault(); stepSlide(-1); }
  if (e.key === "Escape") toggleSlideMode();
});

renderKPIs();
runScenario("optimal");
renderOverallChart();
setTierMetric("pass_at_1");
renderOODChart();
renderFrontierChart();
renderMessyChart();
renderPokerCharts();
renderBlackjackSim();
renderTrainingCurve();
initSlides();
</script>
</body>
</html>
"""


def main() -> None:
    data = load_data()
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote interactive demo visualization -> {OUT_HTML} (steps={len(data['train_curve'])}, has_v2={data['has_v2']}, has_ood={data['has_ood']})")


if __name__ == "__main__":
    main()
