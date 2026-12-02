# ⚡ VeriSolve-RL — Neuro-Symbolic GRPO Agent

**Teaching an 8B LLM to solve hard optimization & strategic games with verifiable symbolic sandboxes, zero-trust anti-reward-hacking, and 3-stage curriculum GRPO RL.**

> **Core Thesis:** Pure frontier LLMs (`gemini-3.5-flash-lite`) get **`0.0%`** on hard combinatorial scheduling, hallucinate schedules on **`33.3%`** of impossible workplace rosters, and get **`0.0%`** on OOD Texas Hold'em Nash spots (burning **`55.7` chips/hand**). Replacing text guessing with an **AST-whitelisted `<1.5s` Python solver sandbox**, **independent mathematical verifiers**, and **250-step GRPO RL** lets a single local 4-bit **`Qwen/Qwen3-8B`** model crush Pure-LLM baselines at zero API cost and `0%` safety violations.

---

## 🏆 Headline Verified Benchmarks

### 1. Flagship Domain — Combinatorial Scheduling (`Qwen/Qwen3-8B` 4-bit QLoRA · Colab L4)

| Model / Pipeline | 150 Held-Out Pass@1 | 150 Held-Out Pass@3 | Hard Tier Pass@1 | 30 OOD Extra-Hard Pass@1 / Pass@3 | Latency | Safety Viol |
|---|---|---|---|---|---|---|
| `v0 Base Qwen3-8B` | `16.67%` | `40.67%` | `8.00%` | `6.67%` / `10.00%` | `17.83s` | `0.0%` |
| `v1 Easy-GRPO (150 steps)` | `29.33%` | `57.33%` | `24.00%` | `16.67%` / `36.67%` | `16.30s` | `0.0%` |
| **`v2 Full-Curriculum GRPO (250 steps)`** | **`78.00%`** (`4.7×`) | **`80.00%`** | **`80.00%`** (`10×`) | **`56.67%`** / **`60.00%`** (`8.5×`) | **`10.65s`** (`-40.3%`) | **`0.0%`** |
| `gemini-3.5-flash-lite` Pure-LLM (No Solver) | — | — | — | **`0.00%`** / `0.00%` | `3.46s` | — |
| `gemini-3.5-flash-lite` + Our AST Sandbox | — | — | — | **`96.67%`** / `96.67%` | `4.52s` | `0.0%` |

### 2. Real-World Messy English + Impossible Rosters (`30` Slack/Email Requests)

| Pipeline (`gemini-3.5-flash-lite`) | Overall Acc (30) | Feasible Optimal (15) | Verified Z3 UNSAT Cores (15) | Hallucinated Schedules on UNSAT |
|---|---|---|---|---|
| Pure-LLM (No Solver) | `33.3%` | `0.0%` (`0/15`) | `0.0%` (`0/15`) | **`33.3%`** (`5/15`) |
| 1-Stage Direct Code-Gen | `30.0%` | `13.3%` | `46.7%` | `0.0%` |
| **2-Stage App Pipeline (`app.py` + Z3 Core + CP-SAT Cheapest-Fix)** | **`86.7%`** (`26/30`) | **`93.3%`** (`14/15`) | **`80.0%`** (`12/15`) | **`0.0%`** (`0/15`) |

### 3. Generalization — Stochastic Games (Same AST Sandbox)

- **Texas Hold'em Poker (30 OOD Flop 5-Action + 4×4 Zero-Sum Nash LP):**
  - Pure-LLM (`gemini-3.5-flash-lite`): **`0.0%`** strict optimal, `20.0%` action accuracy, **`55.65` chips EV loss/hand** (`-5.6 BB`).
  - Neuro-Symbolic (`treys` + `poker_tools` + OR-Tools GLOP Nash LP): **`86.7%` Pass@3**, **`100.0%` optimal action**, **`0.19` chips EV loss** (**`291×` lower!**).
- **Exact Finite-Shoe DP Blackjack (`1.5 Million` Simulated Casino Rounds · 250k × 6 Policies · 6-Deck S17 · 3:2 BJ):**
  - `random`: `-31.35%` | `mimic_dealer`: `-5.96%` | `basic_strategy`: `-0.601%` | **`VeriSolve Exact Shoe DP + Hi-Lo Spread`: `+0.502%` player advantage (`+$0.106/rd`, `±0.116` 95% CI)**, guarded by a Kelly/Risk-of-Ruin Risk Manager & SQLite EV-Regret Skill Auditor.

---

## 🚀 One-Click Stage Demo Launcher (100% Offline-Capable)

```bash
./launch_demo.sh
```

Launches all 3 live web demos and opens the interactive keynote deck:
- **Unified 3-Tab Web App (`Smart Scheduler` · `Live Poker` · `Live Blackjack`):** `http://127.0.0.1:7860`
- **Full-Screen Live Poker Table vs. VeriSolve-RL:** `http://127.0.0.1:7865`
- **Full-Screen Exact-DP Blackjack Casino & Co-Pilot:** `http://127.0.0.1:7866`
- **Editable PowerPoint Slide Deck (9 Slides + Presenter Notes):** [VeriSolve_RL_Presentation.pptx](VeriSolve_RL_Presentation.pptx)
- **Interactive Offline HTML Deck (Slide Mode `←/→`):** [demo_presentation.html](demo_presentation.html)
- **Word-for-Word Speaker Script & Q&A Armor:** [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md)

---

## 📁 Repository Structure

```text
neuro-symbolic-agent/
├── verifier_sandbox.py          # Static AST whitelist, loop-safe Z3 assert_and_track rewriter, 1.5s spawned sandbox
├── validator.py                 # Independent anti-reward-hacking schedule verifier & GRPO reward
├── dataset_gen.py               # Procedural scheduling generator (600 train / 150 eval) + CP-SAT ground truth
├── train_grpo.py / train_grpo_v2.py  # 4-bit Qwen3-8B + Unsloth + vLLM 3-stage curriculum GRPO training
├── eval_v2_and_ood.py           # 150-eval + 30-OOD multi-turn leak-free repair benchmark
├── frontier_benchmark.py        # Gemini Pure-LLM vs Code+Sandbox 30-OOD comparison
├── messy_unsat_suite.py / eval_messy_unsat.py  # 30 Slack/email workplace requests + Z3 UNSAT core suite
├── app.py                       # Streamlined 3-tab Gradio app (Smart Scheduler + Live Poker + Live Blackjack)
├── poker_tools.py               # Isolated pure-math treys equity primitive for AST sandbox
├── poker/                       # Domain 2: TableState, EV/Nash LP validator, dataset gen, 4-bot HUNL arena, web table & Playwright bridge
├── blackjack/                   # Domain 3: Exact Finite-Shoe DP, Kelly/RoR Risk Manager, SQLite memory, 1.5M-rd simulator, web casino & Playwright bridge
├── build_slides.py              # Generates VeriSolve_RL_Presentation.pptx from real results/*.json
├── build_demo_viz.py            # Generates interactive demo_presentation.html (with Slide Mode)
├── launch_demo.sh               # 1-command offline stage launcher
└── results/                     # All verified JSON benchmarks, training curves, and v2 LoRA config
```
