# VeriSolve-RL — 5-Minute Demo Video Shot List & Live Narration Guide

> **Rubric Target:** **3 minutes** for the 3 slides + **5 minutes** for the MP4 video (narrated **live** by the team during playback) = **8 minutes total**, followed by **2 minutes** of Q&A.  
> **Team:** Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano  
> **Submit separately from source ZIP:** `VeriSolve_RL_Presentation.pptx`, `VeriSolve_RL_Presentation.pdf`, and `VeriSolve_RL_Demo.mp4`.

---

## Pre-Recording Checklist (2 Minutes)
1. Launch all 3 offline-capable apps in one command:
   ```bash
   ./launch_demo.sh
   ```
2. Set browser zoom to **110%–125%** so every number, rule, and table is crisp and readable on the classroom projector.
3. Open 3 clean browser tabs (hide bookmarks bar & notifications):
   - **Tab 1:** `http://127.0.0.1:7860` (`📅 Smart Scheduler`)
   - **Tab 2:** `http://127.0.0.1:7866` (Full-Screen Blackjack Casino & Co-Pilot)
   - **Tab 3:** `http://127.0.0.1:7865` (Full-Screen Live Poker Table)
4. Record screen with **QuickTime Player** (`Cmd+Shift+5` → *Record Selected Portion* or *Entire Screen*) → save as `.mp4` (if QuickTime saves `.mov`, convert with `ffmpeg -i demo.mov -c:v libx264 -crf 20 -movflags +faststart VeriSolve_RL_Demo.mp4`).
5. **Rubric rule on edits:** If you edit out setup/waiting or speed up any segment, put a clear text label on-screen (e.g., `[2x speed — actual runtime: 16.5s]`) and state the actual runtime in your live narration!

---

## Minute-by-Minute Video Shot List & Live Team Narration (`5:00` Exact)

### Segment 1 (`0:00 – 1:15`) — Meaningful Input → Verified Output (Smart Scheduler)
*Speaker: **Daniel Reyes** (or **Rogelio Lozano**)*
- **On Screen (`http://127.0.0.1:7860`, Tab 1 `📅 Smart Scheduler`):**
  1. Show the plain-English **🏥 Hospital ER / ICU Nurse Roster** input box (4 nurses, 6 shifts, capacities, unavailability, hourly costs).
  2. Click **`🚀 Solve & Verify`** (actual runtime: `<1s`).
  3. Scroll smoothly over the verified minimum-cost shift roster, load bars, and the generated Python CP-SAT solver code + independent verifier green check.
- **Live Narration:**
  > "We start on our unified 3-tab app running locally with zero external API required for presets. Here is a realistic Hospital ER nurse roster in plain English. When we click Solve & Verify, the agent synthesizes a custom Python OR-Tools script, executes it inside our 1.5-second AST-whitelisted sandbox, and independently checks coverage, capacities, conflicts, and exact cost in under one second."

---

### Segment 2 (`1:15 – 2:30`) — Model-Directed Decision + Handling Failure / Limitation (UNSAT Proof & Cheapest-Fix + Security Gate)
*Speaker: **Daniel Reyes***
- **On Screen (`http://127.0.0.1:7860`, Tab 1 `📅 Smart Scheduler`):**
  1. Switch preset dropdown to **`🚨 Impossible Roster (UNSAT Conflict Proof Demo)`** → click **`🚀 Solve & Verify`**.
  2. Pause clearly on the **Z3 UNSAT Core** (exact clashing 8AM shifts across only 3 nurses) AND the **CP-SAT Counterfactual Cheapest-Fix Table** ranking the 4 lowest-cost real-world fixes.
  3. Expand **`🔒 Security & Verification Lab`** (or show `python3 test_suite.py` in terminal for 10s) to show an unsafe code injection (`import os`) getting blocked by the static AST gate with `-1.0` reward before spawning.
- **Live Narration:**
  > "Now watch an autonomous model-directed decision when the input is physically impossible. Pure LLMs hallucinate fake rosters 33% of the time here. Instead, our agent detects infeasibility, automatically rewrites Z3 constraints into loop-safe `assert_and_track` proofs to pinpoint the exact 4 clashing shifts, and branches to a counterfactual CP-SAT solver that ranks the cheapest real-world fixes — staggering one shift vs. adding overtime vs. calling a float nurse. And if a model ever outputs unsafe code like `import os`, our static AST gate blocks it before a process even spawns."

---

### Segment 3 (`2:30 – 3:35`) — Generalization #1: Texas Hold'em Poker (`291×` EV-Loss Drop)
*Speaker: **Gerardo Sillas***
- **On Screen (`http://127.0.0.1:7865` Full-Screen Live Poker Table):**
  1. Click **Deal / Play 1–2 hands** against the VeriSolve-RL AI bot (`verisolve`).
  2. Point out the live `treys` equity calculation, OR-Tools GLOP Nash LP mixed-strategy / EV decision (`~230ms` per decision), and exact chip accounting.
  3. *(Optional 10s cut)* Briefly flash the 30-OOD Poker comparison table in `demo_presentation.html` (`Pure-LLM 55.65 chips/hand loss → Sandbox 0.19 chips/hand, 291× reduction, 56.7% → 86.7% Pass@3 via self-repair`).
- **Live Narration:**
  > "To prove this neuro-symbolic sandbox generalizes beyond scheduling, we plugged an isolated `treys` equity helper and OR-Tools GLOP Nash LP solver into the exact same AST sandbox for Texas Hold'em. Here on our live heads-up table, the agent computes exact equity and Nash EV in ~230 milliseconds per decision. On 30 unseen out-of-distribution flop and 4×4 Nash spots, autonomous self-repair lifted Gemini+Sandbox from 56.7% to 86.7% strict optimal, hit 100% optimal moves, and cut EV loss 291× — from 55.65 down to 0.19 chips per hand."

---

### Segment 4 (`3:35 – 4:35`) — Generalization #2: Exact-DP Casino Blackjack + Risk & Memory Agent
*Speaker: **Joe Mota***
- **On Screen (`http://127.0.0.1:7866` Full-Screen Blackjack Casino & Co-Pilot):**
  1. Click **`🃏 Deal Hand`** — highlight the `<1ms` exact finite-shoe DP EV bars (Hit / Stand / Double / Surrender), live Hi-Lo True Count, and Kelly-clamped bet recommendation.
  2. Deliberately make 1 suboptimal click OR click **`⚡ AI Auto-Play 25 Hands`** to show the live SQLite EV-regret Skill Grade (`A+`), Close-Call detector, and Stop-Loss/Stop-Win guardrails updating live.
  3. Briefly expand **`📊 Show 1.5M-Round Statistical Benchmark`** (`-0.60%` basic strategy → **`+0.50%`** simulated edge over 1.5M rounds, actual sim runtime `16.5s`).
- **Live Narration:**
  > "For Blackjack, we deliberately chose exact memoized finite-shoe Dynamic Programming over RL approximation — because given remaining shoe counts, DP computes the provably exact EV in 0.2 milliseconds. Building on our `tablesense-blackjack-agent` architecture, every decision is tracked in SQLite for EV-regret skill grading and guarded by Kelly sizing and stop-loss limits. Across 1.5 million simulated 6-deck rounds — which runs in 16.5 seconds locally — our count-spread DP flips standard basic strategy from -0.60% to +0.50% simulated edge, and our click-verified Playwright browser driver achieves 100% optimal play."

---

### Segment 5 (`4:35 – 5:00`) — Measured Summary & Honest Limitations
*Speaker: **Rogelio Lozano** (or **Daniel Reyes**)*
- **On Screen (Terminal running `python3 test_suite.py` in <3s, or `demo_presentation.html` summary cards):**
  1. Show `python3 test_suite.py` printing **`ALL 5 VERIFICATION CHECKS PASSED`** in real time (`~2.5s`).
- **Live Narration:**
  > "To recap our measured results: 250 steps of curriculum GRPO lifted our private local 8B model from 16.7% to 78.0% on 150 unseen schedules and 56.7% on harder OOD schedules (vs. 0% for Pure-LLM Gemini), while our sandbox lifted Gemini to 96.7% with zero UNSAT hallucinations. We also openly document our remaining limits: the local 8B model still trails frontier+sandbox on the hardest OOD grids, our Colab Poker RL run hit the 5.5-hour session cap before saving weights, and ambiguous Slack English causes 13% parse misses. All 5 verification checks pass offline in under 3 seconds. Thank you — we're ready for questions!"

---

## 2-Minute Q&A Prep (Split by Teammate)
- **Daniel Reyes:** AST security gate, independent anti-hacking validator (`R = 0.2·syntax + 0.5·rules + 0.3·opt`), 3-stage curriculum GRPO on L4, `58% → 0%` truncation fix, Z3 loop-safe AST rewriting.
- **Joe Mota:** Why Exact Finite-Shoe DP beats RL in Blackjack, Kelly/Risk-of-Ruin guardrails, SQLite EV-regret grading, click-verified Playwright browser agent.
- **Gerardo Sillas:** Isolated `poker_tools.hand_equity` fix (`KeyError: 8` → `100%` syntax), OR-Tools GLOP 4×4 Nash LP, HUNL 4-bot Arena chip conservation, honest Poker RL Colab timeout status.
- **Rogelio Lozano:** Unified 3-tab Gradio design, offline reproducibility (`test_suite.py`, `./launch_demo.sh`), model choices & local vs. cloud tradeoffs.
