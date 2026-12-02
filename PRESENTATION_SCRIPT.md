# VeriSolve-RL — 3-Minute Slide Script & Timing Sheet

> **Format (10 min total):** **3 min** for 3 slides + **5 min** live-narrated MP4 video (`VIDEO_RECORDING_GUIDE.md`) + **2 min** Q&A.  
> **Team VeriSolve-RL:** Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano  
> **Deck Files (submit separately from source ZIP):** `VeriSolve_RL_Presentation.pptx` and `VeriSolve_RL_Presentation.pdf`.

---

## Slide 1 — Title, Team & Problem (`0:00 – 0:45`, 45s)
*Speaker: **Daniel Reyes***
> "Hi everyone — we are Team VeriSolve-RL: Daniel Reyes, Joe Mota, Gerardo Sillas, and Rogelio Lozano. Our project addresses a core reliability problem in LLMs: pure text models fail silently whenever exact rules or math matter. In our own baseline benchmarks, `gemini-3.5-flash-lite` guessing in pure text scored **0%** exact optimal on 30 extra-hard schedules and 30 hard poker spots, fabricated illegal schedules **33%** of the time on impossible workplace rosters, and burned **55.7 chips per hand** in poker. VeriSolve-RL replaces text guessing with a closed-loop neuro-symbolic agent that writes, executes, and mathematically verifies its own Python solvers."

## Slide 2 — Objective, Input→Output, Hardest Challenge & Limitations (`0:45 – 1:50`, 65s)
*Speaker: **Rogelio Lozano** (or **Daniel Reyes**)*
> "Our objective is to give shift and operations managers private, zero-hallucination schedules from plain English or CSV, and prove the exact same verified-tool pattern works for stochastic strategy games. Here is the concrete input-to-output loop: a manager pastes a messy hospital nurse roster; our agent synthesizes a bespoke OR-Tools or Z3 Python script, runs it inside a 1.5-second AST-whitelisted sandbox, independently checks every rule and dollar cost, and self-repairs up to 3 turns. Feasible rosters return the exact minimum-cost schedule in under a second; impossible rosters trigger an autonomous branch to a Z3 UNSAT conflict proof plus a CP-SAT Cheapest-Fix table — with zero hallucinations.
> Our hardest technical challenge was stopping unsafe code execution, reward hacking, Z3 loop-label collisions, and RL token truncation — solved with static `ast.parse()` whitelisting (`-1.0` penalty), independent cost recomputation, counter-indexed Z3 `assert_and_track` rewriting, and code-only 1,536-token rollouts that cut truncation from 58% to 0% and 4×'d early reward.
> Three honest remaining limitations: our local 8B model reaches 56.7% Pass@1 on Extra-Hard OOD vs. 96.7% for Gemini in our sandbox; our Colab Poker GRPO run hit the 5.5-hour cap before saving weights (so Poker OOD uses Gemini + sandbox); and ambiguous Slack wording still causes 13.3% parse misses on messy English."

## Slide 3 — Contributions, Model Choices & Team Breakdown (`1:50 – 3:00`, 70s)
*Speaker: **Joe Mota** & **Gerardo Sillas***
> "Every model in our design has a specific justification. First, we trained a small local 8B model (`Qwen3-8B` 4-bit QLoRA) via 250 steps of 3-stage curriculum GRPO so sensitive hospital rosters run privately offline at zero API cost on a single 24 GB GPU — lifting 150-eval Pass@1 from **17% to 78%** (10× on Hard, -40% latency) and beating Pure-LLM Gemini on OOD (**57% vs. 0%**). Second, pairing `gemini-3.5-flash-lite` with our AST sandbox — not as a wrapper, but as a verified solver pipeline — advances OOD scheduling from **0% to 97%**, eliminates UNSAT hallucinations (**33% to 0%**), and cuts OOD Poker EV loss **291×**. Third, for Blackjack we chose exact `<1ms` finite-shoe Dynamic Programming over RL approximation, flipping **-0.60%** basic strategy to **+0.50%** simulated edge across 1.5 million rounds, wrapped in Kelly guardrails, SQLite EV-regret grading, and a click-verified Playwright agent.
> On the right we distinguish each member's specific contributions from reused open-source models and solvers, with full references and AI-assistance credits in our slide notes and README. Now let's play our 5-minute demo video."

---

*Transition directly into the 5-minute live-narrated video (`VIDEO_RECORDING_GUIDE.md`), then 2 minutes of Q&A.*
