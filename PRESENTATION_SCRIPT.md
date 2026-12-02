# VeriSolve-RL — Class Presentation Script & Stage Checklist (7–8 Min)

> **Deck (9 slides):** [VeriSolve_RL_Presentation.pptx](VeriSolve_RL_Presentation.pptx) — 1-click download while apps are running: `http://127.0.0.1:7866/download/VeriSolve_RL_Presentation.pptx` (import into `https://slides.new`, full Presenter Notes embedded on every slide).
> **Interactive Backup Deck:** [demo_presentation.html](demo_presentation.html) (works 100% offline, press `←` / `→` in Slide Mode).
> **Live Apps (1 command before class):** `./launch_demo.sh`

---

## Pre-Flight Stage Checklist (2 Minutes Before Presenting)

1. Run one command in terminal:
   ```bash
   ./launch_demo.sh
   ```
2. Confirm these tabs are pre-loaded in Chrome/Safari:
   - **Tab A:** `http://127.0.0.1:7860` → **Tab 1 (`📅 Smart Scheduler`)**
   - **Tab B:** `http://127.0.0.1:7866` → **Full-Screen Blackjack Casino** *(or `http://127.0.0.1:7865` for Poker)*
   - **Tab C:** `VeriSolve_RL_Presentation.pptx` (in Google Slides Presenter View)
3. Everything runs **100% offline** (no classroom Wi-Fi risk).

---

## Word-for-Word Run-of-Show (Synced 1-to-1 with the 9-Slide Deck)

### Slide 1 — Title & Hook `(0:00 – 0:25)`
> "Hi everyone — my project is **VeriSolve-RL**. The core idea is simple: LLMs are strong at reading English and writing code, but weak at exact math. Instead of a chatbot that guesses answers in text, I built a closed-loop neuro-symbolic agent that writes custom Python solvers, executes them in a safe 1.5-second sandbox, self-repairs from verifier feedback, and learns online via reinforcement learning."

### Slide 2 — The Problem `(0:25 – 1:00)`
> "Before building the agent, I measured how badly pure text reasoning fails using `gemini-3.5-flash-lite` with no tools:
> - On **30 extra-hard scheduling problems** and **30 hard poker spots**, it scored literally **0% exact optimal**.
> - On **15 impossible workplace rosters**, it fabricated illegal schedules **33% of the time** instead of catching the clash.
> - On **30 hard poker spots**, it burned **55.7 chips per decision** and got **0%** on 4×4 Nash equilibria."

### Slide 3 — What Makes This Agentic AI? `(1:00 – 1:50)`
> "A natural question for an Agentic AI class is: what makes this genuinely *agentic* instead of a single-shot chatbot? Three things:
> 1. **Dynamic tool synthesis:** Rather than calling one fixed API, the agent writes bespoke OR-Tools, Z3, or Nash LP code from scratch for each unseen problem.
> 2. **Closed-loop self-repair & branching:** It runs its script, reads real tracebacks or constraint violations, repairs its own code (up to 3 turns), and autonomously branches to a Z3 conflict proof when no valid schedule exists.
> 3. **Online RL & stateful action:** It learned directly from 2,000 live sandbox episodes via GRPO, and in games it acts inside a browser with Kelly risk guardrails and SQLite memory."

### Slide 4 — How We Built It: Safe Sandbox & Anti-Cheating Verifier `(1:50 – 2:35)`
> "Running untrusted AI-generated Python creates two risks: security breaches and reward hacking. We solve both in three layers:
> 1. **Static AST Gate:** `ast.parse()` whitelists `ortools`, `z3`, `math`, `json`, `treys`, and `poker_tools` and blocks `os`, `subprocess`, `open`, `eval`, dunders, and all grader files with a `-1.0` penalty before spawning.
> 2. **Process Isolation:** Clean code runs in a fresh `multiprocessing.spawn` child with stripped builtins and a hard `1.5s` kill switch.
> 3. **Independent Grader:** We never trust the model's printed `total_cost` or EV — we recompute every constraint and true cost from scratch. Lying about cost earns `0.0` optimality credit in our shaped reward: `R = 0.2·syntax + 0.5·constraints + 0.3·optimality`."

### Slide 5 — How We Built It: 250-Step Curriculum GRPO RL `(2:35 – 3:20)`
> "This is the real 250-step training curve on a single 24 GB Colab L4 GPU using 4-bit QLoRA (`Qwen/Qwen3-8B` with Unsloth + vLLM). Each step generates 8 candidate scripts and grades them concurrently in ~1.1 seconds.
> We ramp across 3 stages — Easy, Medium + 6% Easy replay, and Hard + 6% Medium replay — lifting 25-step mean reward from **+0.315 → +0.702** with **0 safety violations** in the final 75 steps.
> One real debugging win: in our first dry run, verbose prose clipped **58%** of completions at 1,024 tokens. Enforcing code-only output + 1,536 tokens dropped truncation to **0%** and **4×'d** early reward."

### Slide 6 — Results: 150 Unseen Schedules + 30 Extra-Hard OOD `(3:20 – 4:10)`
> "On 150 held-out schedules (left), Base Qwen3-8B got **16.7%** Pass@1 — **0%** on Medium and **8%** on Hard. Easy-only RL reached **29.3%**, and full 3-stage curriculum GRPO hit **78.0% Pass@1** (**4.7× Base**, **10× on Hard**, **-40% latency**, **0% safety violations**).
> On 30 extra-hard OOD schedules larger than training (right), pure-text Gemini got **0%**, our local 8B RL model hit **57%** (**60%** with repair, **8.5× Base**), and plugging Gemini into our exact same sandbox lifted it from **0% → 97%**."

### Slide 7 + Live Demo #1 — Messy Workplace English & Autonomous Failure Recovery `(4:10 – 5:35)`
> "Real managers paste messy Slack messages, and half the time the schedule is physically impossible. On 30 workplace requests, Pure AI got **0%** on feasible rosters and fabricated fake rosters **33%** of the time. Our 2-stage agent hits **93% feasible optimal**, mathematically proves **80%** of impossible ones with a loop-safe Z3 AST rewriter (`s.add()` → `assert_and_track()`), and runs counterfactual CP-SAT to rank the 4 cheapest real-world fixes — with **0% hallucinations**."
>
> **[SWITCH TO `http://127.0.0.1:7860` → Tab 1 `📅 Smart Scheduler`]:**
> 1. Click **🚀 Solve & Verify** on **🏥 Hospital ER / ICU Nurse Roster** → show `<1s` verified minimum-cost roster.
> 2. Switch dropdown to **🚨 Impossible Roster (UNSAT Conflict Proof Demo)** → click **🚀 Solve & Verify**.
> 3. Show the **Z3 UNSAT Core** and the **Cheapest-Fix Table**.

### Slide 8 + Live Demo #2 — Generalization to Poker & Blackjack `(5:35 – 6:55)`
> "To show this pattern generalizes beyond scheduling — and being completely transparent about which math tool each domain uses:
> - **Texas Hold'em Poker (`Gemini 3.5 Flash-Lite + Our AST Sandbox`, 30 OOD spots):** Plugging isolated `poker_tools` (`treys`) + OR-Tools GLOP 4×4 Nash LP into our sandbox enabled autonomous self-repair (**56.7% → 86.7%** strict optimal, **100%** optimal moves) and cut EV loss **291×** (`55.65 → 0.19` chips/hand).
> - **Casino Blackjack (`Exact Finite-Shoe DP + Browser Agent`, 1.5M simulated rounds):** Instead of forcing RL where exact math exists, memoized finite-shoe DP (`<1ms`) + Hi-Lo count spread flips **-0.60%** basic strategy to **+0.50%** simulated edge — wrapped in Kelly stop-loss/stop-win guardrails, SQLite EV-regret grading (`A+..D`), and a click-verified Playwright browser agent."
>
> **[SWITCH TO `http://127.0.0.1:7866` (Blackjack) *or* `http://127.0.0.1:7865` (Poker)]:**
> 1. Click **🃏 Deal Hand** and ask a classmate: *"Hit, Stand, or Double?"*
> 2. Show the `<1ms` exact-shoe EV bars, True Count, and live Skill Grade.

### Slide 9 — Takeaways & Questions `(6:55 – 7:30)`
> "Three takeaways: (1) Writing and verifying code beats pure text guessing; (2) Closed-loop tool synthesis, self-repair, UNSAT branching, and risk/memory control turn an LLM into a real agent; and (3) Pair each domain with the right math — GRPO RL for novel scheduling programs, Nash LP for poker, and exact DP for blackjack. Thank you — happy to take questions!"

---

## Q&A Armor (7 Likely Professor / Classmate Questions)

1. **"How do you prevent the RL model from reward hacking or cheating?"**
   - Two layers: (a) Static AST whitelist blocks `os`, `subprocess`, `open`, `eval`, dunders, and all validator modules (`-1.0` reward before spawning); (b) Independent ground-truth grading recomputes every constraint and exact cost/EV from the returned assignments — lying about `total_cost` gets `0.0` optimality credit.
2. **"Why train a local 8B model with GRPO instead of just using Gemini/GPT?"**
   - Privacy and zero API cost for sensitive rosters (hospital/enterprise data never leaves local GPU), and GRPO teaches an 8B model to beat Pure-LLM Gemini (`57%` vs `0%` on OOD) while running `-40%` faster than Base because it nails valid CP-SAT code on Turn 1.
3. **"Did you also train GRPO RL on Poker, or was that Gemini + Sandbox?"**
   - The `291×` EV-loss benchmark on 30 OOD Poker spots is **Gemini 3.5 Flash-Lite + our AST Sandbox** (labeled transparently on Slide 8). We also started a `Qwen3-8B` Poker GRPO run on Colab L4 — after isolating `poker_tools.hand_equity` to fix `treys` API crashes, Turn optimality jumped `0% → 100%` by step 138 before hitting Colab's 5.5-hour session timeout.
4. **"Why does Blackjack use Exact Dynamic Programming instead of RL?"**
   - Use the right tool for the domain: given the remaining 6-deck shoe composition, memoized finite-shoe DP computes the **provably exact** EV in `<1 ms` with zero approximation error. RL shines where the agent must synthesize novel constraint/LP programs for unseen problem structures.
5. **"What broke during development and how did you debug it?"**
   - Three real bugs: (1) `58%` completion truncation in Scheduling dry run → code-only prompt + 1,536 tokens (`4×` early reward); (2) Z3 `assert_and_track` label collisions inside Python `for` loops → upgraded AST rewriter with runtime loop counters; (3) `Qwen3-8B` hitting `KeyError: 8` on raw `treys` bitmasks → isolated pure-math `poker_tools.hand_equity` (`12% → 100%` syntax OK).
6. **"How do you guarantee generated solver scripts don't hang forever?"**
   - Every script executes inside a fresh spawned `multiprocessing.Process` with a strict `1.5s` wall-clock timeout followed by `terminate()` / `kill()`.
7. **"Can your game agents actually operate a real browser?"**
   - Yes — both `poker/web_bridge.py` and `blackjack/web_bridge.py` use Playwright DOM perception (face-up cards only), `0.8s` click pacing, and post-click screen-change verification (tested at 100% optimal across 20 live Blackjack hands).
