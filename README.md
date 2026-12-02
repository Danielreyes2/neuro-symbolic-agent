# VeriSolve-RL — Neuro-Symbolic Verification Agents

**Team:** VeriSolve-RL  
**Members:** Daniel Reyes, Joe Mota, Gerardo Sillas, Rogelio Lozano  
**Repository:** https://github.com/Danielreyes2/neuro-symbolic-agent

VeriSolve-RL is a closed-loop neuro-symbolic agentic system that teaches LLMs to **write, execute, and independently verify Python solver code** rather than guessing exact math in plain text. Built on one shared **AST-whitelisted `<1.5s` Python sandbox** and **anti-reward-hacking mathematical verifiers**, the agent autonomously synthesizes custom solvers, self-repairs from execution feedback (up to 3 turns), branches to formal conflict proofs on impossible inputs, and generalizes across **Combinatorial Scheduling**, **Imperfect-Information Poker**, and **Casino Blackjack**.

---

## Quick Map: What Is What

| Category | File / Folder | What It Is |
|---|---|---|
| **Team Submission & Video Guide** | [SUBMISSION_AND_VIDEO_CHECKLIST.md](SUBMISSION_AND_VIDEO_CHECKLIST.md) | **Start here for teammates:** Blackboard upload list, 5-min video rules/shot list, speaker split & `.mp4` export |
| **Presentation Slides (Editable)** | [VeriSolve_RL_Presentation.pptx](VeriSolve_RL_Presentation.pptx) | Final **3-slide** rubric presentation (`<= 3 min`) with speaking script, references & AI credits in slide notes |
| **Presentation Slides (PDF)** | [VeriSolve_RL_Presentation.pdf](VeriSolve_RL_Presentation.pdf) | Pixel-matching PDF export of the 3-slide deck |
| **Slide & Video Scripts** | [PRESENTATION_SCRIPT.md](PRESENTATION_SCRIPT.md) · [VIDEO_RECORDING_GUIDE.md](VIDEO_RECORDING_GUIDE.md) | 3-minute slide speaking script + minute-by-minute 5-minute demo video shot list & live narration guide |
| **1-Command Live Demo Launcher** | [launch_demo.sh](launch_demo.sh) | Starts all 3 offline-capable web apps (`:7860`, `:7865`, `:7866`) |
| **Unified 3-Tab Web App** | [app.py](app.py) | Main Gradio demo (`Smart Scheduler` + `Live Poker` + `Live Blackjack`) at `http://127.0.0.1:7860` |
| **1-Command Verification Tests** | [test_suite.py](test_suite.py) | Runs 5 offline checks across AST security, Z3 UNSAT rewriter, CP-SAT/anti-hacking, Poker equity & Blackjack DP (`<3s`) |
| **Core Neuro-Symbolic Sandbox** | [verifier_sandbox.py](verifier_sandbox.py) · [validator.py](validator.py) | Static `ast.parse()` whitelist, loop-safe Z3 `assert_and_track` rewriter, `1.5s` spawned isolation & independent grader |
| **Scheduling GRPO RL & Evals** | [train_grpo_v2.py](train_grpo_v2.py) · [eval_v2_and_ood.py](eval_v2_and_ood.py) · [dataset_gen.py](dataset_gen.py) | 250-step 3-stage curriculum GRPO (`Qwen/Qwen3-8B` QLoRA on Colab L4) + 150-eval & 30-OOD repair benchmarks |
| **Messy English & Frontier Evals** | [messy_unsat_suite.py](messy_unsat_suite.py) · [eval_messy_unsat.py](eval_messy_unsat.py) · [frontier_benchmark.py](frontier_benchmark.py) | 30 Slack/email workplace requests (feasible + impossible UNSAT) & Gemini Pure-LLM vs. Sandbox comparison |
| **Domain 2: Texas Hold'em Poker** | [poker/](poker/) · [poker_tools.py](poker_tools.py) | Isolated `treys` equity helper, OR-Tools GLOP 4×4 Nash LP, 4-bot HUNL Arena, live web table (`:7865`) & Playwright bridge |
| **Domain 3: Casino Blackjack** | [blackjack/](blackjack/) | `<1ms` Exact Finite-Shoe DP, Kelly/Risk-of-Ruin guardrails, SQLite EV-regret memory, 1.5M-round simulator, live casino (`:7866`) & Playwright bridge |
| **Benchmark Evidence & Logs** | [results/](results/) · [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) | Raw JSON/JSONL evaluation outputs, 250-step GRPO training curve & full quantitative report |
| **Slide / Visual Generators** | [build_slides.py](build_slides.py) · [build_demo_viz.py](build_demo_viz.py) · [demo_presentation.html](demo_presentation.html) | Rebuilds `.pptx` + `.pdf` directly from `results/*.json`, plus offline interactive HTML dashboard |
| **Environment Dependencies** | [requirements.txt](requirements.txt) · [requirements-rl.txt](requirements-rl.txt) | Local demo/test deps (no GPU required) vs. Colab L4 GRPO RL training deps |

---

## 1. Model Choices & Architectural Justification

Our system combines three deliberate computational roles — each chosen for a concrete user and mathematical need rather than wrapping a frontier API:

| Role | Model / Engine | Why We Chose It | Measured Tradeoff / Advance |
|---|---|---|---|
| **Flagship Local Agent (Scheduling RL)** | `Qwen/Qwen3-8B` (4-bit QLoRA, 250-step 3-stage GRPO) | **Privacy & offline operation:** hospital/workplace rosters contain sensitive employee data that must stay local with zero per-call API cost and train on 1× 24 GB GPU. | Lifts 150-eval Pass@1 from `16.67% → 78.00%` (`4.7×`), Hard `10×`, latency `-40.3%`, `0%` safety viol. Tradeoff: `56.67%` Pass@1 (`60.0%` Pass@3) on 30 Extra-Hard OOD vs `96.67%` with a frontier backbone in our sandbox. |
| **Frontier Backbone + Neuro-Symbolic Pipeline** | `gemini-3.5-flash-lite` + Our AST Sandbox & 2-Stage UNSAT Pipeline | **Not a wrapper:** Pure-LLM frontier baselines score `0.0%` on OOD scheduling & poker and hallucinate `33.3%` on impossible rosters. Pairing Gemini with our AST sandbox, loop-safe Z3 UNSAT rewriter, and isolated `poker_tools` advances task performance dramatically. | OOD Scheduling: **`0.0% → 96.67%`**. Messy English + UNSAT: **`0.0% → 93.3%`** feasible optimal, **`0% → 80.0%`** verified Z3 cores, **`33.3% → 0.0%`** hallucinations. OOD Poker (30 spots): **`291×` lower EV loss** (`55.65 → 0.19` chips/hand, `100%` optimal actions). |
| **Exact Stochastic Math Agent (Blackjack)** | Exact Memoized Finite-Shoe DP (`<1ms`) + Risk Manager + SQLite Memory | **Right tool for the domain:** Given remaining shoe counts, finite-shoe DP computes *provably exact* EV with zero RL approximation error, wrapped in Kelly/Risk-of-Ruin guardrails and a click-verified Playwright browser driver. | Across **1.5M simulated rounds** (`250k × 6` policies), flips `-0.601%` basic strategy to **`+0.502%` simulated edge** (`+$0.106/rd ± $0.116` 95% CI); `100%` optimal over 20 live Playwright hands. |

### Honest Limitations
1. **Local 8B OOD Ceiling:** On 30 Extra-Hard schedules strictly larger than training (`6–7` workers, `14–16` tasks), our local 8B GRPO model achieves `56.7%` Pass@1 (`60.0%` Pass@3), still trailing `96.7%` from Gemini inside the same sandbox.
2. **Poker GRPO Session Cap:** Our `Qwen3-8B` Poker GRPO run on Colab L4 reached `100%` syntax OK and `100%` Medium Turn optimality by Step 138 after introducing isolated `poker_tools.hand_equity`, but hit Colab's ~5.5-hour session timeout before saving final Poker LoRA weights. Therefore, the `291×` EV-loss benchmark on 30 OOD Poker spots is transparently reported using `gemini-3.5-flash-lite` + our AST sandbox.
3. **Ambiguous Natural Language Extraction:** On 30 messy workplace Slack/email requests, the 2-stage pipeline achieves `86.7%` overall (`93.3%` feasible optimal, `80.0%` verified Z3 UNSAT cores, `0%` hallucinations); the remaining `13.3%` stems from ambiguous human phrasing during JSON rule extraction.

---

## 2. Verified Benchmark Evidence (All Raw Logs Included in `results/`)

### Domain 1A — Scheduling: 150 Held-Out & 30 Extra-Hard OOD (`results/neuro_symbolic_v2_and_ood_results.json`, `results/frontier_gemini_results.json`)

| Model / Pipeline | 150 Eval Pass@1 | 150 Eval Pass@3 | Hard Pass@1 | 30 OOD Pass@1 / Pass@3 | Latency | Safety Viol |
|---|---|---|---|---|---|---|
| `v0 Base Qwen3-8B` | `16.67%` | `40.67%` | `8.00%` | `6.67%` / `10.00%` | `17.83s` | `0.0%` |
| `v1 Easy-GRPO (150 steps)` | `29.33%` | `57.33%` | `24.00%` | `16.67%` / `36.67%` | `16.30s` | `0.0%` |
| **`v2 Full-Curriculum GRPO (250 steps)`** | **`78.00%`** (`4.7×`) | **`80.00%`** | **`80.00%`** (`10×`) | **`56.67%` / `60.00%`** (`8.5×`) | **`10.65s`** (`-40.3%`) | **`0.0%`** |
| `gemini-3.5-flash-lite` Pure-LLM | — | — | — | `0.00%` / `0.00%` | `3.46s` | — |
| `gemini-3.5-flash-lite` + Our AST Sandbox | — | — | — | **`96.67%`** / `96.67%` | `4.52s` | `0.0%` |

### Domain 1B — Messy Real-World English + Impossible Rosters (`results/messy_unsat_eval_results.json`)

| Pipeline (`gemini-3.5-flash-lite`, 30 Slack/Email Requests) | Overall (30) | Feasible Optimal (15) | Verified Z3 UNSAT Cores (15) | Hallucinated Rosters on UNSAT |
|---|---|---|---|---|
| Pure-LLM (No Solver) | `33.3%` | `0.0%` (`0/15`) | `0.0%` (`0/15`) | `33.3%` (`5/15`) |
| 1-Stage Direct Code-Gen | `30.0%` | `13.3%` | `46.7%` | `0.0%` |
| **2-Stage App Pipeline (`app.py` + Z3 Core + CP-SAT Cheapest-Fix)** | **`86.7%`** (`26/30`) | **`93.3%`** (`14/15`) | **`80.0%`** (`12/15`) | **`0.0%`** (`0/15`) |

### Domain 2 — Texas Hold'em Poker (`results/poker_frontier_results.json`, 30 OOD Flop + 4×4 Nash LP)
- **Pure-LLM (`gemini-3.5-flash-lite`):** `0.0%` strict optimal, `20.0%` action accuracy (`0%` on 4×4 Nash), **`55.65` chips EV loss/hand**.
- **Gemini + Our AST Sandbox (`poker_tools` + OR-Tools GLOP):** `56.67%` Pass@1 → **`86.67%` Pass@3** (autonomous self-repair), **`100.0%` optimal action**, **`0.19` chips EV loss/hand (`291.4×` reduction)**.

### Domain 3 — Casino Blackjack (`results/blackjack_sim_results.json`, 1.5M Rounds · 250k × 6 Policies)
- `random`: `-31.35%` | `always_stand`: `-16.02%` | `mimic_dealer`: `-5.96%` | `basic_strategy`: `-0.601%` | `basic_plus_i18`: `-0.477%` | **`verisolve_count_spread_dp`: `+0.502%`** (`+$0.1057/rd ± $0.1157` 95% CI, `16.51s` runtime).

---

## 3. Documented Environment & Setup Instructions

### Tested Hardware & Software Environment
- **Local Demo, Verification & Evaluation:** macOS (Apple Silicon) with Python `3.11` (compatible with any Python `3.10+` on macOS, Linux, or Windows; no GPU required for local demos, tests, Poker/Blackjack engines, or slide builds).
- **GRPO RL Training:** Google Colab Pro with 1× **NVIDIA L4 (24 GB VRAM)**, CUDA 12.x, Python 3.11, Unsloth + co-located vLLM (`52%` VRAM utilization).

### Local Installation (No GPU Required)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

*(Optional for browser automation demos: `playwright install chromium`)*

### Quick Verification (Runs Offline in <3 Seconds)

```bash
python3 test_suite.py
```

Verifies all 5 core components: (1) Static AST security gate, (2) loop-safe Z3 `assert_and_track` rewriter, (3) sandboxed OR-Tools solve + timeout kill-switch + anti-reward-hacking validator, (4) isolated `poker_tools.hand_equity`, and (5) Exact-Shoe DP Blackjack + Kelly Risk Manager + SQLite memory.

### Running the Live Interactive Demos (100% Offline-Capable)

```bash
./launch_demo.sh
```

Or launch individual apps directly:
- **Unified 3-Tab Web App (`Smart Scheduler` · `Live Poker` · `Live Blackjack`):** `python3 app.py` → `http://127.0.0.1:7860`
- **Full-Screen Live Poker Table:** `python3 poker/web_table_server.py --port 7865 --opponent verisolve` → `http://127.0.0.1:7865`
- **Full-Screen Blackjack Casino & Co-Pilot:** `python3 blackjack/web_blackjack_server.py --port 7866` → `http://127.0.0.1:7866`

---

## 4. Obtaining Required Models & Services (No Weights Bundled)

No model checkpoints or `.safetensors` weights are bundled in this source archive.

1. **Base Small Model (`Qwen/Qwen3-8B`):** Downloaded automatically from Hugging Face (`https://huggingface.co/Qwen/Qwen3-8B`) when running `train_grpo_v2.py` or `eval_v2_and_ood.py` on a CUDA GPU (`pip install -r requirements-rl.txt`). Our LoRA training configuration is recorded in `results/v2_lora_adapter_config.json`.
2. **Optional Frontier Model (`gemini-3.5-flash-lite`):** Only needed if you want live plain-English parsing of custom Slack messages or to re-run the Gemini API benchmarks. Set an environment variable (never commit `.env`):
   ```bash
   export GEMINI_API_KEY="your-google-ai-studio-key"
   ```
   All built-in industry presets (Hospital ER, Impossible UNSAT Roster, Startup Sprint, Retail Shifts), CSV uploads, Live Poker, and Live Blackjack run **100% offline with zero API key**.

---

## 5. Reproducing Results

| Result | Command | Evidence Output |
|---|---|---|
| Core 3-Domain Verification Tests | `python3 test_suite.py` | Console `[PASS] 1/5 .. 5/5` |
| Poker Suite (AST, Validator, Nash LP, 20-Hand Arena, Bridge) | `python3 poker/test_poker_suite.py` | Console `[1/5] .. [5/5]` |
| Blackjack 1.5M-Round Statistical Benchmark (~16.5s) | `python3 blackjack/simulator.py --rounds 250000` | `results/blackjack_sim_results.json` |
| Blackjack Live Browser Agent (20 Click-Verified Hands) | `python3 blackjack/web_bridge.py --mode http --hands 20` | Console audit (`100%` optimal, Grade `A+`) |
| Scheduling Dataset Generation (600 Train / 150 Eval) | `python3 dataset_gen.py` | Deterministic JSONL specs |
| 3-Stage Curriculum GRPO Training (Colab L4 24 GB) | `pip install -r requirements-rl.txt && python3 train_grpo_v2.py` | `results/v2_full_train_curve.jsonl` |
| 150-Eval + 30-OOD RL Evaluation (Colab L4 24 GB) | `python3 eval_v2_and_ood.py` | `results/neuro_symbolic_v2_and_ood_results.json` |
| Gemini Pure-LLM vs AST Sandbox (30 OOD Scheduling) | `python3 frontier_benchmark.py` *(requires `GEMINI_API_KEY`)* | `results/frontier_gemini_results.json` |
| 30 Messy English + Z3 UNSAT Benchmark | `python3 eval_messy_unsat.py` *(requires `GEMINI_API_KEY`)* | `results/messy_unsat_eval_results.json` |
| 30 OOD Poker Benchmark (Flop + 4×4 Nash LP) | `python3 poker/frontier_poker_benchmark.py` *(requires `GEMINI_API_KEY`)* | `results/poker_frontier_results.json` |
| Rebuild 3-Slide Deck | `python3 build_slides.py` | `VeriSolve_RL_Presentation.pptx` |

---

## 6. Team Contributions, Reused Components & AI-Assistance Credits

### Team Contributions
- **Daniel Reyes:** Core neuro-symbolic agent architecture, static AST security sandbox & loop-safe Z3 `assert_and_track` rewriter (`verifier_sandbox.py`), independent anti-reward-hacking validator (`validator.py`), 3-stage curriculum GRPO training & OOD/Messy-UNSAT evaluation (`train_grpo_v2.py`, `eval_v2_and_ood.py`, `messy_unsat_suite.py`), and CP-SAT counterfactual Cheapest-Fix solver (`app.py`).
- **Joe Mota:** Blackjack domain architecture & browser-agent workflow (Exact Finite-Shoe DP integration, Kelly/Risk-of-Ruin guardrails, Close-Call detector, SQLite EV-regret memory & grading, and click-verified Playwright browser bridge — extending prior work in `tablesense-blackjack-agent`).
- **Gerardo Sillas:** Texas Hold'em Poker domain integration (`poker/`, `poker_tools.py`), isolated `treys` equity wrapper, OR-Tools GLOP 4×4 Nash Equilibrium LP & HUNL 4-bot Arena, and cross-domain benchmark testing.
- **Rogelio Lozano:** Unified Gradio interface (`app.py`), interactive web tables & stage launcher (`launch_demo.sh`), end-to-end QA/reproducibility verification (`test_suite.py`), and presentation/video production.

### Reused Models, Libraries & Prior Work
- **Models:** `Qwen/Qwen3-8B` (Alibaba Qwen Team, Apache-2.0) and `gemini-3.5-flash-lite` (Google DeepMind API).
- **RL & Inference Frameworks:** `Unsloth`, `vLLM`, Hugging Face `TRL` (`GRPOTrainer`), `PEFT`, `bitsandbytes`.
- **Symbolic Solvers & Utilities:** `Google OR-Tools` (CP-SAT & GLOP), Microsoft `Z3 Theorem Prover`, `treys` hand evaluator, `Gradio`, `Playwright`, `matplotlib`, `python-pptx`.
- **Prior Work Credit:** The Blackjack risk-management HUD, SQLite EV-regret session auditing, and browser-driver design build upon team member Joe Mota's prior repository (`JoeMota/tablesense-blackjack-agent`).

### AI-Assistance Disclosure
- We used **Google Antigravity** (agentic coding assistant) for boilerplate scaffolding, debugging assistance (e.g., diagnosing completion truncation and macOS sandbox behavior), UI streamlining, test-script authoring, and slide layout generation. All architectural decisions, mathematical formulations, GRPO training runs, benchmark audits, and final verification were directed and validated by the team.

---

## 7. Repository Layout

```text
neuro-symbolic-agent/
├── verifier_sandbox.py          # Static AST whitelist, loop-safe Z3 UNSAT rewriter, 1.5s spawned sandbox
├── validator.py                 # Independent anti-reward-hacking schedule grader & GRPO reward
├── dataset_gen.py               # Procedural scheduling generator (600 train / 150 eval) + CP-SAT ground truth
├── train_grpo.py / train_grpo_v2.py  # 4-bit Qwen3-8B + Unsloth + vLLM 3-stage curriculum GRPO
├── eval_v2_and_ood.py           # 150-eval + 30-OOD multi-turn repair evaluation
├── frontier_benchmark.py        # Gemini Pure-LLM vs AST Sandbox 30-OOD comparison
├── messy_unsat_suite.py / eval_messy_unsat.py  # 30 workplace Slack/email requests + Z3 UNSAT core suite
├── app.py                       # Unified 3-tab Gradio app (Smart Scheduler, Live Poker, Live Blackjack)
├── poker_tools.py               # Isolated pure-math treys equity primitive for AST sandbox
├── poker/                       # Poker TableState, Nash LP validator, dataset gen, HUNL arena, web table & bridge
├── blackjack/                   # Exact Finite-Shoe DP, Kelly Risk Manager, SQLite memory, 1.5M simulator & bridge
├── test_suite.py                # 1-command offline verification suite across all 3 domains
├── build_slides.py              # Rebuilds the 3-slide rubric deck (VeriSolve_RL_Presentation.pptx)
├── launch_demo.sh               # 1-command offline demo launcher (:7860, :7865, :7866)
├── requirements.txt             # Local runtime & demo dependencies (no GPU required)
├── requirements-rl.txt          # Colab L4 GPU GRPO RL training dependencies
├── BENCHMARK_REPORT.md          # Detailed technical benchmark report
└── results/                     # All raw JSON/JSONL benchmark outputs & training curves
```
