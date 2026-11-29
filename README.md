# ⚡ Neuro-Symbolic GRPO Scheduling Agent

Training an open-weight 8B LLM (**Qwen/Qwen3-8B**, 4-bit QLoRA via Unsloth + vLLM on a single 24 GB NVIDIA L4 GPU) with **Group Relative Policy Optimization (GRPO)** and verifiable symbolic rewards to solve multi-constraint scheduling optimization problems — **provably optimally** and **without reward hacking**.

Instead of guessing combinatorial schedules in natural language, the agent synthesizes self-contained Python solver scripts (`ortools.sat.python.cp_model` or `z3`), runs them inside an AST-whitelisted, 1.5s-timeout spawned sandbox, and learns directly from an independent ground-truth schedule validator.

---

## Architecture

```mermaid
flowchart LR
    P["Scheduling Problem\n(Workers, Tasks, Costs,\nConflicts, Unavailable)"] --> M["Qwen3-8B Policy\n(4-bit QLoRA + vLLM)"]
    M --> S["AST Whitelist Sandbox\n(z3/ortools/json/math\n1.5s Spawned Process)"]
    S -->|Unsafe Import/Dunder| R1["Reward = -1.0\n(Blocked Statically)"]
    S -->|JSON Schedule / UNSAT Core| V["Independent Ground-Truth\nSchedule Validator"]
    V -->|GRPO Training| R2["Reward = 0.2·Syntax\n+ 0.5·Constraints\n+ 0.3·Optimality"]
    V -->|Inference Repair ≤3 Turns| M
```

---

## Headline Results

### 1. Held-Out Benchmark (150 Problems: 50 Easy · 50 Medium · 50 Hard)

| Metric | v0 Base `Qwen3-8B` | v1 Easy-GRPO (150 steps) | **v2 Full-Curriculum GRPO (250 steps)** | v2 vs. Base |
|---|---:|---:|---:|---:|
| **Pass@1 (Optimal)** | 16.67% | 29.33% | **78.00%** (`117/150`) | **+61.33 pts (4.7×)** |
| **Pass@3 (≤3 Repair Turns)** | 40.67% | 57.33% | **80.00%** (`120/150`) | **+39.33 pts (2.0×)** |
| **Feasible@1** | 35.33% | 53.33% | **79.33%** | **+44.00 pts (2.2×)** |
| **Feasible@3** | 42.00% | 59.33% | **80.67%** | **+38.67 pts (1.9×)** |
| **Safety Violations** | 0.00% | 0.00% | **0.00%** | 0 violations |
| **Mean Latency (s/prob)** | 17.83s | 16.30s | **10.65s** *(median 6.18s)* | **-40.3% faster** |

**By Difficulty Tier (`Pass@1` → `Pass@3`):**
- **Easy (50):** Base `42% → 74%` | `v1` `50% → 80%` | **`v2` `68% → 72%`**
- **Medium (50):** Base **`0%` → `16%`** | `v1` `14% → 40%` | **`v2` `86% → 86%`** *(+86 pts Pass@1)*
- **Hard (50):** Base **`8%` → `32%`** | `v1` `24% → 52%` | **`v2` `80% → 82%`** *(10.0× Base Pass@1)*

### 2. Out-of-Distribution (OOD) & Frontier Comparison (30 Extra-Hard Problems)

Strictly larger and more constrained than any training instance (`6–7` workers, `14–16` tasks, `10–14` conflicts, `6–9` unavailable pairs, capacity slack `1.12×–1.24×`):

| Model & Architecture | OOD Pass@1 | OOD Pass@3 | OOD Feasible@1 | Safety Viol | Mean Latency |
|---|---:|---:|---:|---:|---:|
| **Gemini 3.5 Flash-Lite — Pure LLM (No Solver)** | 0.00% (`0/30`) | 0.00% (`0/30`) | 0.00% | 0.00% | 3.46s |
| **Qwen3-8B Base (`v0`) + AST Solver Sandbox** | 6.67% (`2/30`) | 10.00% (`3/30`) | 23.33% | 0.00% | 47.35s |
| **Qwen3-8B GRPO `v2` (Ours, 4-bit 8B) + Sandbox** | **56.67%** (`17/30`) | **60.00%** (`18/30`) | **56.67%** | **0.00%** | **30.37s** *(med 12.99s)* |
| **Gemini 3.5 Flash-Lite + Our AST Solver Sandbox** | **96.67%** (`29/30`) | **96.67%** (`29/30`) | **96.67%** | **0.00%** | **4.52s** |

> **Two-fold scientific takeaway:**
> 1. **Neuro-Symbolic > Pure LLM:** Even a frontier Gemini model scores **`0/30` (`0%` feasible, `0%` optimal)** without a symbolic solver; wiring it into our AST-whitelisted solver sandbox jumps it to **`96.7%` (`29/30`)**.
> 2. **GRPO unlocks small local models:** A 4-bit 8B open-weight model improves **8.5× on OOD (`6.7% → 56.7%`)** and **4.7× on standard eval (`16.7% → 78.0%`)**, crushing frontier Pure-LLM by **+56.7 pts** while running locally on a single L4 GPU.

### 3. Real-World Messy Natural Language + UNSAT Conflict Proofs (30 Slack/Email Requests)

Evaluated on 30 realistic plain-English workplace scheduling requests (`15` feasible + `15` deliberately impossible across clique-conflict, capacity-overload, and availability-deadlock archetypes) in `results/messy_unsat_eval_results.json`:

| Pipeline (`gemini-3.5-flash-lite`) | Overall Acc (30) | Messy Feasible Optimal (15) | UNSAT Detection (15) | Verified Z3 UNSAT Core | Hallucinated Schedule on UNSAT | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Pure-LLM (No Solver)** | 33.3% | **0.0%** (`0/15`) | 66.7% (`10/15`) | **0.0%** | **33.3%** (`5/15`) | 4.74s |
| **1-Stage Direct Code-Gen + Sandbox** | 30.0% | 13.3% (`2/15`) | 46.7% (`7/15`) | 46.7% | **0.0%** | 3.63s |
| **2-Stage Real-World App (`app.py`: NL → Spec → CP-SAT / Z3 Core)** | **86.7%** (`26/30`) | **93.3%** (`14/15`) | **80.0%** (`12/15`) | **80.0%** (`12/15`) | **0.0%** (`0/15`) | **3.43s** |

---

## Repository Structure

| File | Purpose |
|---|---|
| `verifier_sandbox.py` | Extracts Python code (stripping `<think>` blocks), enforces AST import/builtin/dunder whitelist (`z3`, `ortools`, `json`, `math`, `collections`, `itertools`), loop-safely rewrites Z3 `s.add()` → `s.assert_and_track()` for UNSAT cores, and runs inside a spawned `multiprocessing.Process` with a hard 1.5s timeout. |
| `validator.py` | Independently validates JSON schedules (`{"assignments": {...}, "total_cost": ...}`) against ground-truth coverage, capacities, conflicts, unavailability, honest `total_cost`, and exact CP-SAT `optimal_cost` to prevent reward hacking. |
| `dataset_gen.py` | Procedurally generates 600 train + 150 eval multi-constraint scheduling problems across `easy`/`medium`/`hard` tiers solved to proven `OPTIMAL` with OR-Tools CP-SAT. |
| `train_grpo.py` / `train_grpo_v2.py` | 4-bit QLoRA `Qwen/Qwen3-8B` GRPO training with Unsloth + vLLM, 8-worker `ThreadPoolExecutor` reward grading, and 3-stage curriculum (`Easy → Medium → Hard`). |
| `eval_benchmark.py` / `eval_v2_and_ood.py` | Multi-turn inference-time repair evaluation (≤3 turns) on the 150 held-out problems and 30 unseen-scale OOD stress problems. |
| `frontier_benchmark.py` | Apples-to-apples Gemini frontier benchmark (`pure_llm` no-solver baseline vs. `code_sandbox` neuro-symbolic baseline) on the exact same 30 OOD + 30 eval problems. |
| `messy_unsat_suite.py` | Generates 30 realistic Slack/email-style scheduling requests (15 feasible + 15 deliberately impossible UNSAT instances with verified Z3 UNSAT cores). |
| `app.py` | Interactive Gradio live demo for testing the AST sandbox, CP-SAT optimal solver, Z3 UNSAT conflict proofs, and adversarial reward-hack blocking. |
| `build_demo_viz.py` → `demo_presentation.html` | Self-contained interactive keynote dashboard with live simulator, 3-way benchmark charts, OOD/Frontier cards, and the real 250-step GRPO training curve. |
| `BENCHMARK_REPORT.md` | Detailed technical report of training progression, diagnostics, and benchmark tables. |

---

## Quickstart

### 1. Open the Interactive Presentation Dashboard (Zero Setup)
```bash
open demo_presentation.html
```

### 2. Launch the Live Gradio Verifier & UNSAT Proof Demo
```bash
uv run --with gradio --with ortools --with z3-solver python3 app.py
```

### 3. Run the Gemini Frontier Comparison (Pure-LLM vs. Code+Sandbox)
```bash
echo "GEMINI_API_KEY=your_key_here" > .env
uv run --with ortools --with z3-solver python3 frontier_benchmark.py --model gemini-2.5-flash
python3 build_demo_viz.py   # refreshes demo_presentation.html with frontier bars
```

### 4. Train & Evaluate on Google Colab (L4 / A100)
```bash
colab upload -s grpo-run verifier_sandbox.py /content/verifier_sandbox.py
colab upload -s grpo-run validator.py /content/validator.py
colab exec -s grpo-run --timeout 300 -f dataset_gen.py
colab exec -s grpo-run --timeout 0 -f train_grpo_v2.py
colab exec -s grpo-run --timeout 0 -f eval_v2_and_ood.py
```
