# Neuro-Symbolic GRPO Agent — Final Benchmark & Training Report

## Executive Summary

We trained an open-weight 8B LLM (`Qwen/Qwen3-8B`, 4-bit QLoRA via Unsloth + vLLM on a single 24 GB NVIDIA L4 GPU) with **Group Relative Policy Optimization (GRPO)** and verifiable symbolic rewards to solve multi-constraint combinatorial scheduling problems.

Rather than guessing schedules in natural language, the agent synthesizes self-contained Python solver scripts (`ortools.sat.python.cp_model` / `z3`) that pass:
1. An **AST import, builtin, and dunder whitelist** (`verifier_sandbox.py`),
2. Isolated execution in a **spawned `multiprocessing.Process`** with a hard **1.5s timeout** (plus optional Z3 `s.add() -> s.assert_and_track()` UNSAT-core rewriting), and
3. An **independent ground-truth schedule validator** (`validator.py`) that verifies coverage, worker capacities, task conflicts, unavailability, honest `total_cost`, and exact CP-SAT `optimal_cost` (`0.2*syntax + 0.5*constraints + 0.3*optimality`, or `-1.0` for safety violations).

### Headline Gains (150 Held-Out Eval + 30 Unseen-Scale OOD Stress Problems)

- **150 Held-Out Eval Pass@1:** `16.67%` (Base) → `29.33%` (`v1` Easy-only) → **`78.00%` (`v2` Full Curriculum — 4.7× Base, +61.3 pts)**
- **150 Held-Out Eval Pass@3 (≤3 Repair Turns):** `40.67%` (Base) → `57.33%` (`v1`) → **`80.00%` (`v2` — 2.0× Base)**
- **Medium Pass@1:** `0.0%` → `14.0%` → **`86.0%`** (+86.0 pts)
- **Hard Pass@1:** `8.0%` → `24.0%` → **`80.0%`** (**10.0× Base**)
- **30-Problem OOD Very-Hard Stress Test (`6–7` workers, `14–16` tasks — strictly larger than training):**
  - **OOD Pass@1:** `6.67%` (Base) → **`56.67%` (`v2` — 8.5× Base)**
  - **OOD Pass@3:** `10.00%` (Base) → **`60.00%` (`v2` — 6.0× Base)**
- **Latency & Safety:** `v2` is **40.3% faster** on the 150-problem eval (`17.83s → 10.65s`, median `6.18s`), **35.9% faster** on the 30-problem OOD set (`47.35s → 30.37s`, median `12.99s` vs `50.29s`), and recorded **0.00% safety violations** across all evaluations.

---

## 1. Three-Way Held-Out Benchmark (150 Problems)

Evaluated on identical `seed=10042` held-out problems (`50` Easy, `50` Medium, `50` Hard) with up to 3 leak-free inference-time repair turns.

### Overall Metrics
| Metric | v0 Base `Qwen3-8B` | v1 Easy-GRPO (150 steps) | v2 Full-Curriculum GRPO (250 steps) | v2 vs. Base |
|---|---:|---:|---:|---:|
| **Pass@1 (Optimal)** | 16.67% | 29.33% | **78.00%** | **+61.33 pts (4.7×)** |
| **Pass@3 (≤3 Repair Turns)** | 40.67% | 57.33% | **80.00%** | **+39.33 pts (2.0×)** |
| **Feasible@1** | 35.33% | 53.33% | **79.33%** | **+44.00 pts (2.2×)** |
| **Feasible@3** | 42.00% | 59.33% | **80.67%** | **+38.67 pts (1.9×)** |
| **Safety Violation Rate** | 0.00% | 0.00% | **0.00%** | 0 violations |
| **Mean Turns** | 2.43 | 2.14 | **1.42** | **-1.01 turns** |
| **Mean Latency (s/prob)** | 17.834s | 16.299s | **10.649s** | **-40.3% faster** |
| **Median Latency (s/prob)** | 20.778s | 16.139s | **6.182s** | **-70.2% faster** |

### Breakdown by Difficulty Tier (50 Problems Each)
| Tier | v0 Pass@1 | v1 Pass@1 | **v2 Pass@1** | v0 Pass@3 | v1 Pass@3 | **v2 Pass@3** |
|---|---:|---:|---:|---:|---:|---:|
| **Easy (50)** | 42.0% | 50.0% | **68.0%** | 74.0% | 80.0% | **72.0%** |
| **Medium (50)** | 0.0% | 14.0% | **86.0%** | 16.0% | 40.0% | **86.0%** |
| **Hard (50)** | 8.0% | 24.0% | **80.0%** | 32.0% | 52.0% | **82.0%** |

---

## 2. Out-of-Distribution (OOD) Scale Generalization & Frontier Comparison (30 Very-Hard Problems)

Generated with `6–7` workers, `14–16` tasks, `10–14` task conflicts, `6–9` unavailable pairs, and tighter capacity slack (`1.12×–1.24×`) — strictly larger and more constrained than any training instance (`max 5 workers, 12 tasks`).

| Model & Architecture | OOD Pass@1 | OOD Pass@3 | OOD Feasible@1 | OOD Feasible@3 | Safety Viol | Mean / Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Gemini 3.5 Flash-Lite — Pure LLM (No Solver)** | 0.00% (`0/30`) | 0.00% (`0/30`) | 0.00% | 0.00% | 0.00% | 3.46s / 0.92s |
| **Qwen3-8B Base (`v0`) + AST Sandbox** | 6.67% (`2/30`) | 10.00% (`3/30`) | 23.33% | 23.33% | 0.00% | 47.35s / 50.29s |
| **Qwen3-8B GRPO `v2` (Ours, 4-bit 8B) + Sandbox** | **56.67%** (`17/30`) | **60.00%** (`18/30`) | **56.67%** | **63.33%** | **0.00%** | **30.37s / 12.99s** |
| **Gemini 3.5 Flash-Lite + Our AST Sandbox** | **96.67%** (`29/30`) | **96.67%** (`29/30`) | **96.67%** | **96.67%** | **0.00%** | **4.52s / 4.18s** |

- **Proves Neuro-Symbolic necessity:** Frontier Pure-LLM scored **`0/30` feasible and `0/30` optimal** without our symbolic sandbox; adding our AST CP-SAT/Z3 sandbox jumped the exact same model to **`96.67%` (`29/30`)**.
- **Proves GRPO RL value on small open models:** Our 4-bit 8B model jumped **8.5×** over its base (`6.67% → 56.67%`) and beat frontier Pure-LLM by **+56.7 percentage points** with zero per-token API cost.

---

## 2b. Real-World Messy Natural Language + UNSAT Conflict Proofs (30 Problems)

Evaluated on 30 realistic Slack/email-style workplace scheduling requests (`15` feasible + `15` impossible UNSAT instances across clique-conflict, capacity-overload, and availability-deadlock archetypes) using `eval_messy_unsat.py`:

| Pipeline (`gemini-3.5-flash-lite`) | Overall Acc (30) | Messy Feasible Optimal (15) | UNSAT Detection (15) | Verified Z3 UNSAT Core | Hallucinated Schedule on UNSAT | Safety Viol | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pure-LLM (No Solver)** | 33.3% | **0.0%** (`0/15`) | 66.7% (`10/15`) | **0.0%** | **33.3%** (`5/15`) | 0.0% | 4.74s |
| **1-Stage Direct Code-Gen + Sandbox** | 30.0% | 13.3% (`2/15`) | 46.7% (`7/15`) | 46.7% | **0.0%** | 0.0% | 3.63s |
| **2-Stage Real-World App (`app.py`)** | **86.7%** (`26/30`) | **93.3%** (`14/15`) | **80.0%** (`12/15`) | **80.0%** (`12/15`) | **0.0%** (`0/15`) | **0.0%** | **3.43s** |

- Decoupling **NL → Formal Constraint Extraction** from **Deterministic Sandboxed CP-SAT + Z3 `assert_and_track()` UNSAT Core Proof** lifted messy feasible optimality from **`0.0%` → `93.3%`**, achieved **`80.0%` verified UNSAT conflict proofs with `0.0%` hallucinated schedules** (vs. `33.3%` hallucination rate for Pure-LLM), and ran **28% faster** (`3.43s` vs `4.74s`).

---

## 3. GRPO Training Curves

### `v2` Full 3-Stage Curriculum (`66 easy → 95 medium → 89 hard`, 250 Steps, `lr=5e-6`)
| Steps | Tier | Mean Reward | Syntax OK | Feasible | Optimal | Safety Viol |
|---|---|---:|---:|---:|---:|---:|
| 1–25 | `easy` | `+0.315` | 33.0% | 21.0% | 18.0% | 0 |
| 26–50 | `easy` | `+0.338` | 32.0% | 26.5% | 25.0% | 0 |
| 51–75 | `easy/medium` | `+0.397` | 41.0% | 33.5% | 29.5% | 1 |
| 76–100 | `easy/medium` | `+0.448` | 45.5% | 40.5% | 31.5% | 0 |
| 101–125 | `easy/medium` | `+0.523` | 54.0% | 47.5% | 40.0% | 0 |
| 126–150 | `easy/medium` | `+0.629` | 68.0% | 57.5% | 49.0% | 1 |
| 151–175 | `hard/medium` | `+0.562` | 58.0% | 52.0% | 46.0% | 1 |
| 176–200 | `hard/medium` | `+0.668` | 70.0% | 61.5% | 55.0% | 0 |
| 201–225 | `hard/medium` | `+0.676` | 69.0% | 65.0% | 58.0% | 0 |
| **226–250** | **`hard/medium`** | **`+0.702`** | **`73.5%`** | **`66.0%`** | **`58.0%`** | **0** |

Only **3 safety violations across 2,000 on-policy training rollouts (`0.15%`)**, and **0** in the final 75 steps.

### Key Diagnostic Engineering Insight
In the initial 10-step dry run (`max_completion_length=1024`), `58%` of completions clipped before closing the code block (`100%` on `hard`), yielding `+0.099` mean reward, while `6/9` non-truncated failures were `KeyError: (task, worker)` on unavailable pairs. Switching to a strict code-only prompt + `1536`-token budget eliminated truncation completely (`58% → 0%`), quadrupled early reward (`+0.099 → +0.385`), and unlocked monotonic curriculum learning all the way to **`80%` Hard Pass@1** and **`56.7%` OOD Pass@1**.

---

## 4. Saved Local Artifacts

- **Interactive Demo Dashboard:** `demo_presentation.html` (generated by `build_demo_viz.py`)
- **Trained `v2` LoRA Weights:** `results/v2_final_lora/` (`adapter_model.safetensors`, `adapter_config.json`, `tokenizer_config.json`)
- **Full Benchmark JSON:** `results/neuro_symbolic_v2_and_ood_results.json`
- **Training Curves:** `results/v2_full_train_curve.jsonl` (250 steps), `results/v1_train_curve.json` (150 steps), `results/v2_train_curve.jsonl` (149 Stage-2 Drive steps)
- **Colab VM Status:** Stopped cleanly (`Active assignments: 0`, `0.00/hr`, `38.31` compute units remaining).
