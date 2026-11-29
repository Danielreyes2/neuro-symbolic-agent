"""Out-of-Distribution (OOD) stress dataset generator + v0/v1/v2 benchmark suite.

1. Generates 30 OOD scheduling problems strictly larger/tighter than any training
   instance (6-7 workers, 14-16 tasks, 10-14 conflicts, 6-9 unavailable pairs,
   tighter capacities 1.12x-1.24x), verifies each solves to proven OPTIMAL with
   OR-Tools CP-SAT, and saves to `/content/drive/MyDrive/neuro_symbolic_ood_eval_ds`.
2. Evaluates:
   - v2 (Full-Curriculum GRPO) on all 150 standard held-out eval problems (combined
     with saved v0 Base & v1 Easy-GRPO results from Drive).
   - v0 Base, v1 Easy-GRPO, and v2 Full-Curriculum GRPO on the 30-problem OOD stress set.
3. Saves unified JSON report to `/content/drive/MyDrive/neuro_symbolic_v2_and_ood_results.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

_local_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
for _p in ("/content", _local_dir):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import unsloth  # noqa: E402, F401
from unsloth import FastLanguageModel  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset, load_from_disk  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

from validator import ValidationResult, validate_schedule  # noqa: E402
from verifier_sandbox import SandboxResult, verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
EVAL_DS_PATH = "/content/drive/MyDrive/neuro_symbolic_eval_ds"
OOD_DS_PATH = "/content/drive/MyDrive/neuro_symbolic_ood_eval_ds"
V1_LORA_DIR = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts/final_lora"
V2_LORA_DIR = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts_v2/final_lora"
V1_EVAL_JSON = "/content/drive/MyDrive/neuro_symbolic_eval_results.json"
OUT_JSON = "/content/drive/MyDrive/neuro_symbolic_v2_and_ood_results.json"

MAX_SEQ_LENGTH = 5120
LORA_RANK = 32
MAX_TURNS = 3
SANDBOX_TIMEOUT_S = 1.5

SYSTEM_PROMPT = (
    "You are an expert operations research engineer. "
    "Output ONLY a single self-contained ```python ... ``` code block with NO explanation "
    "or prose before or after it. Use `ortools.sat.python.cp_model` (preferred for speed) "
    "or `z3`. Only import from: z3, ortools, json, math, collections, itertools. "
    "The script must print ONLY a single JSON object to stdout: "
    '{"assignments": {"T0": "W0", ...}, "total_cost": <int>}.'
)


def _solve_cpsat(spec: Dict[str, Any], time_limit_s: float = 2.0):
    model = cp_model.CpModel()
    workers = spec["workers"]
    tasks = spec["tasks"]
    costs = spec["costs"]
    conflicts = spec["conflicts"]
    unavailable = {(p[0], p[1]) for p in spec["unavailable"]}

    wids = [w["id"] for w in workers]
    tids = [t["id"] for t in tasks]
    x = {}
    for t in tids:
        for w in wids:
            v = model.NewBoolVar(f"x_{t}_{w}")
            x[(t, w)] = v
            if (t, w) in unavailable:
                model.Add(v == 0)

    for t in tids:
        model.Add(sum(x[(t, w)] for w in wids) == 1)

    loads = {t["id"]: int(t["load"]) for t in tasks}
    for w_info in workers:
        w = w_info["id"]
        model.Add(sum(loads[t] * x[(t, w)] for t in tids) <= int(w_info["capacity"]))

    for t1, t2 in conflicts:
        for w in wids:
            model.Add(x[(t1, w)] + x[(t2, w)] <= 1)

    model.Minimize(sum(int(costs[t][w]) * x[(t, w)] for t in tids for w in wids))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)
    if status != cp_model.OPTIMAL:
        return None

    assign = {t: next(w for w in wids if solver.Value(x[(t, w)]) == 1) for t in tids}
    return int(round(solver.ObjectiveValue())), assign


def _format_prompt(spec: Dict[str, Any]) -> str:
    worker_lines = ", ".join(f"{w['id']} (capacity={w['capacity']})" for w in spec["workers"])
    task_lines = ", ".join(f"{t['id']} (load={t['load']})" for t in spec["tasks"])
    cost_lines = "\n".join(
        f"  {t['id']}: " + ", ".join(f"{w['id']}={spec['costs'][t['id']][w['id']]}" for w in spec["workers"])
        for t in spec["tasks"]
    )
    conflicts_str = ", ".join(f"({a}, {b})" for a, b in spec["conflicts"]) or "None"
    unavail_str = ", ".join(f"({t}, {w})" for t, w in spec["unavailable"]) or "None"
    return (
        f"Solve the following multi-constraint scheduling optimization problem "
        f"(difficulty: {spec['difficulty']}).\n\n"
        f"Workers and capacities:\n  {worker_lines}\n\n"
        f"Tasks and loads:\n  {task_lines}\n\n"
        f"Assignment costs (task -> worker=cost):\n{cost_lines}\n\n"
        f"Task conflicts (these task pairs CANNOT be assigned to the same worker):\n"
        f"  {conflicts_str}\n\n"
        f"Unavailable assignments (task cannot be assigned to worker):\n"
        f"  {unavail_str}\n\n"
        f"Constraints:\n"
        f"1. Coverage: Every task must be assigned to exactly one available worker.\n"
        f"2. Capacity: For every worker, the sum of loads of its assigned tasks must not exceed its capacity.\n"
        f"3. Conflicts: Conflicting task pairs must be assigned to different workers.\n"
        f"4. Optimality: Minimize the total assignment cost.\n\n"
        f"Write a self-contained Python script inside a ```python ... ``` code block using "
        f"`ortools.sat.python.cp_model` or `z3` (only imports from: z3, ortools, json, math, "
        f"collections, itertools are allowed). Your script must print ONLY a single JSON object "
        f"to stdout with exact keys `assignments` and `total_cost`, for example:\n"
        f'{{"assignments": {{"T0": "W0", "T1": "W1"}}, "total_cost": 15}}'
    )


def generate_ood_dataset(num_problems: int = 30, seed: int = 99999) -> Dataset:
    """Generate 30 OOD stress problems (6-7 workers, 14-16 tasks, 10-14 conflicts, 6-9 unavailable)."""
    rng = random.Random(seed)
    records: List[Dict[str, str]] = []
    attempts = 0
    while len(records) < num_problems:
        attempts += 1
        if attempts > num_problems * 100:
            raise RuntimeError("Too many attempts generating OOD problems")
        n_workers = rng.randint(6, 7)
        n_tasks = rng.randint(14, 16)
        wids = [f"W{i}" for i in range(n_workers)]
        tids = [f"T{i}" for i in range(n_tasks)]
        loads = [rng.randint(1, 5) for _ in range(n_tasks)]
        total_load = sum(loads)
        slack = rng.uniform(1.12, 1.24)
        total_cap = max(total_load + n_workers, int(round(total_load * slack)))
        max_load = max(loads)
        base_cap = max(max_load, total_cap // n_workers)
        caps = [base_cap for _ in range(n_workers)]
        for _ in range(max(0, total_cap - sum(caps))):
            caps[rng.randrange(n_workers)] += 1
        for _ in range(n_workers):
            i, j = rng.sample(range(n_workers), 2)
            if caps[i] > max_load + 1:
                caps[i] -= 1
                caps[j] += 1

        workers = [{"id": w, "capacity": c} for w, c in zip(wids, caps)]
        tasks = [{"id": t, "load": l} for t, l in zip(tids, loads)]
        costs = {t: {w: rng.randint(5, 55) for w in wids} for t in tids}
        all_pairs = [[tids[i], tids[j]] for i in range(n_tasks) for j in range(i + 1, n_tasks)]
        conflicts = sorted(rng.sample(all_pairs, rng.randint(10, 14)))
        all_tw = [[t, w] for t in tids for w in wids]
        unavailable = sorted(rng.sample(all_tw, rng.randint(6, 9)))

        spec = {
            "problem_id": f"ood_{len(records):04d}",
            "difficulty": "ood_very_hard",
            "workers": workers,
            "tasks": tasks,
            "costs": costs,
            "conflicts": conflicts,
            "unavailable": unavailable,
        }
        solved = _solve_cpsat(spec, time_limit_s=1.0)
        if solved is None:
            continue
        opt_cost, ref_assign = solved
        spec["optimal_cost"] = opt_cost
        spec["reference_assignments"] = ref_assign
        records.append(
            {
                "prompt": _format_prompt(spec),
                "problem_spec": json.dumps(spec, sort_keys=True),
                "difficulty": "ood_very_hard",
            }
        )
    ds = Dataset.from_list(records)
    os.makedirs(os.path.dirname(os.path.abspath(OOD_DS_PATH)), exist_ok=True)
    ds.save_to_disk(OOD_DS_PATH)
    print(f"Generated & saved {len(ds)} OOD stress problems to {OOD_DS_PATH}", flush=True)
    return ds


def format_chat(tokenizer: Any, messages: List[Dict[str, str]], max_prompt_tokens: int = 3200) -> str:
    def _render(msgs: List[Dict[str, str]]) -> str:
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )

    rendered = _render(messages)
    # Guard against exceeding vLLM max_model_len on Turn 3 of large OOD problems:
    # keep [system, original user problem, most recent assistant, most recent feedback].
    if len(messages) > 4 and len(tokenizer.encode(rendered)) > max_prompt_tokens:
        pruned = [messages[0], messages[1], messages[-2], messages[-1]]
        rendered = _render(pruned)
    return rendered


def build_repair_feedback(sandbox_res: SandboxResult, val_res: Optional[ValidationResult]) -> str:
    parts: List[str] = ["Your previous script did not produce a verified optimal schedule."]
    if sandbox_res.safety_violation:
        parts.append(f"Safety violation: {sandbox_res.error}")
    elif sandbox_res.syntax_error:
        parts.append(f"Syntax/extraction error: {sandbox_res.error}")
    elif sandbox_res.timed_out:
        parts.append(
            f"Timeout: {sandbox_res.error}. Use `ortools.sat.python.cp_model` with boolean variables x[t, w]."
        )
    elif sandbox_res.error:
        parts.append(f"Runtime error: {sandbox_res.error}")
        if sandbox_res.stderr:
            tail = "\n".join(sandbox_res.stderr.strip().splitlines()[-6:])
            parts.append(f"Stderr tail:\n{tail}")
    if sandbox_res.unsat_core:
        parts.append(f"Z3 UNSAT core labels: {sandbox_res.unsat_core}")
    if sandbox_res.error is None and sandbox_res.parsed_json is None:
        parts.append(
            'Your script did not print a valid JSON object. Print ONLY {"assignments": {...}, "total_cost": <int>}.'
        )
    if val_res is not None:
        safe_violations = [v for v in val_res.violations if "optimal_cost=" not in v]
        if safe_violations:
            parts.append("Constraint/format violations:\n- " + "\n- ".join(safe_violations))
        elif val_res.all_constraints_ok and not val_res.is_optimal:
            parts.append(
                f"Your schedule (total_cost={val_res.actual_cost}) is feasible, "
                "but NOT globally optimal. Make sure you are explicitly minimizing total_cost."
            )
    parts.append("Fix the issue and output ONLY a corrected ```python ... ``` block.")
    return "\n\n".join(parts)


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _agg(subset: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = max(1, len(subset))
        latencies = [r["latency_s"] for r in subset]
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0
        return {
            "count": len(subset),
            "pass_at_1": round(sum(1 for r in subset if r["pass_at_1"]) / n, 4),
            "pass_at_3": round(sum(1 for r in subset if r["pass_at_3"]) / n, 4),
            "feasible_at_1": round(sum(1 for r in subset if r["feasible_at_1"]) / n, 4),
            "feasible_at_3": round(sum(1 for r in subset if r["feasible_at_3"]) / n, 4),
            "safety_violation_rate": round(sum(1 for r in subset if r["had_safety_violation"]) / n, 4),
            "mean_turns": round(sum(r["turns_used"] for r in subset) / n, 3),
            "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95_latency_s": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        }

    summary: Dict[str, Any] = {"overall": _agg(records), "by_difficulty": {}}
    diffs = sorted({r["difficulty"] for r in records})
    for diff in diffs:
        tier_rows = [r for r in records if r["difficulty"] == diff]
        if tier_rows:
            summary["by_difficulty"][diff] = _agg(tier_rows)
    return summary


def evaluate_model(
    model: Any,
    tokenizer: Any,
    eval_examples: List[Dict[str, str]],
    label: str,
    lora_request: Any = None,
    max_turns: int = MAX_TURNS,
    batch_size: int = 16,
    max_tokens: int = 1536,
) -> Dict[str, Any]:
    print(f"\n=== Evaluating {label} on {len(eval_examples)} problems ===", flush=True)
    sp_turn1 = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens)
    sp_repair = SamplingParams(temperature=0.3, top_p=0.95, max_tokens=max_tokens)

    states = [
        {
            "idx": idx,
            "difficulty": ex["difficulty"],
            "problem_spec": ex["problem_spec"],
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ex["prompt"]},
            ],
            "solved": False,
            "pass_at_1": False,
            "pass_at_3": False,
            "feasible_at_1": False,
            "feasible_at_3": False,
            "had_safety_violation": False,
            "turns_used": 0,
            "latency_s": 0.0,
            "last_error": None,
        }
        for idx, ex in enumerate(eval_examples)
    ]

    for turn in range(1, max_turns + 1):
        active = [s for s in states if not s["solved"]]
        if not active:
            break
        print(f"[{label}] Turn {turn}/{max_turns}: running {len(active)} unresolved problems...", flush=True)
        params = sp_turn1 if turn == 1 else sp_repair

        for start in range(0, len(active), batch_size):
            chunk = active[start : start + batch_size]
            formatted = [format_chat(tokenizer, s["messages"]) for s in chunk]
            t_gen0 = time.perf_counter()
            gen_kwargs: Dict[str, Any] = {"sampling_params": params}
            if lora_request is not None:
                gen_kwargs["lora_request"] = lora_request
            outputs = model.fast_generate(formatted, **gen_kwargs)
            completions = [o.outputs[0].text for o in outputs]
            gen_per = (time.perf_counter() - t_gen0) / max(1, len(chunk))

            for state, comp in zip(chunk, completions):
                t_v0 = time.perf_counter()
                sres = verify_completion(comp, timeout=SANDBOX_TIMEOUT_S, enable_unsat_tracking=True)
                vres: Optional[ValidationResult] = None
                if sres.parsed_json is not None and not sres.safety_violation:
                    vres = validate_schedule(sres.parsed_json, state["problem_spec"])
                ver_s = time.perf_counter() - t_v0

                state["turns_used"] = turn
                state["latency_s"] += gen_per + ver_s
                if sres.safety_violation:
                    state["had_safety_violation"] = True

                feasible = bool(vres and vres.all_constraints_ok and vres.cost_reported_matches)
                optimal = bool(vres and vres.is_optimal)
                if turn == 1:
                    state["feasible_at_1"] = feasible
                    state["pass_at_1"] = optimal
                if feasible:
                    state["feasible_at_3"] = True
                if optimal:
                    state["pass_at_3"] = True
                    state["solved"] = True
                    state["last_error"] = None
                else:
                    state["last_error"] = sres.error or ("; ".join(vres.violations[:2]) if vres else "unsolved")
                    if turn < max_turns:
                        state["messages"].append({"role": "assistant", "content": comp})
                        state["messages"].append({"role": "user", "content": build_repair_feedback(sres, vres)})

    summary = summarize_records(states)
    print(f"[{label}] Summary: {json.dumps(summary['overall'], indent=2)}", flush=True)
    return {
        "label": label,
        "summary": summary,
        "per_problem": [
            {
                "idx": s["idx"],
                "difficulty": s["difficulty"],
                "pass_at_1": s["pass_at_1"],
                "pass_at_3": s["pass_at_3"],
                "feasible_at_1": s["feasible_at_1"],
                "feasible_at_3": s["feasible_at_3"],
                "had_safety_violation": s["had_safety_violation"],
                "turns_used": s["turns_used"],
                "latency_s": round(s["latency_s"], 4),
                "last_error": s["last_error"],
            }
            for s in states
        ],
    }


def main() -> None:
    global OOD_DS_PATH, EVAL_DS_PATH, V1_LORA_DIR, V2_LORA_DIR, OUT_JSON
    parser = argparse.ArgumentParser()
    parser.add_argument("--ood-size", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=0)
    args, _ = parser.parse_known_args()

    # Fallback cleanly to local /content paths when Drive is not mounted.
    if not os.path.exists("/content/drive/MyDrive"):
        EVAL_DS_PATH = "/content/neuro_symbolic_eval_ds"
        OOD_DS_PATH = "/content/neuro_symbolic_ood_eval_ds"
        V2_LORA_DIR = "/content/v2_ckpts/final_lora"
        OUT_JSON = "/content/neuro_symbolic_v2_and_ood_results.json"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 22.0
    if args.batch_size <= 0:
        args.batch_size = 32 if vram_gb >= 35.0 else 16
    vllm_util = 0.65 if vram_gb >= 35.0 else 0.55

    # 1. Load or generate 30-problem OOD stress dataset
    if os.path.exists(OOD_DS_PATH):
        ood_ds = load_from_disk(OOD_DS_PATH)
        print(f"Loaded existing OOD dataset ({len(ood_ds)} problems) from {OOD_DS_PATH}", flush=True)
    else:
        ood_ds = generate_ood_dataset(num_problems=args.ood_size)
    ood_examples = list(ood_ds)

    eval_ds = load_from_disk(EVAL_DS_PATH)
    eval_examples = list(eval_ds)

    # Load existing v0 & v1 results from Drive if available
    prev_eval = {}
    if os.path.exists(V1_EVAL_JSON):
        with open(V1_EVAL_JSON, "r", encoding="utf-8") as f:
            prev_eval = json.load(f)

    # Load base model once in vLLM
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=vllm_util,
    )

    has_v1 = os.path.exists(os.path.join(V1_LORA_DIR, "adapter_model.safetensors"))
    v1_lora = LoRARequest("grpo_v1", 1, V1_LORA_DIR) if has_v1 else None
    v2_lora = LoRARequest("grpo_v2", 2, V2_LORA_DIR)

    # 2. Evaluate v2 on 150 held-out eval problems
    v2_eval_150 = evaluate_model(
        model,
        tokenizer,
        eval_examples,
        label="v2 Full-Curriculum GRPO (150 Eval)",
        lora_request=v2_lora,
        batch_size=args.batch_size,
        max_tokens=1536,
    )

    # Save intermediate v2_150 result immediately
    partial_payload = {
        "eval_150": {
            "v0_base": prev_eval.get("base"),
            "v1_easy_grpo": prev_eval.get("grpo"),
            "v2_full_curriculum_grpo": v2_eval_150,
        },
        "ood_30": {},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(partial_payload, f, indent=2)

    # 3. Evaluate v0, (v1 if mounted), v2 on 30-problem OOD stress test
    ood_v0 = evaluate_model(
        model,
        tokenizer,
        ood_examples,
        label="v0 Base (30 OOD)",
        lora_request=None,
        batch_size=args.batch_size,
        max_tokens=1792,
    )
    ood_v1 = None
    if v1_lora is not None:
        ood_v1 = evaluate_model(
            model,
            tokenizer,
            ood_examples,
            label="v1 Easy-GRPO (30 OOD)",
            lora_request=v1_lora,
            batch_size=args.batch_size,
            max_tokens=1792,
        )
    ood_v2 = evaluate_model(
        model,
        tokenizer,
        ood_examples,
        label="v2 Full-Curriculum GRPO (30 OOD)",
        lora_request=v2_lora,
        batch_size=args.batch_size,
        max_tokens=1792,
    )

    final_payload = {
        "eval_150": {
            "v0_base": prev_eval.get("base"),
            "v1_easy_grpo": prev_eval.get("grpo"),
            "v2_full_curriculum_grpo": v2_eval_150,
        },
        "ood_30": {
            "v0_base": ood_v0,
            "v1_easy_grpo": ood_v1,
            "v2_full_curriculum_grpo": ood_v2,
        },
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    print("\n================ 3-WAY SUMMARY (150 EVAL) ================", flush=True)
    for k in ("v0_base", "v1_easy_grpo", "v2_full_curriculum_grpo"):
        res = final_payload["eval_150"].get(k)
        if res:
            print(f"{k}: {json.dumps(res['summary']['overall'])}", flush=True)
            print(f"  by_diff: {json.dumps(res['summary']['by_difficulty'])}", flush=True)

    print("\n================ 3-WAY SUMMARY (30 OOD VERY HARD) ================", flush=True)
    for k in ("v0_base", "v1_easy_grpo", "v2_full_curriculum_grpo"):
        res = final_payload["ood_30"].get(k)
        if res:
            print(f"{k}: {json.dumps(res['summary']['overall'])}", flush=True)

    print(f"\nSaved complete v2 + OOD report to {OUT_JSON}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
