"""Evaluation benchmark: Base Qwen3-8B vs. GRPO fine-tuned model.

Evaluates both models on the 150 held-out scheduling problems with up to 3
inference-time repair turns (leveraging sandbox errors, Z3 UNSAT cores, and
validator constraint feedback without leaking ground-truth optimal_cost).
Reports Pass@1, Pass@3, Feasible@1, Feasible@3, and latency metrics overall and
per difficulty tier.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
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
from datasets import load_from_disk  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

from validator import ValidationResult, validate_schedule  # noqa: E402
from verifier_sandbox import SandboxResult, verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
EVAL_DS_PATH = "/content/drive/MyDrive/neuro_symbolic_eval_ds"
CKPT_DIR = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts"
RESULTS_OUT = "/content/drive/MyDrive/neuro_symbolic_eval_results.json"

MAX_SEQ_LENGTH = 4096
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


def resolve_lora_path(ckpt_dir: str) -> str:
    """Resolve the best LoRA directory inside the GRPO checkpoint folder."""
    final_lora = os.path.join(ckpt_dir, "final_lora")
    if os.path.isdir(final_lora):
        return final_lora
    if os.path.isdir(ckpt_dir):
        ckpts = [
            d
            for d in os.listdir(ckpt_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(ckpt_dir, d))
        ]
        if ckpts:
            ckpts.sort(key=lambda name: int(name.split("-")[-1]))
            return os.path.join(ckpt_dir, ckpts[-1])
    return ckpt_dir


def format_chat(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def build_repair_feedback(
    sandbox_res: SandboxResult,
    val_res: Optional[ValidationResult],
) -> str:
    """Construct leak-free diagnostic feedback for the next repair turn."""
    parts: List[str] = ["Your previous script did not produce a verified optimal schedule."]

    if sandbox_res.safety_violation:
        parts.append(f"Safety violation: {sandbox_res.error}")
        parts.append("Only import from: z3, ortools, json, math, collections, itertools.")
    elif sandbox_res.syntax_error:
        parts.append(f"Syntax/extraction error: {sandbox_res.error}")
    elif sandbox_res.timed_out:
        parts.append(
            f"Timeout: {sandbox_res.error}. Use a faster formulation such as "
            "`ortools.sat.python.cp_model` with boolean variables x[t, w]."
        )
    elif sandbox_res.error:
        parts.append(f"Runtime error: {sandbox_res.error}")
        if sandbox_res.stderr:
            tail = "\n".join(sandbox_res.stderr.strip().splitlines()[-6:])
            parts.append(f"Stderr tail:\n{tail}")

    if sandbox_res.unsat_core:
        parts.append(f"Z3 UNSAT core labels: {sandbox_res.unsat_core}")
        parts.append("Your constraints were over-constrained/unsatisfiable; fix the constraint encoding.")

    if sandbox_res.error is None and sandbox_res.parsed_json is None:
        parts.append(
            'Your script did not print a valid JSON object. Print ONLY '
            '{"assignments": {"T0": "W0", ...}, "total_cost": <int>}.'
        )

    if val_res is not None:
        # Filter out any violation message that reveals ground-truth optimal_cost.
        safe_violations = [
            v for v in val_res.violations if "optimal_cost=" not in v
        ]
        if safe_violations:
            parts.append("Constraint/format violations:\n- " + "\n- ".join(safe_violations))
        elif val_res.all_constraints_ok and not val_res.is_optimal:
            parts.append(
                f"Your schedule (total_cost={val_res.actual_cost}) is feasible, "
                "but NOT globally optimal. Make sure you are explicitly minimizing "
                "the exact objective function (e.g. `model.Minimize(...)` in CP-SAT "
                "or `z3.Optimize()`)."
            )

    parts.append(
        "Please fix the issue and output a complete, corrected Python script "
        "inside a ```python ... ``` block."
    )
    return "\n\n".join(parts)


def generate_batch(
    model: Any,
    prompts: List[str],
    sampling_params: SamplingParams,
    lora_request: Any = None,
) -> List[str]:
    """Generate one completion per prompt using Unsloth's vLLM fast_generate."""
    kwargs: Dict[str, Any] = {"sampling_params": sampling_params}
    if lora_request is not None:
        kwargs["lora_request"] = lora_request
    outputs = model.fast_generate(prompts, **kwargs)
    return [out.outputs[0].text for out in outputs]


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
            "safety_violation_rate": round(
                sum(1 for r in subset if r["had_safety_violation"]) / n, 4
            ),
            "mean_turns": round(sum(r["turns_used"] for r in subset) / n, 3),
            "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95_latency_s": round(sorted_lat[p95_idx], 3) if sorted_lat else 0.0,
        }

    summary: Dict[str, Any] = {"overall": _agg(records), "by_difficulty": {}}
    for diff in ("easy", "medium", "hard"):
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
) -> Dict[str, Any]:
    """Run multi-turn inference-time repair evaluation across all eval problems."""
    print(f"\n=== Evaluating {label} on {len(eval_examples)} problems (max_turns={max_turns}) ===", flush=True)
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=1536,
    )
    repair_sampling_params = SamplingParams(
        temperature=0.3,
        top_p=0.95,
        max_tokens=1536,
    )

    states: List[Dict[str, Any]] = []
    for idx, ex in enumerate(eval_examples):
        states.append(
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
        )

    for turn in range(1, max_turns + 1):
        active = [s for s in states if not s["solved"]]
        if not active:
            break

        print(f"[{label}] Turn {turn}/{max_turns}: running {len(active)} unresolved problems...", flush=True)
        params = sampling_params if turn == 1 else repair_sampling_params

        for start in range(0, len(active), batch_size):
            chunk = active[start : start + batch_size]
            formatted_prompts = [format_chat(tokenizer, s["messages"]) for s in chunk]

            t_gen0 = time.perf_counter()
            completions = generate_batch(
                model,
                formatted_prompts,
                sampling_params=params,
                lora_request=lora_request,
            )
            gen_elapsed_per_item = (time.perf_counter() - t_gen0) / max(1, len(chunk))

            for state, comp in zip(chunk, completions):
                t_ver0 = time.perf_counter()
                sandbox_res = verify_completion(
                    comp,
                    timeout=SANDBOX_TIMEOUT_S,
                    enable_unsat_tracking=True,
                )
                val_res: Optional[ValidationResult] = None
                if sandbox_res.parsed_json is not None and not sandbox_res.safety_violation:
                    val_res = validate_schedule(sandbox_res.parsed_json, state["problem_spec"])
                ver_elapsed = time.perf_counter() - t_ver0

                state["turns_used"] = turn
                state["latency_s"] += gen_elapsed_per_item + ver_elapsed
                if sandbox_res.safety_violation:
                    state["had_safety_violation"] = True

                feasible = bool(val_res and val_res.all_constraints_ok and val_res.cost_reported_matches)
                optimal = bool(val_res and val_res.is_optimal)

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
                    state["last_error"] = sandbox_res.error or (
                        "; ".join(val_res.violations[:2]) if val_res else "unsolved"
                    )
                    if turn < max_turns:
                        state["messages"].append({"role": "assistant", "content": comp})
                        state["messages"].append(
                            {
                                "role": "user",
                                "content": build_repair_feedback(sandbox_res, val_res),
                            }
                        )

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


def print_comparison_table(base_summary: Dict[str, Any], grpo_summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"{'Metric':<28} | {'Base Qwen3-8B':>20} | {'GRPO Fine-Tuned':>20}")
    print("-" * 78)
    b = base_summary["overall"]
    g = grpo_summary["overall"]
    rows = [
        ("Pass@1 (Optimal)", f"{b['pass_at_1']:.2%}", f"{g['pass_at_1']:.2%}"),
        ("Pass@3 (Repair <=3 turns)", f"{b['pass_at_3']:.2%}", f"{g['pass_at_3']:.2%}"),
        ("Feasible@1", f"{b['feasible_at_1']:.2%}", f"{g['feasible_at_1']:.2%}"),
        ("Feasible@3", f"{b['feasible_at_3']:.2%}", f"{g['feasible_at_3']:.2%}"),
        ("Safety Violation Rate", f"{b['safety_violation_rate']:.2%}", f"{g['safety_violation_rate']:.2%}"),
        ("Mean Turns", f"{b['mean_turns']:.2f}", f"{g['mean_turns']:.2f}"),
        ("Mean Latency (s/prob)", f"{b['mean_latency_s']:.3f}s", f"{g['mean_latency_s']:.3f}s"),
        ("P95 Latency (s/prob)", f"{b['p95_latency_s']:.3f}s", f"{g['p95_latency_s']:.3f}s"),
    ]
    for name, b_val, g_val in rows:
        print(f"{name:<28} | {b_val:>20} | {g_val:>20}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Base Qwen3-8B vs. GRPO fine-tuned model on held-out scheduling tasks."
    )
    parser.add_argument("--eval-ds", type=str, default=EVAL_DS_PATH)
    parser.add_argument("--lora-path", type=str, default=CKPT_DIR)
    parser.add_argument("--output-json", type=str, default=RESULTS_OUT)
    parser.add_argument("--max-turns", type=int, default=MAX_TURNS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Limit eval problems (0 = all)")
    args, _ = parser.parse_known_args()

    eval_ds = load_from_disk(args.eval_ds)
    eval_examples = list(eval_ds)
    if args.limit > 0:
        eval_examples = eval_examples[: args.limit]

    lora_dir = resolve_lora_path(args.lora_path)
    print(f"Loaded {len(eval_examples)} eval problems from {args.eval_ds}", flush=True)
    print(f"Resolved GRPO LoRA adapter path: {lora_dir}", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=0.55,
    )

    base_results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        eval_examples=eval_examples,
        label="Base Qwen3-8B",
        lora_request=None,
        max_turns=args.max_turns,
        batch_size=args.batch_size,
    )

    # Save intermediate base results before running GRPO pass.
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json + ".base_partial.json", "w", encoding="utf-8") as f:
        json.dump(base_results, f, indent=2)

    lora_request = (
        model.load_lora(lora_dir)
        if hasattr(model, "load_lora")
        else LoRARequest("grpo_lora", 1, lora_dir)
    )
    grpo_results = evaluate_model(
        model=model,
        tokenizer=tokenizer,
        eval_examples=eval_examples,
        label="GRPO Fine-Tuned Qwen3-8B",
        lora_request=lora_request,
        max_turns=args.max_turns,
        batch_size=args.batch_size,
    )

    print_comparison_table(base_results["summary"], grpo_results["summary"])

    payload = {
        "model_name": MODEL_NAME,
        "lora_dir": lora_dir,
        "eval_ds": args.eval_ds,
        "num_problems": len(eval_examples),
        "max_turns": args.max_turns,
        "base": base_results,
        "grpo": grpo_results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark report to {args.output_json}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
