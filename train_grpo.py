"""GRPO training script for neuro-symbolic scheduling with Qwen3-8B + Unsloth + vLLM.

Loads Qwen/Qwen3-8B in 4-bit QLoRA with Unsloth fast_inference (vLLM), loads the
generated scheduling dataset from Google Drive (ordered easy -> medium -> hard
curriculum), wires up a ThreadPoolExecutor reward function executing generated
solvers in `verifier_sandbox.py` and grading them with `validator.py`, and trains
with GRPO saving checkpoints to Google Drive.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

# Ensure Colab `/content` and local script directory are importable.
_local_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
for _p in ("/content", _local_dir):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

# Unsloth MUST be imported before trl, transformers, and peft.
import unsloth  # noqa: E402, F401
from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402

from datasets import Dataset, load_from_disk  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from validator import compute_grpo_reward  # noqa: E402
from verifier_sandbox import verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
TRAIN_DS_PATH = "/content/drive/MyDrive/neuro_symbolic_train_ds"
OUTPUT_DIR = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts"
MAX_SEQ_LENGTH = 2560
MAX_PROMPT_LENGTH = 900
MAX_COMPLETION_LENGTH = 1536
LORA_RANK = 32
SANDBOX_TIMEOUT_S = 1.5
MAX_REWARD_WORKERS = 8

SYSTEM_PROMPT = (
    "You are an expert operations research engineer. "
    "Output ONLY a single self-contained ```python ... ``` code block with NO explanation "
    "or prose before or after it. Use `ortools.sat.python.cp_model` (preferred for speed) "
    "or `z3`. Only import from: z3, ortools, json, math, collections, itertools. "
    "The script must print ONLY a single JSON object to stdout: "
    '{"assignments": {"T0": "W0", ...}, "total_cost": <int>}.'
)

_STEP_COUNTER = 0


def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
        return str(first)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def _classify_outcome(sandbox_res: Any, info: Dict[str, Any]) -> str:
    if info["safety_violation"]:
        return "safety"
    if sandbox_res.extracted_code is None:
        return "no_code"
    if sandbox_res.syntax_error:
        return "syntax"
    if sandbox_res.timed_out:
        return "timeout"
    if sandbox_res.error:
        return "runtime"
    if sandbox_res.parsed_json is None:
        return "no_json"
    if info["is_optimal"]:
        return "opt"
    if info["all_constraints_ok"]:
        return "subopt"
    return "infeas"


def _grade_single(args: tuple[str, str]) -> tuple[float, Dict[str, Any], str]:
    completion_text, spec_json = args
    sandbox_res = verify_completion(
        completion_text,
        timeout=SANDBOX_TIMEOUT_S,
        enable_unsat_tracking=False,
    )
    reward, info = compute_grpo_reward(sandbox_res, spec_json)
    outcome = _classify_outcome(sandbox_res, info)
    return reward, info, outcome


def neuro_symbolic_reward_func(
    prompts: List[Any],
    completions: List[Any],
    problem_spec: List[str],
    **kwargs: Any,
) -> List[float]:
    """Parallelized GRPO reward function using ThreadPoolExecutor + spawned sandboxes.

    Reward formula:
      - Safety violation: -1.0
      - Otherwise: 0.2 * syntax + 0.5 * constraints + 0.3 * optimality
    """
    global _STEP_COUNTER
    _STEP_COUNTER += 1
    t0 = time.perf_counter()

    texts = [_extract_text(c) for c in completions]
    pairs = list(zip(texts, problem_spec))

    workers = min(MAX_REWARD_WORKERS, max(1, len(pairs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_grade_single, pairs))

    rewards = [r for r, _, _ in results]
    infos = [info for _, info, _ in results]
    outcomes = [out for _, _, out in results]

    n = max(1, len(rewards))
    mean_r = sum(rewards) / n
    syntax_rate = sum(1 for i in infos if i["syntax_score"] >= 1.0) / n
    feasible_rate = sum(1 for i in infos if i["all_constraints_ok"]) / n
    optimal_rate = sum(1 for i in infos if i["is_optimal"]) / n
    safety_cnt = sum(1 for i in infos if i["safety_violation"])
    elapsed = time.perf_counter() - t0

    counts = {
        k: outcomes.count(k)
        for k in ("opt", "subopt", "infeas", "runtime", "timeout", "no_code", "syntax", "no_json", "safety")
        if outcomes.count(k) > 0
    }
    print(
        f"[GRPO Step {_STEP_COUNTER:03d}] n={n} | mean_reward={mean_r:+.3f} | "
        f"syntax_ok={syntax_rate:.0%} | feasible={feasible_rate:.0%} | "
        f"optimal={optimal_rate:.0%} | safety={safety_cnt} | "
        f"breakdown={counts} | verify={elapsed:.2f}s",
        flush=True,
    )
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, "train_progress.jsonl"), "a", encoding="utf-8") as _f:
            _f.write(
                json.dumps(
                    {
                        "step": _STEP_COUNTER,
                        "mean_reward": round(mean_r, 4),
                        "syntax_ok": round(syntax_rate, 4),
                        "feasible": round(feasible_rate, 4),
                        "optimal": round(optimal_rate, 4),
                        "safety": safety_cnt,
                        "breakdown": counts,
                        "verify_s": round(elapsed, 3),
                        "timestamp": time.time(),
                    }
                )
                + "\n"
            )
    except Exception:
        pass
    return rewards


def format_prompt_for_model(tokenizer: Any, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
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


def build_curriculum_dataset(ds: Dataset, seed: int = 42) -> Dataset:
    """Order dataset easy -> medium -> hard, shuffling deterministically within each tier."""
    rng = random.Random(seed)
    rows = list(ds)
    ordered: List[Dict[str, Any]] = []
    for tier in ("easy", "medium", "hard"):
        tier_rows = [r for r in rows if r["difficulty"] == tier]
        rng.shuffle(tier_rows)
        ordered.extend(tier_rows)
    return Dataset.from_list(ordered)


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO training for neuro-symbolic scheduling.")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--train-ds", type=str, default=TRAIN_DS_PATH)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Loading {MODEL_NAME} in 4-bit QLoRA with Unsloth + vLLM...", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=0.52,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=LORA_RANK,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    print(f"Loading train dataset from {args.train_ds}...", flush=True)
    train_ds = load_from_disk(args.train_ds)
    use_curriculum = not args.no_curriculum
    if use_curriculum:
        train_ds = build_curriculum_dataset(train_ds, seed=args.seed)
        print("Applied curriculum ordering: easy -> medium -> hard.", flush=True)

    train_ds = train_ds.map(
        lambda ex: {"prompt": format_prompt_for_model(tokenizer, ex["prompt"])},
        desc="Applying chat template",
    )
    print(f"Loaded {len(train_ds)} training examples.", flush=True)

    grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    config_kwargs: Dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": 5e-6,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "warmup_steps": max(1, min(10, args.max_steps // 10)),
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "cosine",
        "optim": "paged_adamw_8bit",
        "logging_steps": 1,
        "bf16": is_bfloat16_supported(),
        "fp16": not is_bfloat16_supported(),
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "num_generations": 8,
        "max_prompt_length": MAX_PROMPT_LENGTH,
        "max_completion_length": MAX_COMPLETION_LENGTH,
        "max_steps": args.max_steps,
        "save_steps": args.save_steps,
        "save_total_limit": 4,
        "max_grad_norm": 0.1,
        "shuffle_dataset": not use_curriculum,
        "report_to": "none",
        "seed": args.seed,
    }
    filtered_kwargs = {k: v for k, v in config_kwargs.items() if k in grpo_params}
    training_args = GRPOConfig(**filtered_kwargs)

    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "reward_funcs": [neuro_symbolic_reward_func],
        "args": training_args,
        "train_dataset": train_ds,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)

    print(
        f"Starting {args.max_steps}-step GRPO training "
        f"(max_completion_length={MAX_COMPLETION_LENGTH}, curriculum={use_curriculum})...",
        flush=True,
    )
    t_start = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - t_start

    final_lora_dir = os.path.join(args.output_dir, "final_lora")
    if hasattr(model, "save_lora"):
        model.save_lora(final_lora_dir)
    else:
        model.save_pretrained(final_lora_dir)
    tokenizer.save_pretrained(final_lora_dir)

    print(
        f"{args.max_steps}-step GRPO training completed in {elapsed:.1f}s!\n"
        f"  Metrics: {train_result.metrics}\n"
        f"  Saved final LoRA adapter to: {final_lora_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
