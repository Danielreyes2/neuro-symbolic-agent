"""Stage 2+3 Curriculum GRPO training: resume from v1 LoRA on Medium -> Hard tiers.

Loads Qwen/Qwen3-8B in 4-bit QLoRA with Unsloth + vLLM, initializes LoRA weights
from v1's `/content/drive/MyDrive/neuro_symbolic_grpo_ckpts/final_lora`, builds a
300-step Medium -> Hard curriculum with gentle easy/medium replay to prevent
forgetting, and saves checkpoints + per-step metrics to
`/content/drive/MyDrive/neuro_symbolic_grpo_ckpts_v2`.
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

_local_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
for _p in ("/content", _local_dir):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import unsloth  # noqa: E402, F401
from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402

from datasets import Dataset, load_from_disk  # noqa: E402
from peft import set_peft_model_state_dict  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from validator import compute_grpo_reward  # noqa: E402
from verifier_sandbox import verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
TRAIN_DS_PATH = "/content/drive/MyDrive/neuro_symbolic_train_ds"
INIT_LORA_PATH = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts/final_lora"
OUTPUT_DIR = "/content/drive/MyDrive/neuro_symbolic_grpo_ckpts_v2"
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
_PROGRESS_FILE = os.path.join(OUTPUT_DIR, "train_progress.jsonl")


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
    difficulty: List[str] | None = None,
    **kwargs: Any,
) -> List[float]:
    """Parallelized GRPO reward function with per-step Drive logging."""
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
    tier_str = difficulty[0] if difficulty else "?"

    counts = {
        k: outcomes.count(k)
        for k in ("opt", "subopt", "infeas", "runtime", "timeout", "no_code", "syntax", "no_json", "safety")
        if outcomes.count(k) > 0
    }
    print(
        f"[GRPO-v2 Step {_STEP_COUNTER:03d}] tier={tier_str:<6} | mean_reward={mean_r:+.3f} | "
        f"syntax_ok={syntax_rate:.0%} | feasible={feasible_rate:.0%} | "
        f"optimal={optimal_rate:.0%} | safety={safety_cnt} | "
        f"breakdown={counts} | verify={elapsed:.2f}s",
        flush=True,
    )
    try:
        os.makedirs(os.path.dirname(_PROGRESS_FILE), exist_ok=True)
        with open(_PROGRESS_FILE, "a", encoding="utf-8") as _f:
            _f.write(
                json.dumps(
                    {
                        "step": _STEP_COUNTER,
                        "tier": tier_str,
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


def build_full_3stage_curriculum(ds: Dataset, total_steps: int = 250, seed: int = 101) -> Dataset:
    """Build Easy (24%) -> Medium (38%) -> Hard (38%) curriculum with gentle replay."""
    rng = random.Random(seed)
    rows = list(ds)
    easy = [r for r in rows if r["difficulty"] == "easy"]
    medium = [r for r in rows if r["difficulty"] == "medium"]
    hard = [r for r in rows if r["difficulty"] == "hard"]
    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    s1 = max(20, int(round(total_steps * 0.24)))  # 60 for 250
    s2 = max(30, int(round(total_steps * 0.38)))  # 95 for 250
    s3 = max(30, total_steps - s1 - s2)           # 95 for 250

    ordered: List[Dict[str, Any]] = []
    # Stage 1: easy
    ordered.extend(easy[:s1])

    # Stage 2: medium + easy replay every 15th step
    m_i, e_i = 0, s1
    for s in range(s2):
        if (s + 1) % 15 == 0 and e_i < len(easy):
            ordered.append(easy[e_i])
            e_i += 1
        else:
            ordered.append(medium[m_i])
            m_i += 1

    # Stage 3: hard + medium replay every 15th step
    h_i = 0
    for s in range(s3):
        if (s + 1) % 15 == 0 and m_i < len(medium):
            ordered.append(medium[m_i])
            m_i += 1
        else:
            ordered.append(hard[h_i])
            h_i += 1

    ordered.extend(hard[h_i:])
    ordered.extend(medium[m_i:])
    ordered.extend(easy[e_i:])
    return Dataset.from_list(ordered)


def build_stage23_curriculum(ds: Dataset, seed: int = 101) -> Dataset:
    """Build 300-prompt Stage 2 (Medium + Easy replay) -> Stage 3 (Hard + Medium replay) curriculum."""
    rng = random.Random(seed)
    rows = list(ds)
    easy = [r for r in rows if r["difficulty"] == "easy"]
    medium = [r for r in rows if r["difficulty"] == "medium"]
    hard = [r for r in rows if r["difficulty"] == "hard"]
    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    ordered: List[Dict[str, Any]] = []

    # Stage 2 (150 steps): 140 medium + 10 easy replay (every 15th step)
    med_stage2 = medium[:140]
    easy_replay = easy[:10]
    m_idx = 0
    e_idx = 0
    for step_idx in range(150):
        if (step_idx + 1) % 15 == 0 and e_idx < len(easy_replay):
            ordered.append(easy_replay[e_idx])
            e_idx += 1
        else:
            ordered.append(med_stage2[m_idx])
            m_idx += 1

    # Stage 3 (150 steps): 140 hard + 10 medium replay (every 15th step)
    hard_stage3 = hard[:140]
    med_replay = medium[140:150]
    h_idx = 0
    mr_idx = 0
    for step_idx in range(150):
        if (step_idx + 1) % 15 == 0 and mr_idx < len(med_replay):
            ordered.append(med_replay[mr_idx])
            mr_idx += 1
        else:
            ordered.append(hard_stage3[h_idx])
            h_idx += 1

    # Append remaining problems as buffer in case max_steps > 300
    ordered.extend(hard[140:])
    ordered.extend(medium[150:])
    ordered.extend(easy[10:])
    return Dataset.from_list(ordered)


def load_init_lora_weights(model: Any, lora_dir: str) -> None:
    """Load safetensors LoRA adapter weights from v1 into the newly wrapped PEFT model."""
    st_path = os.path.join(lora_dir, "adapter_model.safetensors")
    if not os.path.exists(st_path):
        raise FileNotFoundError(f"Expected LoRA weights at {st_path}")
    lora_b_before = sum(
        float(p.detach().float().norm().item())
        for n, p in model.named_parameters()
        if "lora_B" in n
    )
    state_dict = load_file(st_path, device="cpu")
    incompatible = set_peft_model_state_dict(model, state_dict)
    unexpected = getattr(incompatible, "unexpected_keys", [])
    lora_b_after = sum(
        float(p.detach().float().norm().item())
        for n, p in model.named_parameters()
        if "lora_B" in n
    )
    print(
        f"Loaded v1 LoRA weights from {st_path} "
        f"(tensors={len(state_dict)}, unexpected={len(unexpected)}, "
        f"lora_B_norm: {lora_b_before:.4f} -> {lora_b_after:.4f})",
        flush=True,
    )
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA keys while loading v1 weights: {unexpected[:10]}")
    if lora_b_after <= 0.0:
        raise RuntimeError("LoRA B weights remained zero after loading v1 adapter!")


def main() -> None:
    global _PROGRESS_FILE, _STEP_COUNTER
    parser = argparse.ArgumentParser(description="Stage 2+3 Medium->Hard GRPO training (v2).")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--init-lora", type=str, default=INIT_LORA_PATH)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--train-ds", type=str, default=TRAIN_DS_PATH)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    parser.add_argument("--resume-checkpoint", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=101)
    args, _ = parser.parse_known_args()

    # Fallback cleanly to local /content paths when Drive is not mounted.
    if not os.path.exists(args.train_ds) and os.path.exists("/content/neuro_symbolic_train_ds"):
        args.train_ds = "/content/neuro_symbolic_train_ds"
    if args.output_dir.startswith("/content/drive") and not os.path.exists("/content/drive/MyDrive"):
        args.output_dir = "/content/v2_ckpts"

    has_init_lora = os.path.exists(os.path.join(args.init_lora, "adapter_model.safetensors"))
    if args.learning_rate <= 0:
        args.learning_rate = 3e-6 if has_init_lora else 5e-6
    if args.max_steps <= 0:
        args.max_steps = 300 if has_init_lora else 250

    os.makedirs(args.output_dir, exist_ok=True)
    _PROGRESS_FILE = os.path.join(args.output_dir, "train_progress.jsonl")

    resume_path = args.resume_checkpoint
    if resume_path == "auto":
        ckpts = [
            d
            for d in os.listdir(args.output_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(args.output_dir, d))
        ]
        if ckpts:
            ckpts.sort(key=lambda name: int(name.split("-")[-1]))
            resume_path = os.path.join(args.output_dir, ckpts[-1])
            print(f"Auto-resuming v2 training from latest checkpoint: {resume_path}", flush=True)
        else:
            resume_path = ""
    args.resume_checkpoint = resume_path

    _STEP_COUNTER = 0
    if args.resume_checkpoint:
        ckpt_step = int(os.path.basename(args.resume_checkpoint).split("-")[-1])
        _STEP_COUNTER = ckpt_step
        print(f"Starting step counter from resumed checkpoint step {ckpt_step}.", flush=True)

    import torch as _torch
    vram_gb = _torch.cuda.get_device_properties(0).total_memory / 1e9 if _torch.cuda.is_available() else 22.0
    vllm_util = 0.60 if vram_gb >= 35.0 else 0.52
    print(f"Loading {MODEL_NAME} in 4-bit QLoRA with Unsloth + vLLM (VRAM={vram_gb:.1f}GB, util={vllm_util})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=vllm_util,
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

    if not args.resume_checkpoint and has_init_lora:
        load_init_lora_weights(model, args.init_lora)

    print(f"Loading train dataset from {args.train_ds}...", flush=True)
    train_ds = load_from_disk(args.train_ds)
    if has_init_lora:
        train_ds = build_stage23_curriculum(train_ds, seed=args.seed)
        stage_desc = "Stage 2->3 (Medium->Hard from v1)"
    else:
        train_ds = build_full_3stage_curriculum(train_ds, total_steps=args.max_steps, seed=args.seed)
        stage_desc = "Full 3-Stage (Easy->Medium->Hard)"
    first_n = [train_ds[i]["difficulty"] for i in range(min(args.max_steps, len(train_ds)))]
    tier_summary = {t: first_n.count(t) for t in ("easy", "medium", "hard")}
    print(f"Built {stage_desc} curriculum (first {args.max_steps} steps): {tier_summary}", flush=True)

    train_ds = train_ds.map(
        lambda ex: {"prompt": format_prompt_for_model(tokenizer, ex["prompt"])},
        desc="Applying chat template",
    )

    grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    config_kwargs: Dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "warmup_steps": 10,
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
        "save_total_limit": 6,
        "max_grad_norm": 0.1,
        "shuffle_dataset": False,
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
        f"Starting {args.max_steps}-step Stage 2+3 GRPO training (lr={args.learning_rate})...",
        flush=True,
    )
    t_start = time.perf_counter()
    if args.resume_checkpoint:
        train_result = trainer.train(resume_from_checkpoint=args.resume_checkpoint)
    else:
        train_result = trainer.train()
    elapsed = time.perf_counter() - t_start

    final_lora_dir = os.path.join(args.output_dir, "final_lora")
    if hasattr(model, "save_lora"):
        model.save_lora(final_lora_dir)
    else:
        model.save_pretrained(final_lora_dir)
    tokenizer.save_pretrained(final_lora_dir)

    print(
        f"{args.max_steps}-step Stage 2+3 GRPO training completed in {elapsed:.1f}s!\n"
        f"  Metrics: {train_result.metrics}\n"
        f"  Saved final LoRA adapter to: {final_lora_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
