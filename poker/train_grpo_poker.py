"""250-Step 3-Stage Curriculum GRPO Training for VeriSolve-RL Poker LoRA (`poker_v2`).

Trains a hot-swappable QLoRA adapter on `Qwen/Qwen3-8B` using Unsloth + vLLM with
exact mathematical rewards from `verifier_sandbox.py` (`POKER_ALLOWED_IMPORTS`) and
`poker/poker_validator.py` across Easy (River) -> Medium (Turn) -> Hard (Nash LP).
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
from pathlib import Path
from typing import Any, Dict, List

_local_dir = (
    os.path.dirname(os.path.abspath(__file__))
    if "__file__" in globals()
    else os.getcwd()
)
_parent_dir = os.path.dirname(_local_dir) if os.path.basename(_local_dir) == "poker" else _local_dir
for _p in ("/content", _parent_dir, _local_dir):
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

import unsloth  # noqa: E402, F401
from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: E402

from datasets import Dataset  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from poker.adapter import POKER_SYSTEM_PROMPT, TableState  # noqa: E402
from poker.poker_dataset_gen import load_dataset_split  # noqa: E402
from poker.poker_validator import PokerGroundTruth, compute_poker_grpo_reward  # noqa: E402
from verifier_sandbox import POKER_ALLOWED_IMPORTS, verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
TRAIN_DS_PATH = "/content/poker_train_ds"
OUTPUT_DIR = "/content/poker_v2_ckpts"
MAX_SEQ_LENGTH = 3072
MAX_PROMPT_LENGTH = 1280
MAX_COMPLETION_LENGTH = 1792
LORA_RANK = 32
SANDBOX_TIMEOUT_S = 1.5
MAX_REWARD_WORKERS = 8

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


def _classify_outcome(sandbox_res: Any, rep: Any) -> str:
    if sandbox_res.safety_violation:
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
    if not rep.valid_schema:
        return "bad_schema"
    if not rep.legal_action:
        return "illegal"
    if rep.is_optimal:
        return "opt"
    if rep.action_optimal:
        return "opt_dishonest"
    return "subopt"


def _grade_single(args: tuple[str, str, str]) -> tuple[float, Any, Any, str]:
    completion_text, state_json, gt_json = args
    state = TableState.from_dict(json.loads(state_json))
    gt = PokerGroundTruth.from_dict(json.loads(gt_json))
    sres = verify_completion(
        completion_text,
        timeout=SANDBOX_TIMEOUT_S,
        enable_unsat_tracking=False,
        allowed_imports=POKER_ALLOWED_IMPORTS,
    )
    reward, rep = compute_poker_grpo_reward(sres, state, gt)
    outcome = _classify_outcome(sres, rep)
    return reward, sres, rep, outcome


def poker_grpo_reward_func(
    prompts: List[Any],
    completions: List[Any],
    state_json: List[str],
    gt_json: List[str],
    difficulty: List[str] | None = None,
    **kwargs: Any,
) -> List[float]:
    """Parallelized verifiable Poker GRPO reward function with durable JSONL logging."""
    global _STEP_COUNTER
    _STEP_COUNTER += 1
    t0 = time.perf_counter()

    texts = [_extract_text(c) for c in completions]
    triples = list(zip(texts, state_json, gt_json))
    workers = min(MAX_REWARD_WORKERS, max(1, len(triples)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_grade_single, triples))

    rewards = [r for r, _, _, _ in results]
    sres_list = [sr for _, sr, _, _ in results]
    reps = [rp for _, _, rp, _ in results]
    outcomes = [oc for _, _, _, oc in results]

    n = max(1, len(rewards))
    mean_r = sum(rewards) / n
    syntax_rate = sum(1 for sr in sres_list if sr.success) / n
    legal_rate = sum(1 for rp in reps if rp.legal_action) / n
    honest_rate = sum(1 for rp in reps if rp.equity_accurate and rp.ev_honest) / n
    optimal_rate = sum(1 for rp in reps if rp.is_optimal) / n
    safety_cnt = sum(1 for sr in sres_list if sr.safety_violation)
    elapsed = time.perf_counter() - t0
    tier_str = difficulty[0] if difficulty else "?"

    counts = {
        k: outcomes.count(k)
        for k in (
            "opt",
            "opt_dishonest",
            "subopt",
            "illegal",
            "bad_schema",
            "runtime",
            "timeout",
            "no_code",
            "syntax",
            "no_json",
            "safety",
        )
        if outcomes.count(k) > 0
    }
    print(
        f"[Poker-GRPO Step {_STEP_COUNTER:03d}] tier={tier_str:<6} | mean_reward={mean_r:+.3f} | "
        f"syntax_ok={syntax_rate:.0%} | honest={honest_rate:.0%} | optimal={optimal_rate:.0%} | "
        f"safety={safety_cnt} | breakdown={counts} | verify={elapsed:.2f}s",
        flush=True,
    )
    try:
        os.makedirs(os.path.dirname(_PROGRESS_FILE), exist_ok=True)
        with open(_PROGRESS_FILE, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "step": _STEP_COUNTER,
                        "tier": tier_str,
                        "mean_reward": round(mean_r, 4),
                        "syntax_ok": round(syntax_rate, 4),
                        "legal": round(legal_rate, 4),
                        "honest": round(honest_rate, 4),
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
        {"role": "system", "content": POKER_SYSTEM_PROMPT},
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


def build_3stage_curriculum(rows: List[Dict[str, Any]], total_steps: int = 250, seed: int = 101) -> Dataset:
    """Build Easy (24%) -> Medium (38%) -> Hard (38%) curriculum with periodic replay."""
    rng = random.Random(seed)
    easy = [r for r in rows if r["difficulty"] == "easy"]
    medium = [r for r in rows if r["difficulty"] == "medium"]
    hard = [r for r in rows if r["difficulty"] == "hard"]
    rng.shuffle(easy)
    rng.shuffle(medium)
    rng.shuffle(hard)

    if total_steps <= 20:
        # Dry run: mix easy, medium, hard right away so we verify all 3 tiers immediately!
        s1 = max(2, total_steps // 3)
        s2 = max(2, total_steps // 3)
        s3 = max(1, total_steps - s1 - s2)
    else:
        s1 = max(20, int(round(total_steps * 0.24)))  # 60 easy for 250
        s2 = max(30, int(round(total_steps * 0.38)))  # 95 medium (+ easy replay)
        s3 = max(30, total_steps - s1 - s2)           # 95 hard (+ med replay)

    ordered: List[Dict[str, Any]] = []
    ordered.extend(easy[:s1])

    m_i, e_i = 0, s1
    for s in range(s2):
        if (s + 1) % 15 == 0 and e_i < len(easy):
            ordered.append(easy[e_i])
            e_i += 1
        elif m_i < len(medium):
            ordered.append(medium[m_i])
            m_i += 1

    h_i = 0
    for s in range(s3):
        if (s + 1) % 15 == 0 and m_i < len(medium):
            ordered.append(medium[m_i])
            m_i += 1
        elif h_i < len(hard):
            ordered.append(hard[h_i])
            h_i += 1

    ordered.extend(hard[h_i:])
    ordered.extend(medium[m_i:])
    ordered.extend(easy[e_i:])
    return Dataset.from_list(ordered)


def main() -> None:
    global _PROGRESS_FILE, _STEP_COUNTER
    parser = argparse.ArgumentParser(description="VeriSolve-RL 3-Stage Curriculum Poker GRPO.")
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--train-ds", type=str, default=TRAIN_DS_PATH)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--resume-checkpoint", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=101)
    args, _ = parser.parse_known_args()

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
            print(f"Auto-resuming Poker GRPO from {resume_path}", flush=True)
        else:
            resume_path = ""
    args.resume_checkpoint = resume_path

    _STEP_COUNTER = int(os.path.basename(resume_path).split("-")[-1]) if resume_path else 0

    import torch as _torch
    vram_gb = _torch.cuda.get_device_properties(0).total_memory / 1e9 if _torch.cuda.is_available() else 22.0
    vllm_util = 0.60 if vram_gb >= 35.0 else 0.52
    print(f"Loading {MODEL_NAME} 4-bit QLoRA + vLLM (VRAM={vram_gb:.1f}GB, util={vllm_util})...", flush=True)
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

    print(f"Loading Poker train dataset from {args.train_ds}...", flush=True)
    raw_rows = load_dataset_split(Path(args.train_ds))
    train_ds = build_3stage_curriculum(raw_rows, total_steps=args.max_steps, seed=args.seed)
    first_n = [train_ds[i]["difficulty"] for i in range(min(args.max_steps, len(train_ds)))]
    print(
        f"Built 3-Stage Poker Curriculum (first {args.max_steps} steps): "
        f"{ {t: first_n.count(t) for t in ('easy', 'medium', 'hard')} }",
        flush=True,
    )

    train_ds = train_ds.map(
        lambda ex: {"prompt": format_prompt_for_model(tokenizer, ex["prompt_text"])},
        desc="Formatting poker prompts",
    )

    grpo_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    config_kwargs: Dict[str, Any] = {
        "output_dir": args.output_dir,
        "learning_rate": args.learning_rate,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "warmup_steps": min(10, max(2, args.max_steps // 10)),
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
        "shuffle_dataset": False,
        "report_to": "none",
        "seed": args.seed,
    }
    training_args = GRPOConfig(**{k: v for k, v in config_kwargs.items() if k in grpo_params})

    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "reward_funcs": [poker_grpo_reward_func],
        "args": training_args,
        "train_dataset": train_ds,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    print(f"Starting {args.max_steps}-step Poker GRPO training (lr={args.learning_rate})...", flush=True)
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
        f"Poker GRPO ({args.max_steps} steps) finished in {elapsed:.1f}s!\n"
        f"  Metrics: {train_result.metrics}\n"
        f"  Saved final Poker LoRA to: {final_lora_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
