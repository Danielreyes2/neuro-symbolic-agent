"""Poker Benchmark + Live 4-Bot HUNL Arena Evaluation on Colab L4.

Evaluates `v0 Base Qwen/Qwen3-8B` vs `poker_v2 GRPO LoRA` using native vLLM
`LoRARequest` on:
  1. 150 held-out eval spots (50 Easy River, 50 Medium Turn, 50 Hard Nash LP)
  2. 30 OOD Stress Test spots (15 Flop Deep-Stack 5-Action + 15 4x4 Nash LP)
  3. Live 4-Bot HUNL Arena Matches (40 hands each: 10 hands x 4 bots) measuring
     real `BB/100`, win rate, illegal move rate, and P50/P95 decision latency!
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from unsloth import FastLanguageModel  # noqa: E402
from vllm import SamplingParams  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402

from poker.adapter import POKER_SYSTEM_PROMPT, TableState, build_poker_prompt  # noqa: E402
from poker.arena import (  # noqa: E402
    HUNLEngine,
    HandState,
    hand_to_table_state,
    run_arena_match,
)
from poker.poker_dataset_gen import load_dataset_split  # noqa: E402
from poker.poker_validator import (  # noqa: E402
    PokerGroundTruth,
    compute_poker_grpo_reward,
    format_poker_repair_feedback,
)
from verifier_sandbox import POKER_ALLOWED_IMPORTS, verify_completion  # noqa: E402

MODEL_NAME = "Qwen/Qwen3-8B"
MAX_SEQ_LENGTH = 5120
MAX_COMPLETION_TOKENS = 1536
LORA_RANK = 32
MAX_TURNS = 3


def _render_chat(tokenizer: Any, messages: List[Dict[str, str]]) -> str:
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


def _generate_one(
    model: Any,
    tokenizer: Any,
    messages: List[Dict[str, str]],
    sampling_params: SamplingParams,
    lora_request: Optional[LoRARequest] = None,
) -> str:
    prompt_str = _render_chat(tokenizer, messages)
    kwargs: Dict[str, Any] = {"sampling_params": sampling_params}
    if lora_request is not None:
        kwargs["lora_request"] = lora_request
    outs = model.fast_generate([prompt_str], **kwargs)
    return outs[0].outputs[0].text


def evaluate_dataset_split(
    model: Any,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    label: str,
    lora_request: Optional[LoRARequest] = None,
    max_turns: int = MAX_TURNS,
) -> Dict[str, Any]:
    """Run multi-turn (<=3) leak-free repair benchmark on a poker split."""
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_COMPLETION_TOKENS)
    per_spot: List[Dict[str, Any]] = []
    latencies: List[float] = []
    safety_viols = 0
    illegal_cnt = 0

    t_all = time.perf_counter()
    for idx, row in enumerate(rows):
        state = TableState.from_dict(json.loads(row["state_json"]))
        gt = PokerGroundTruth.from_dict(json.loads(row["gt_json"]))

        messages = [
            {"role": "system", "content": POKER_SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt_text"]},
        ]

        t0 = time.perf_counter()
        pass1_opt = False
        passk_opt = False
        pass1_action_ok = False
        passk_action_ok = False
        best_reward = -1.0
        best_ev_loss = max(state.pot, 10.0)
        turns_used = 0
        had_safety = False
        had_illegal = False

        for turn in range(1, max_turns + 1):
            turns_used = turn
            # Context-pruning guard on Turn 3 so prompt never exceeds MAX_SEQ_LENGTH
            if turn == 3 and len(messages) > 4:
                messages = [messages[0], messages[1], messages[-2], messages[-1]]

            completion = _generate_one(model, tokenizer, messages, sampling, lora_request=lora_request)
            sres = verify_completion(
                completion,
                timeout=1.5,
                enable_unsat_tracking=False,
                allowed_imports=POKER_ALLOWED_IMPORTS,
            )
            rew, rep = compute_poker_grpo_reward(sres, state, gt)

            if sres.safety_violation:
                had_safety = True
            if rep.valid_schema and not rep.legal_action:
                had_illegal = True
            if rew > best_reward:
                best_reward = rew
            if rep.legal_action and rep.ev_loss < best_ev_loss:
                best_ev_loss = rep.ev_loss

            if turn == 1:
                pass1_opt = rep.is_optimal
                pass1_action_ok = rep.legal_action and rep.action_optimal

            if rep.is_optimal:
                passk_opt = True
                passk_action_ok = True
                break
            if rep.legal_action and rep.action_optimal:
                passk_action_ok = True

            if turn < max_turns:
                fb = format_poker_repair_feedback(sres, rep)
                messages.append({"role": "assistant", "content": completion})
                messages.append({"role": "user", "content": fb})

        dt = time.perf_counter() - t0
        latencies.append(dt)
        if had_safety:
            safety_viols += 1
        if had_illegal:
            illegal_cnt += 1

        per_spot.append(
            {
                "spot_id": row["spot_id"],
                "difficulty": row["difficulty"],
                "spot_type": row["spot_type"],
                "pass1_optimal": pass1_opt,
                "pass3_optimal": passk_opt,
                "pass1_action_ok": pass1_action_ok,
                "pass3_action_ok": passk_action_ok,
                "best_reward": round(best_reward, 4),
                "ev_loss": round(best_ev_loss, 3),
                "turns": turns_used,
                "latency_s": round(dt, 3),
                "safety_violation": had_safety,
                "illegal_action": had_illegal,
            }
        )
        if (idx + 1) % 15 == 0 or (idx + 1) == len(rows):
            p1 = 100.0 * sum(1 for x in per_spot if x["pass1_optimal"]) / len(per_spot)
            p3 = 100.0 * sum(1 for x in per_spot if x["pass3_optimal"]) / len(per_spot)
            print(
                f"  [{label}] {idx+1}/{len(rows)} | Pass@1={p1:.1f}% | Pass@3={p3:.1f}% | "
                f"med_lat={statistics.median(latencies):.2f}s",
                flush=True,
            )

    n = max(1, len(per_spot))
    by_tier: Dict[str, Any] = {}
    for tier in sorted(set(x["difficulty"] for x in per_spot)):
        sub = [x for x in per_spot if x["difficulty"] == tier]
        by_tier[tier] = {
            "n": len(sub),
            "pass1_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass1_optimal"]) / len(sub), 2),
            "pass3_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass3_optimal"]) / len(sub), 2),
            "pass1_action_pct": round(100.0 * sum(1 for x in sub if x["pass1_action_ok"]) / len(sub), 2),
            "mean_ev_loss": round(sum(x["ev_loss"] for x in sub) / len(sub), 3),
        }

    by_spot_type: Dict[str, Any] = {}
    for stype in sorted(set(x["spot_type"] for x in per_spot)):
        sub = [x for x in per_spot if x["spot_type"] == stype]
        by_spot_type[stype] = {
            "n": len(sub),
            "pass1_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass1_optimal"]) / len(sub), 2),
            "pass3_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass3_optimal"]) / len(sub), 2),
            "mean_ev_loss": round(sum(x["ev_loss"] for x in sub) / len(sub), 3),
        }

    return {
        "model": label,
        "n_spots": len(per_spot),
        "pass1_optimal_pct": round(100.0 * sum(1 for x in per_spot if x["pass1_optimal"]) / n, 2),
        "pass3_optimal_pct": round(100.0 * sum(1 for x in per_spot if x["pass3_optimal"]) / n, 2),
        "pass1_action_pct": round(100.0 * sum(1 for x in per_spot if x["pass1_action_ok"]) / n, 2),
        "pass3_action_pct": round(100.0 * sum(1 for x in per_spot if x["pass3_action_ok"]) / n, 2),
        "mean_reward": round(sum(x["best_reward"] for x in per_spot) / n, 4),
        "mean_ev_loss": round(sum(x["ev_loss"] for x in per_spot) / n, 3),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "safety_violations": safety_viols,
        "illegal_actions": illegal_cnt,
        "total_time_s": round(time.perf_counter() - t_all, 1),
        "by_tier": by_tier,
        "by_spot_type": by_spot_type,
        "details": per_spot,
    }


def make_llm_arena_policy(
    model: Any,
    tokenizer: Any,
    lora_request: Optional[LoRARequest],
) -> Any:
    """Create a live HUNL Arena decision function powered by Qwen3-8B (+ LoRA) + Sandbox."""
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1024)

    def _decide(hand: HandState, player: str, opp_style: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        state = hand_to_table_state(hand, player=player, opp_style=opp_style)
        prompt = build_poker_prompt(state)
        messages = [
            {"role": "system", "content": POKER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        completion = _generate_one(model, tokenizer, messages, sampling, lora_request=lora_request)
        sres = verify_completion(
            completion,
            timeout=1.5,
            enable_unsat_tracking=False,
            allowed_imports=POKER_ALLOWED_IMPORTS,
        )
        dt = time.perf_counter() - t0
        if sres.success and isinstance(sres.parsed_json, dict):
            act = sres.parsed_json.get("action")
            if act in state.legal_actions:
                return {
                    "action": act,
                    "equity": float(sres.parsed_json.get("equity", 0.5)),
                    "latency_s": dt,
                    "verified": True,
                }
        # Fallback to safe legal passive action if LLM failed to emit valid verified code
        legal = state.legal_actions
        fallback_act = "check" if "check" in legal else ("fold" if "fold" in legal else legal[0])
        return {"action": fallback_act, "equity": 0.5, "latency_s": dt, "verified": False}

    return _decide


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v0 Base vs poker_v2 GRPO + Live 4-Bot Arena.")
    parser.add_argument("--eval-ds", type=str, default="/content/poker_eval_ds")
    parser.add_argument("--ood-ds", type=str, default="/content/poker_ood_ds")
    parser.add_argument("--lora-dir", type=str, default="/content/poker_v2_ckpts/final_lora")
    parser.add_argument("--out-bench", type=str, default="/content/poker_benchmark_results.json")
    parser.add_argument("--out-arena", type=str, default="/content/poker_arena_results.json")
    parser.add_argument("--arena-hands-per-bot", type=int, default=10)
    args, _ = parser.parse_known_args()

    print(f"Loading {MODEL_NAME} 4-bit + vLLM (MAX_SEQ_LENGTH={MAX_SEQ_LENGTH})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=True,
        max_lora_rank=LORA_RANK,
        gpu_memory_utilization=0.55,
    )

    lora_req: Optional[LoRARequest] = None
    if os.path.exists(os.path.join(args.lora_dir, "adapter_model.safetensors")):
        lora_req = LoRARequest("poker_v2", 1, args.lora_dir)
        print(f"Prepared vLLM LoRARequest from {args.lora_dir}", flush=True)
    else:
        print(f"WARNING: Poker LoRA not found at {args.lora_dir}; evaluating Base only.", flush=True)

    eval_rows = load_dataset_split(Path(args.eval_ds))
    ood_rows = load_dataset_split(Path(args.ood_ds))

    bench_results: Dict[str, Any] = {"eval_150": {}, "ood_30": {}}

    print("\n=== Evaluating v0 Base Qwen3-8B on 150 Held-Out Poker Spots ===", flush=True)
    bench_results["eval_150"]["v0_base"] = evaluate_dataset_split(
        model, tokenizer, eval_rows, label="v0_base", lora_request=None
    )
    print("\n=== Evaluating v0 Base Qwen3-8B on 30 OOD Poker Stress Spots ===", flush=True)
    bench_results["ood_30"]["v0_base"] = evaluate_dataset_split(
        model, tokenizer, ood_rows, label="v0_base_ood", lora_request=None
    )

    if lora_req is not None:
        print("\n=== Evaluating poker_v2 GRPO LoRA on 150 Held-Out Poker Spots ===", flush=True)
        bench_results["eval_150"]["poker_v2"] = evaluate_dataset_split(
            model, tokenizer, eval_rows, label="poker_v2", lora_request=lora_req
        )
        print("\n=== Evaluating poker_v2 GRPO LoRA on 30 OOD Poker Stress Spots ===", flush=True)
        bench_results["ood_30"]["poker_v2"] = evaluate_dataset_split(
            model, tokenizer, ood_rows, label="poker_v2_ood", lora_request=lora_req
        )

    with open(args.out_bench, "w", encoding="utf-8") as f:
        json.dump(bench_results, f, indent=2)
    print(f"\nSaved Poker benchmark results to {args.out_bench}", flush=True)

    # Live 4-Bot HUNL Arena Matches (40 hands per agent: 10 hands x 4 bots)
    arena_results: Dict[str, Any] = {}
    print(f"\n=== Running Live 4-Bot HUNL Arena ({args.arena_hands_per_bot} hands/bot): v0 Base ===", flush=True)
    arena_results["v0_base"] = run_arena_match(
        agent_name="v0_base_qwen3_8b",
        decision_fn=make_llm_arena_policy(model, tokenizer, lora_request=None),
        hands_per_bot=args.arena_hands_per_bot,
        seed=2026,
    )
    print(
        f"  v0 Base Arena: {arena_results['v0_base']['overall_bb_per_100']:+.1f} BB/100 | "
        f"P50={arena_results['v0_base']['p50_latency_s']:.2f}s",
        flush=True,
    )

    if lora_req is not None:
        print(f"\n=== Running Live 4-Bot HUNL Arena ({args.arena_hands_per_bot} hands/bot): poker_v2 GRPO ===", flush=True)
        arena_results["poker_v2"] = run_arena_match(
            agent_name="poker_v2_grpo_lora",
            decision_fn=make_llm_arena_policy(model, tokenizer, lora_request=lora_req),
            hands_per_bot=args.arena_hands_per_bot,
            seed=2026,
        )
        print(
            f"  poker_v2 Arena: {arena_results['poker_v2']['overall_bb_per_100']:+.1f} BB/100 | "
            f"P50={arena_results['poker_v2']['p50_latency_s']:.2f}s",
            flush=True,
        )

    with open(args.out_arena, "w", encoding="utf-8") as f:
        json.dump(arena_results, f, indent=2)
    print(f"Saved Live HUNL Arena results to {args.out_arena}", flush=True)


if __name__ == "__main__":
    main()
