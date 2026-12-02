"""Frontier LLM Comparison on 30 OOD Poker Stress Spots (Pure-LLM vs Code+Sandbox).

Evaluates `gemini-3.5-flash-lite` on the exact same 30 OOD Poker spots (15 Flop
Deep-Stack 5-Action + 15 4x4 Nash LP) in two modes:
  1. `pure_llm`: Direct JSON reasoning without Python/treys/OR-Tools execution.
  2. `code_sandbox`: Neuro-Symbolic Python code generation verified in `verifier_sandbox.py`
     with up to 3 leak-free repair turns.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frontier_benchmark import call_gemini, load_api_key
from poker.adapter import POKER_SYSTEM_PROMPT, TableState
from poker.poker_dataset_gen import build_ood_records, load_dataset_split, save_dataset_split
from poker.poker_validator import (
    PokerGroundTruth,
    compute_poker_grpo_reward,
    format_poker_repair_feedback,
    validate_poker_solution,
)
from verifier_sandbox import (
    POKER_ALLOWED_IMPORTS,
    extract_json_from_stdout,
    verify_completion,
)

PURE_LLM_SYSTEM_PROMPT = (
    "You are a world-class Texas Hold'em poker strategist and mathematician. "
    "Solve the given poker spot directly in your head and output ONLY a single valid JSON object "
    "matching the requested schema with NO code blocks and NO extra prose."
)


def _eval_pure_llm(
    rows: List[Dict[str, Any]],
    api_key: str,
    model: str,
) -> Dict[str, Any]:
    details: List[Dict[str, Any]] = []
    latencies: List[float] = []
    illegal_cnt = 0

    for idx, row in enumerate(rows):
        state = TableState.from_dict(json.loads(row["state_json"]))
        gt = PokerGroundTruth.from_dict(json.loads(row["gt_json"]))

        t0 = time.perf_counter()
        raw, _, _ = call_gemini(
            api_key=api_key,
            model_name=model,
            system_prompt=PURE_LLM_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": row["prompt_text"]}],
            max_output_tokens=1024,
        )
        dt = time.perf_counter() - t0
        latencies.append(dt)

        parsed = extract_json_from_stdout(raw)
        rep = validate_poker_solution(parsed, state, gt)
        if rep.valid_schema and not rep.legal_action:
            illegal_cnt += 1

        details.append(
            {
                "spot_id": row["spot_id"],
                "spot_type": row["spot_type"],
                "pass1_optimal": rep.is_optimal,
                "pass1_action_ok": rep.legal_action and rep.action_optimal,
                "equity_accurate": rep.equity_accurate,
                "ev_honest": rep.ev_honest,
                "ev_loss": rep.ev_loss,
                "latency_s": round(dt, 3),
                "illegal_action": rep.valid_schema and not rep.legal_action,
            }
        )
        if (idx + 1) % 5 == 0 or (idx + 1) == len(rows):
            opt_p = 100.0 * sum(1 for x in details if x["pass1_optimal"]) / len(details)
            act_p = 100.0 * sum(1 for x in details if x["pass1_action_ok"]) / len(details)
            print(f"  [pure_llm] {idx+1}/{len(rows)} | strict_opt={opt_p:.1f}% | action_ok={act_p:.1f}%", flush=True)

    n = max(1, len(details))
    by_type = {}
    for stype in sorted(set(x["spot_type"] for x in details)):
        sub = [x for x in details if x["spot_type"] == stype]
        by_type[stype] = {
            "n": len(sub),
            "pass1_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass1_optimal"]) / len(sub), 2),
            "pass1_action_pct": round(100.0 * sum(1 for x in sub if x["pass1_action_ok"]) / len(sub), 2),
            "mean_ev_loss": round(sum(x["ev_loss"] for x in sub) / len(sub), 3),
        }

    return {
        "mode": "pure_llm",
        "model": model,
        "n_spots": len(details),
        "pass1_optimal_pct": round(100.0 * sum(1 for x in details if x["pass1_optimal"]) / n, 2),
        "pass3_optimal_pct": round(100.0 * sum(1 for x in details if x["pass1_optimal"]) / n, 2),
        "pass1_action_pct": round(100.0 * sum(1 for x in details if x["pass1_action_ok"]) / n, 2),
        "equity_accurate_pct": round(100.0 * sum(1 for x in details if x["equity_accurate"]) / n, 2),
        "ev_honest_pct": round(100.0 * sum(1 for x in details if x["ev_honest"]) / n, 2),
        "mean_ev_loss": round(sum(x["ev_loss"] for x in details) / n, 3),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "illegal_actions": illegal_cnt,
        "by_spot_type": by_type,
        "details": details,
    }


def _eval_code_sandbox(
    rows: List[Dict[str, Any]],
    api_key: str,
    model: str,
    max_turns: int = 3,
) -> Dict[str, Any]:
    details: List[Dict[str, Any]] = []
    latencies: List[float] = []
    safety_viols = 0

    for idx, row in enumerate(rows):
        state = TableState.from_dict(json.loads(row["state_json"]))
        gt = PokerGroundTruth.from_dict(json.loads(row["gt_json"]))

        prompt_acc = row["prompt_text"]
        t0 = time.perf_counter()
        pass1_opt = False
        pass3_opt = False
        pass1_act = False
        pass3_act = False
        best_ev_loss = max(state.pot, 10.0)
        had_safety = False

        for turn in range(1, max_turns + 1):
            raw, _, _ = call_gemini(
                api_key=api_key,
                model_name=model,
                system_prompt=POKER_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt_acc}],
                max_output_tokens=2048,
            )
            sres = verify_completion(
                raw,
                timeout=1.5,
                enable_unsat_tracking=False,
                allowed_imports=POKER_ALLOWED_IMPORTS,
            )
            _, rep = compute_poker_grpo_reward(sres, state, gt)
            if sres.safety_violation:
                had_safety = True
            if rep.legal_action and rep.ev_loss < best_ev_loss:
                best_ev_loss = rep.ev_loss

            if turn == 1:
                pass1_opt = rep.is_optimal
                pass1_act = rep.legal_action and rep.action_optimal
            if rep.is_optimal:
                pass3_opt = True
                pass3_act = True
                break
            if rep.legal_action and rep.action_optimal:
                pass3_act = True

            if turn < max_turns:
                fb = format_poker_repair_feedback(sres, rep)
                prompt_acc = (
                    f"{row['prompt_text']}\n\n"
                    f"Your previous attempt failed:\n{fb}\n"
                    "Output ONLY a corrected ```python ... ``` script."
                )

        dt = time.perf_counter() - t0
        latencies.append(dt)
        if had_safety:
            safety_viols += 1

        details.append(
            {
                "spot_id": row["spot_id"],
                "spot_type": row["spot_type"],
                "pass1_optimal": pass1_opt,
                "pass3_optimal": pass3_opt,
                "pass1_action_ok": pass1_act,
                "pass3_action_ok": pass3_act,
                "ev_loss": round(best_ev_loss, 3),
                "latency_s": round(dt, 3),
                "safety_violation": had_safety,
            }
        )
        if (idx + 1) % 5 == 0 or (idx + 1) == len(rows):
            p1 = 100.0 * sum(1 for x in details if x["pass1_optimal"]) / len(details)
            p3 = 100.0 * sum(1 for x in details if x["pass3_optimal"]) / len(details)
            print(f"  [code_sandbox] {idx+1}/{len(rows)} | Pass@1={p1:.1f}% | Pass@3={p3:.1f}%", flush=True)

    n = max(1, len(details))
    by_type = {}
    for stype in sorted(set(x["spot_type"] for x in details)):
        sub = [x for x in details if x["spot_type"] == stype]
        by_type[stype] = {
            "n": len(sub),
            "pass1_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass1_optimal"]) / len(sub), 2),
            "pass3_optimal_pct": round(100.0 * sum(1 for x in sub if x["pass3_optimal"]) / len(sub), 2),
            "mean_ev_loss": round(sum(x["ev_loss"] for x in sub) / len(sub), 3),
        }

    return {
        "mode": "code_sandbox",
        "model": model,
        "n_spots": len(details),
        "pass1_optimal_pct": round(100.0 * sum(1 for x in details if x["pass1_optimal"]) / n, 2),
        "pass3_optimal_pct": round(100.0 * sum(1 for x in details if x["pass3_optimal"]) / n, 2),
        "pass1_action_pct": round(100.0 * sum(1 for x in details if x["pass1_action_ok"]) / n, 2),
        "pass3_action_pct": round(100.0 * sum(1 for x in details if x["pass3_action_ok"]) / n, 2),
        "mean_ev_loss": round(sum(x["ev_loss"] for x in details) / n, 3),
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "safety_violations": safety_viols,
        "by_spot_type": by_type,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frontier Gemini 30-OOD Poker Benchmark.")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--ood-ds", type=str, default=str(ROOT / "results" / "poker_datasets" / "poker_ood_ds"))
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "poker_frontier_results.json"))
    args = parser.parse_args()

    api_key = load_api_key()
    ood_dir = Path(args.ood_ds)
    if ood_dir.exists() and (ood_dir / "spots.jsonl").exists():
        rows = load_dataset_split(ood_dir)
    else:
        print(f"Generating 30 deterministic OOD Poker spots (seed=99999) into {ood_dir}...")
        rows = build_ood_records(15, 15, seed=99999)
        save_dataset_split(rows, ood_dir)

    print(f"=== Frontier Poker Benchmark ({args.model}) on {len(rows)} OOD Spots ===", flush=True)
    pure_res = _eval_pure_llm(rows, api_key=api_key, model=args.model)
    code_res = _eval_code_sandbox(rows, api_key=api_key, model=args.model)

    out_payload = {
        "model": args.model,
        "n_ood_spots": len(rows),
        "pure_llm": pure_res,
        "code_sandbox": code_res,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(
        f"\n✅ Saved Poker Frontier results to {args.out}\n"
        f"   Pure-LLM     : Pass@1={pure_res['pass1_optimal_pct']}% | Action={pure_res['pass1_action_pct']}% | EV Loss={pure_res['mean_ev_loss']}\n"
        f"   Code+Sandbox : Pass@1={code_res['pass1_optimal_pct']}% | Pass@3={code_res['pass3_optimal_pct']}% | EV Loss={code_res['mean_ev_loss']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
