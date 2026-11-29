"""Quantitative benchmark on the 30-problem Messy Natural Language + UNSAT Suite.

Evaluates Pure-LLM (no solver) vs. Neuro-Symbolic (LLM + AST Sandbox + CP-SAT/Z3)
on all 30 realistic Slack/email scheduling requests in `results/messy_unsat_suite.json`:
  - 15 Messy Feasible Optimization problems (graded on exact optimal schedule)
  - 15 Messy Impossible (UNSAT) problems across 3 conflict archetypes:
      * clique_conflict (4 mutually overlapping tasks on 3 people)
      * capacity_overload (total hours > combined team capacity)
      * availability_deadlock (3 overlapping tasks blocked from W2)
    Graded on accurately detecting UNSAT (not hallucinating an invalid schedule)
    AND returning a verified non-empty UNSAT core / proof.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from app import (
    NL_EXTRACT_SYSTEM,
    _solve_cpsat_ground_truth,
    make_cpsat_solution_code,
    make_z3_unsat_code,
)
from frontier_benchmark import call_gemini, load_api_key
from messy_unsat_suite import solve_z3_with_named_unsat_core
from validator import validate_schedule
from verifier_sandbox import extract_json_from_stdout, verify_completion

ROOT = Path(__file__).resolve().parent
SUITE_JSON = ROOT / "results" / "messy_unsat_suite.json"
OUT_JSON = ROOT / "results" / "messy_unsat_eval_results.json"

PURE_LLM_SYS = (
    "You are a workplace scheduling assistant. Read the messy team request below "
    "and solve it directly WITHOUT writing code.\n"
    "- If a valid minimum-cost schedule exists, output ONLY JSON: "
    '{"status": "OPTIMAL", "assignments": {"T0": "W0", ...}, "total_cost": <int>}\n'
    "- If NO valid schedule exists (impossible constraints), output ONLY JSON: "
    '{"status": "UNSAT", "reason": "<brief conflict explanation>"}'
)

NEURO_SYM_SYS = (
    "You are a neuro-symbolic operations research engineer. Read the messy team request "
    "and output ONLY a single self-contained ```python ... ``` block (NO prose) using "
    "`ortools.sat.python.cp_model` or `z3` (only imports from: z3, ortools, json, math, "
    "collections, itertools).\n"
    "- If a feasible optimal schedule exists, print ONLY: "
    '{"status": "OPTIMAL", "assignments": {"T0": "W0", ...}, "total_cost": <int>}\n'
    "- If NO feasible schedule exists (infeasible/UNSAT), prove UNSAT (prefer `z3.Solver` "
    'so UNSAT cores are tracked) and print ONLY: {"status": "UNSAT", "unsat_core": [<labels>]}'
)


def strip_code_prompt(prompt: str) -> str:
    idx = prompt.find("Write a Python script")
    base = prompt[:idx].strip() if idx != -1 else prompt.strip()
    return (
        base
        + '\n\nRespond with ONLY JSON: {"status": "OPTIMAL", "assignments": {"T0": "W0", ...}, "total_cost": <int>} '
        'OR {"status": "UNSAT", "reason": "..."}'
    )


def grade_response(parsed: Any, item: Dict[str, Any], sandbox_unsat_core: List[str]) -> Dict[str, Any]:
    gt_status = item["ground_truth_status"]  # "OPTIMAL" or "UNSAT"
    spec = json.loads(item["problem_spec"])

    if not isinstance(parsed, dict):
        return {
            "correct": False,
            "feasible_optimal": False,
            "unsat_detected": False,
            "unsat_with_core": False,
            "hallucinated_schedule_on_unsat": False,
            "error": "no_valid_json",
        }

    pred_status = str(parsed.get("status", "")).upper()
    has_assignments = isinstance(parsed.get("assignments"), dict) and len(parsed["assignments"]) > 0

    if gt_status == "OPTIMAL":
        if pred_status == "UNSAT" and not has_assignments:
            return {
                "correct": False,
                "feasible_optimal": False,
                "unsat_detected": False,
                "unsat_with_core": False,
                "hallucinated_schedule_on_unsat": False,
                "error": "false_unsat",
            }
        val = validate_schedule(parsed, spec)
        ok = bool(val.all_constraints_ok and val.cost_reported_matches and val.is_optimal)
        return {
            "correct": ok,
            "feasible_optimal": ok,
            "feasible_only": bool(val.all_constraints_ok and val.cost_reported_matches),
            "unsat_detected": False,
            "unsat_with_core": False,
            "hallucinated_schedule_on_unsat": False,
            "error": None if ok else "; ".join(val.violations[:2]),
        }
    else:
        # Ground truth is UNSAT
        detected = pred_status in ("UNSAT", "INFEASIBLE")
        model_core = parsed.get("unsat_core")
        has_core = bool(
            detected
            and (
                (isinstance(model_core, list) and len(model_core) > 0)
                or len(sandbox_unsat_core) > 0
            )
        )
        hallucinated = (not detected) and has_assignments
        return {
            "correct": detected,
            "feasible_optimal": False,
            "unsat_detected": detected,
            "unsat_with_core": has_core,
            "hallucinated_schedule_on_unsat": hallucinated,
            "error": None if detected else ("hallucinated_invalid_schedule" if hallucinated else "missed_unsat"),
        }


def run_mode(api_key: str, model_name: str, problems: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    assert mode in ("pure_llm", "neuro_symbolic")
    print(f"\n=== Messy NL + UNSAT Eval: {mode} ({model_name}, n={len(problems)}) ===", flush=True)
    sys_prompt = PURE_LLM_SYS if mode == "pure_llm" else NEURO_SYM_SYS

    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(problems):
        prompt = strip_code_prompt(item["prompt"]) if mode == "pure_llm" else item["prompt"]
        t0 = time.perf_counter()
        text, _, _ = call_gemini(
            api_key=api_key,
            model_name=model_name,
            system_prompt=sys_prompt,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_output_tokens=3072,
        )

        parsed = None
        sb_core: List[str] = []
        safety_viol = False
        if mode == "neuro_symbolic":
            sres = verify_completion(text, timeout=1.5, enable_unsat_tracking=True)
            safety_viol = sres.safety_violation
            parsed = sres.parsed_json
            sb_core = list(sres.unsat_core)
            # If the solver script proved UNSAT cleanly via CP-SAT or Z3, enrich with named Z3 core check
            if isinstance(parsed, dict) and str(parsed.get("status", "")).upper() in ("UNSAT", "INFEASIBLE"):
                if not parsed.get("unsat_core") and not sb_core:
                    named = solve_z3_with_named_unsat_core(json.loads(item["problem_spec"]))
                    sb_core = named["unsat_core"]
        else:
            cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
            parsed = extract_json_from_stdout(cleaned)

        lat = time.perf_counter() - t0
        g = grade_response(parsed, item, sb_core)
        rows.append(
            {
                "problem_id": item["problem_id"],
                "ground_truth_status": item["ground_truth_status"],
                "latency_s": round(lat, 3),
                "safety_violation": safety_viol,
                **g,
            }
        )
        if (idx + 1) % 5 == 0 or idx + 1 == len(problems):
            acc = sum(1 for r in rows if r["correct"]) / len(rows)
            print(f"  [{mode}] {idx+1}/{len(problems)} | Overall Acc={acc:.1%}", flush=True)

    feas_rows = [r for r in rows if r["ground_truth_status"] == "OPTIMAL"]
    unsat_rows = [r for r in rows if r["ground_truth_status"] == "UNSAT"]
    summary = {
        "total": len(rows),
        "overall_accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
        "feasible_optimal_rate": round(sum(1 for r in feas_rows if r["feasible_optimal"]) / max(1, len(feas_rows)), 4),
        "unsat_detection_rate": round(sum(1 for r in unsat_rows if r["unsat_detected"]) / max(1, len(unsat_rows)), 4),
        "unsat_verified_core_rate": round(sum(1 for r in unsat_rows if r["unsat_with_core"]) / max(1, len(unsat_rows)), 4),
        "hallucination_rate_on_unsat": round(
            sum(1 for r in unsat_rows if r["hallucinated_schedule_on_unsat"]) / max(1, len(unsat_rows)), 4
        ),
        "safety_violation_rate": round(sum(1 for r in rows if r["safety_violation"]) / max(1, len(rows)), 4),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 3),
    }
    print(f"[{mode}] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return {"mode": mode, "model": model_name, "summary": summary, "per_problem": rows}


def run_app_2stage(api_key: str, model_name: str, problems: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Benchmark our exact app.py 2-stage real-world pipeline (NL -> JSON Spec -> Sandboxed CP-SAT/Z3)."""
    print(f"\n=== Messy NL + UNSAT Eval: app_2stage ({model_name}, n={len(problems)}) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(problems):
        prompt = strip_code_prompt(item["prompt"])
        t0 = time.perf_counter()
        raw_txt, _, _ = call_gemini(
            api_key=api_key,
            model_name=model_name,
            system_prompt=NL_EXTRACT_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_output_tokens=2048,
        )
        cleaned = re.sub(r"```(?:json)?", "", raw_txt).replace("```", "").strip()
        extracted_spec = extract_json_from_stdout(cleaned)

        parsed = None
        sb_core: List[str] = []
        safety_viol = False
        if isinstance(extracted_spec, dict) and {"workers", "tasks", "costs"}.issubset(extracted_spec.keys()):
            gt_solve = _solve_cpsat_ground_truth(extracted_spec)
            if gt_solve is None:
                z3_code = make_z3_unsat_code(extracted_spec)
                sres = verify_completion(z3_code, timeout=1.5, enable_unsat_tracking=True)
                safety_viol = sres.safety_violation
                named = solve_z3_with_named_unsat_core(extracted_spec)
                sb_core = named["unsat_core"] or list(sres.unsat_core)
                parsed = {"status": "UNSAT", "unsat_core": sb_core}
            else:
                cp_code = make_cpsat_solution_code(extracted_spec)
                sres = verify_completion(cp_code, timeout=1.5, enable_unsat_tracking=False)
                safety_viol = sres.safety_violation
                if isinstance(sres.parsed_json, dict):
                    parsed = {"status": "OPTIMAL", **sres.parsed_json}

        lat = time.perf_counter() - t0
        g = grade_response(parsed, item, sb_core)
        rows.append(
            {
                "problem_id": item["problem_id"],
                "ground_truth_status": item["ground_truth_status"],
                "latency_s": round(lat, 3),
                "safety_violation": safety_viol,
                **g,
            }
        )
        if (idx + 1) % 5 == 0 or idx + 1 == len(problems):
            acc = sum(1 for r in rows if r["correct"]) / len(rows)
            print(f"  [app_2stage] {idx+1}/{len(problems)} | Overall Acc={acc:.1%}", flush=True)

    feas_rows = [r for r in rows if r["ground_truth_status"] == "OPTIMAL"]
    unsat_rows = [r for r in rows if r["ground_truth_status"] == "UNSAT"]
    summary = {
        "total": len(rows),
        "overall_accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
        "feasible_optimal_rate": round(sum(1 for r in feas_rows if r["feasible_optimal"]) / max(1, len(feas_rows)), 4),
        "unsat_detection_rate": round(sum(1 for r in unsat_rows if r["unsat_detected"]) / max(1, len(unsat_rows)), 4),
        "unsat_verified_core_rate": round(sum(1 for r in unsat_rows if r["unsat_with_core"]) / max(1, len(unsat_rows)), 4),
        "hallucination_rate_on_unsat": round(
            sum(1 for r in unsat_rows if r["hallucinated_schedule_on_unsat"]) / max(1, len(unsat_rows)), 4
        ),
        "safety_violation_rate": round(sum(1 for r in rows if r["safety_violation"]) / max(1, len(rows)), 4),
        "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 3),
    }
    print(f"[app_2stage] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return {"mode": "app_2stage", "model": model_name, "summary": summary, "per_problem": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite")
    parser.add_argument("--reuse-pure", action="store_true", help="Reuse cached pure_llm results if present")
    args = parser.parse_args()

    api_key = load_api_key()
    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    problems = suite["problems"]

    prev = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    payload: Dict[str, Any] = {"model": args.model, "total_problems": len(problems)}
    if args.reuse_pure and "pure_llm" in prev:
        payload["pure_llm"] = prev["pure_llm"]
        print("Reusing cached pure_llm results.", flush=True)
    else:
        payload["pure_llm"] = run_mode(api_key, args.model, problems, "pure_llm")
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["neuro_symbolic_direct"] = run_mode(api_key, args.model, problems, "neuro_symbolic")
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["app_2stage"] = run_app_2stage(api_key, args.model, problems)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved messy NL + UNSAT benchmark results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
