"""Frontier Model Benchmark (Gemini Pure-LLM vs. Gemini Code+Sandbox).

Compares Google Gemini models directly against our fine-tuned 8B GRPO v2 agent
on the exact same deterministic 30 OOD Very-Hard problems (seed=99999) and/or a
30-problem balanced Eval subset (seed=10042), in two modes:
  1. pure_llm     : No solver — Gemini solves the optimization in natural language
                    and outputs JSON directly (up to 3 leak-free repair turns).
  2. code_sandbox : Same code-only prompt + AST-whitelisted 1.5s sandbox + CP-SAT/Z3
                    as our 8B v2 GRPO agent (up to 3 leak-free repair turns).

Uses standard-library HTTP (urllib) so no extra SDK installation is required.
Reads GEMINI_API_KEY or GOOGLE_API_KEY from environment or local `.env` file.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import ssl
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ortools.sat.python import cp_model

from dataset_gen import generate_split
from validator import ValidationResult, validate_schedule
from verifier_sandbox import SandboxResult, extract_json_from_stdout, verify_completion

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "frontier_gemini_results.json"

CODE_SYSTEM_PROMPT = (
    "You are an expert operations research engineer. "
    "Output ONLY a single self-contained ```python ... ``` code block with NO explanation "
    "or prose before or after it. Use `ortools.sat.python.cp_model` (preferred for speed) "
    "or `z3`. Only import from: z3, ortools, json, math, collections, itertools. "
    "The script must print ONLY a single JSON object to stdout: "
    '{"assignments": {"T0": "W0", ...}, "total_cost": <int>}.'
)

PURE_LLM_SYSTEM_PROMPT = (
    "You are an expert operations research optimizer. "
    "Solve the multi-constraint scheduling problem directly WITHOUT writing code. "
    "You MUST satisfy every coverage, capacity, conflict, and availability constraint "
    "and find the minimum possible total assignment cost. "
    "Output ONLY a single valid JSON object with exact keys `assignments` and `total_cost`, "
    'for example: {"assignments": {"T0": "W0", "T1": "W1"}, "total_cost": 15}'
)

# Approximate Gemini API pricing ($ per 1M tokens) for cost-efficiency comparison
MODEL_PRICING_PER_M: Dict[str, Tuple[float, float]] = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def load_api_key() -> str:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(k)
        if val and val.strip():
            return val.strip()
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and val:
                return val
    raise RuntimeError(
        "No GEMINI_API_KEY or GOOGLE_API_KEY found in environment or ~/neuro-symbolic-agent/.env"
    )


def generate_ood_records(num_problems: int = 30, seed: int = 99999) -> List[Dict[str, str]]:
    """Deterministically reproduce the exact 30 OOD stress problems from eval_v2_and_ood.py."""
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

        model = cp_model.CpModel()
        unavail_set = {(p[0], p[1]) for p in unavailable}
        x = {}
        for t in tids:
            for w in wids:
                v = model.NewBoolVar(f"x_{t}_{w}")
                x[(t, w)] = v
                if (t, w) in unavail_set:
                    model.Add(v == 0)
        for t in tids:
            model.Add(sum(x[(t, w)] for w in wids) == 1)
        load_map = {t["id"]: t["load"] for t in tasks}
        for w_info in workers:
            model.Add(sum(load_map[t] * x[(t, w_info["id"])] for t in tids) <= w_info["capacity"])
        for t1, t2 in conflicts:
            for w in wids:
                model.Add(x[(t1, w)] + x[(t2, w)] <= 1)
        model.Minimize(sum(costs[t][w] * x[(t, w)] for t in tids for w in wids))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 1.0
        solver.parameters.num_search_workers = 1
        if solver.Solve(model) != cp_model.OPTIMAL:
            continue

        assign = {t: next(w for w in wids if solver.Value(x[(t, w)]) == 1) for t in tids}
        spec["optimal_cost"] = int(round(solver.ObjectiveValue()))
        spec["reference_assignments"] = assign

        worker_lines = ", ".join(f"{w['id']} (capacity={w['capacity']})" for w in workers)
        task_lines = ", ".join(f"{t['id']} (load={t['load']})" for t in tasks)
        cost_lines = "\n".join(
            f"  {t['id']}: " + ", ".join(f"{w['id']}={costs[t['id']][w['id']]}" for w in workers)
            for t in tasks
        )
        conflicts_str = ", ".join(f"({a}, {b})" for a, b in conflicts) or "None"
        unavail_str = ", ".join(f"({t}, {w})" for t, w in unavailable) or "None"
        prompt = (
            f"Solve the following multi-constraint scheduling optimization problem "
            f"(difficulty: ood_very_hard).\n\n"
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
            f"4. Optimality: Minimize the total assignment cost.\n"
        )
        records.append(
            {
                "prompt": prompt,
                "problem_spec": json.dumps(spec, sort_keys=True),
                "difficulty": "ood_very_hard",
            }
        )
    return records


def strip_code_instructions(prompt: str) -> str:
    """Adapt standard prompt for Pure-LLM (no-solver) evaluation."""
    idx = prompt.find("Write a self-contained Python script")
    base = prompt[:idx].strip() if idx != -1 else prompt.strip()
    return (
        base
        + "\n\nRespond with ONLY a single JSON object with keys `assignments` and `total_cost`, "
        'for example: {"assignments": {"T0": "W0", "T1": "W1"}, "total_cost": 15}'
    )


def _make_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_WORKING_ENDPOINT_TEMPLATE: Optional[str] = None


def _candidate_endpoints(model_name: str, api_key: str) -> List[str]:
    vertex_url = (
        f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    aistudio_url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent?key={api_key}"
    )
    if _WORKING_ENDPOINT_TEMPLATE == "vertex":
        return [vertex_url]
    if _WORKING_ENDPOINT_TEMPLATE == "aistudio":
        return [aistudio_url]
    if api_key.startswith("AQ."):
        return [vertex_url, aistudio_url]
    return [aistudio_url, vertex_url]


def call_gemini(
    api_key: str,
    model_name: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
    max_output_tokens: int = 4096,
    retries: int = 6,
) -> Tuple[str, int, int]:
    """Call Gemini generateContent REST API (Vertex AI Express or AI Studio) with 429 backoff."""
    global _WORKING_ENDPOINT_TEMPLATE
    ssl_ctx = _make_ssl_context()
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
    ]
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        },
    }
    data = json.dumps(body).encode("utf-8")

    last_err: Optional[Exception] = None
    for url in _candidate_endpoints(model_name, api_key):
        is_vertex = "aiplatform.googleapis.com" in url
        for attempt in range(retries):
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                if _WORKING_ENDPOINT_TEMPLATE is None:
                    _WORKING_ENDPOINT_TEMPLATE = "vertex" if is_vertex else "aistudio"
                    print(f"  [API] Connected via {_WORKING_ENDPOINT_TEMPLATE} endpoint.", flush=True)
                candidates = payload.get("candidates", [])
                text = ""
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts)
                usage = payload.get("usageMetadata", {})
                in_toks = int(usage.get("promptTokenCount", 0))
                out_toks = int(usage.get("candidatesTokenCount", 0)) + int(
                    usage.get("thoughtsTokenCount", 0)
                )
                return text, in_toks, out_toks
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                last_err = RuntimeError(f"HTTP {exc.code}: {err_body[:600]}")
                if exc.code == 429:
                    # Check if daily quota exhausted vs per-minute rate limit
                    if "PerDay" in err_body or "per day" in err_body.lower():
                        print(f"  [API] Daily quota hit on {'vertex' if is_vertex else 'aistudio'}: {err_body[:250]}", flush=True)
                        break
                    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_body)
                    wait_s = (float(m.group(1)) + 2.0) if m else min(65.0, 12.0 * (attempt + 1))
                    print(f"  [API] 429 rate limit — waiting {wait_s:.1f}s before retry {attempt+1}/{retries}...", flush=True)
                    time.sleep(wait_s)
                    continue
                if exc.code in (500, 503):
                    time.sleep(4.0 * (attempt + 1))
                    continue
                break  # Try next candidate endpoint
            except Exception as exc:
                last_err = exc
                time.sleep(4.0 * (attempt + 1))
    raise RuntimeError(f"Gemini API failed after retries: {last_err}")


def build_feedback(
    mode: str,
    sandbox_res: Optional[SandboxResult],
    val_res: Optional[ValidationResult],
) -> str:
    parts: List[str] = ["Your previous answer did not produce a verified optimal schedule."]
    if mode == "code_sandbox" and sandbox_res is not None:
        if sandbox_res.safety_violation:
            parts.append(f"Safety violation: {sandbox_res.error}")
        elif sandbox_res.syntax_error:
            parts.append(f"Syntax/extraction error: {sandbox_res.error}")
        elif sandbox_res.timed_out:
            parts.append(f"Timeout (>1.5s): {sandbox_res.error}. Use ortools CP-SAT.")
        elif sandbox_res.error:
            parts.append(f"Runtime error: {sandbox_res.error}")
        if sandbox_res.unsat_core:
            parts.append(f"Z3 UNSAT core: {sandbox_res.unsat_core}")
        if sandbox_res.error is None and sandbox_res.parsed_json is None:
            parts.append('No JSON printed. Print ONLY {"assignments": {...}, "total_cost": <int>}.')
    elif mode == "pure_llm" and val_res is None:
        parts.append('Could not parse a JSON object. Output ONLY {"assignments": {...}, "total_cost": <int>}.')

    if val_res is not None:
        safe_v = [v for v in val_res.violations if "optimal_cost=" not in v]
        if safe_v:
            parts.append("Violations:\n- " + "\n- ".join(safe_v))
        elif val_res.all_constraints_ok and not val_res.is_optimal:
            parts.append(
                f"Your schedule (total_cost={val_res.actual_cost}) is feasible, "
                "but NOT globally optimal. Find a strictly lower-cost feasible schedule."
            )
    if mode == "code_sandbox":
        parts.append("Output ONLY a corrected self-contained ```python ... ``` block.")
    else:
        parts.append("Output ONLY a corrected JSON object.")
    return "\n\n".join(parts)


def run_benchmark_mode(
    api_key: str,
    model_name: str,
    records: List[Dict[str, str]],
    mode: str,
    max_turns: int = 3,
    label: str = "",
) -> Dict[str, Any]:
    assert mode in ("pure_llm", "code_sandbox")
    sys_prompt = PURE_LLM_SYSTEM_PROMPT if mode == "pure_llm" else CODE_SYSTEM_PROMPT
    print(f"\n=== Running {label} ({model_name} | mode={mode} | n={len(records)}) ===", flush=True)

    per_problem: List[Dict[str, Any]] = []
    total_in_toks = 0
    total_out_toks = 0

    for idx, ex in enumerate(records):
        user_prompt = (
            strip_code_instructions(ex["prompt"])
            if mode == "pure_llm"
            else ex["prompt"]
        )
        messages = [{"role": "user", "content": user_prompt}]
        pass_at_1 = False
        pass_at_3 = False
        feasible_at_1 = False
        feasible_at_3 = False
        had_safety = False
        turns_used = 0
        lat_s = 0.0
        last_error = None

        for turn in range(1, max_turns + 1):
            t0 = time.perf_counter()
            text, in_t, out_t = call_gemini(
                api_key=api_key,
                model_name=model_name,
                system_prompt=sys_prompt,
                messages=messages,
                temperature=0.0 if turn == 1 else 0.2,
                max_output_tokens=4096,
            )
            total_in_toks += in_t
            total_out_toks += out_t

            sres: Optional[SandboxResult] = None
            vres: Optional[ValidationResult] = None

            if mode == "code_sandbox":
                sres = verify_completion(text, timeout=1.5, enable_unsat_tracking=True)
                if sres.safety_violation:
                    had_safety = True
                elif sres.parsed_json is not None:
                    vres = validate_schedule(sres.parsed_json, ex["problem_spec"])
            else:
                # Strip markdown json fences if present
                cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
                parsed = extract_json_from_stdout(cleaned)
                if parsed is not None:
                    vres = validate_schedule(parsed, ex["problem_spec"])

            lat_s += time.perf_counter() - t0
            turns_used = turn

            feasible = bool(vres and vres.all_constraints_ok and vres.cost_reported_matches)
            optimal = bool(vres and vres.is_optimal)

            if turn == 1:
                feasible_at_1 = feasible
                pass_at_1 = optimal
            if feasible:
                feasible_at_3 = True
            if optimal:
                pass_at_3 = True
                last_error = None
                break

            last_error = (
                (sres.error if sres and sres.error else None)
                or ("; ".join(vres.violations[:2]) if vres else "no_valid_json")
            )
            if turn < max_turns:
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": build_feedback(mode, sres, vres)})

        per_problem.append(
            {
                "idx": idx,
                "difficulty": ex["difficulty"],
                "pass_at_1": pass_at_1,
                "pass_at_3": pass_at_3,
                "feasible_at_1": feasible_at_1,
                "feasible_at_3": feasible_at_3,
                "had_safety_violation": had_safety,
                "turns_used": turns_used,
                "latency_s": round(lat_s, 3),
                "last_error": last_error,
            }
        )
        if (idx + 1) % 5 == 0 or idx + 1 == len(records):
            p1 = sum(1 for r in per_problem if r["pass_at_1"]) / len(per_problem)
            p3 = sum(1 for r in per_problem if r["pass_at_3"]) / len(per_problem)
            print(
                f"  [{label}] {idx+1}/{len(records)} | Pass@1={p1:.1%} | Pass@3={p3:.1%} | avg_lat={statistics.mean(r['latency_s'] for r in per_problem):.2f}s",
                flush=True,
            )

    n = max(1, len(per_problem))
    lats = [r["latency_s"] for r in per_problem]
    in_price, out_price = MODEL_PRICING_PER_M.get(model_name, (0.30, 2.50))
    est_cost_usd = (total_in_toks / 1e6) * in_price + (total_out_toks / 1e6) * out_price
    summary = {
        "overall": {
            "count": len(per_problem),
            "pass_at_1": round(sum(1 for r in per_problem if r["pass_at_1"]) / n, 4),
            "pass_at_3": round(sum(1 for r in per_problem if r["pass_at_3"]) / n, 4),
            "feasible_at_1": round(sum(1 for r in per_problem if r["feasible_at_1"]) / n, 4),
            "feasible_at_3": round(sum(1 for r in per_problem if r["feasible_at_3"]) / n, 4),
            "safety_violation_rate": round(sum(1 for r in per_problem if r["had_safety_violation"]) / n, 4),
            "mean_turns": round(sum(r["turns_used"] for r in per_problem) / n, 3),
            "mean_latency_s": round(statistics.mean(lats), 3),
            "median_latency_s": round(statistics.median(lats), 3),
            "total_input_tokens": total_in_toks,
            "total_output_tokens": total_out_toks,
            "estimated_cost_usd": round(est_cost_usd, 4),
        }
    }
    return {
        "label": label,
        "model": model_name,
        "mode": mode,
        "summary": summary,
        "per_problem": per_problem,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gemini (Pure-LLM & Code+Sandbox) vs 8B GRPO v2.")
    parser.add_argument("--model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--ood-limit", type=int, default=30)
    parser.add_argument("--eval-limit", type=int, default=30, help="Balanced subset from 150 eval (0 to skip)")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--pure-turns", type=int, default=0, help="Override max turns for pure_llm (0 = use --max-turns)")
    parser.add_argument("--code-turns", type=int, default=0, help="Override max turns for code_sandbox (0 = use --max-turns)")
    parser.add_argument("--dry-run", action="store_true", help="Verify dataset generation without calling Gemini API")
    args = parser.parse_args()

    pure_turns = args.pure_turns if args.pure_turns > 0 else args.max_turns
    code_turns = args.code_turns if args.code_turns > 0 else args.max_turns

    ood_records = generate_ood_records(num_problems=args.ood_limit, seed=99999)
    print(f"Prepared {len(ood_records)} exact OOD stress problems (seed=99999).", flush=True)

    eval_subset: List[Dict[str, str]] = []
    if args.eval_limit > 0:
        full_eval = generate_split(150, seed=10042, split_name="eval")
        per_tier = max(1, args.eval_limit // 3)
        for tier in ("easy", "medium", "hard"):
            eval_subset.extend([r for r in full_eval if r["difficulty"] == tier][:per_tier])
        print(f"Prepared {len(eval_subset)} balanced eval problems (seed=10042).", flush=True)

    if args.dry_run:
        print("Dry run complete — datasets generated and verified cleanly.")
        return

    api_key = load_api_key()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model": args.model,
        "ood_30": {},
        "eval_subset": {},
    }

    payload["ood_30"]["code_sandbox"] = run_benchmark_mode(
        api_key, args.model, ood_records, mode="code_sandbox", max_turns=code_turns, label=f"{args.model} Code+Sandbox (OOD)"
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["ood_30"]["pure_llm"] = run_benchmark_mode(
        api_key, args.model, ood_records, mode="pure_llm", max_turns=pure_turns, label=f"{args.model} Pure-LLM (OOD)"
    )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if eval_subset:
        payload["eval_subset"]["code_sandbox"] = run_benchmark_mode(
            api_key, args.model, eval_subset, mode="code_sandbox", max_turns=code_turns, label=f"{args.model} Code+Sandbox (Eval)"
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["eval_subset"]["pure_llm"] = run_benchmark_mode(
            api_key, args.model, eval_subset, mode="pure_llm", max_turns=pure_turns, label=f"{args.model} Pure-LLM (Eval)"
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved frontier benchmark results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
