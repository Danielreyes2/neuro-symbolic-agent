"""Procedural multi-constraint scheduling dataset generator.

Generates 600 train + 150 eval scheduling problems evenly across easy/medium/hard
tiers, computes exact optimal_cost for every instance using OR-Tools CP-SAT, and
saves Hugging Face Datasets with columns (`prompt`, `problem_spec`, `difficulty`)
to Google Drive.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from ortools.sat.python import cp_model

DEFAULT_TRAIN_OUT = "/content/drive/MyDrive/neuro_symbolic_train_ds"
DEFAULT_EVAL_OUT = "/content/drive/MyDrive/neuro_symbolic_eval_ds"

TIER_CONFIG: Dict[str, Dict[str, Any]] = {
    "easy": {
        "num_workers": (3, 3),
        "num_tasks": (5, 6),
        "load_range": (1, 3),
        "cost_range": (5, 25),
        "cap_slack": (1.25, 1.45),
        "num_conflicts": (1, 2),
        "num_unavailable": (0, 1),
    },
    "medium": {
        "num_workers": (4, 4),
        "num_tasks": (7, 9),
        "load_range": (1, 4),
        "cost_range": (5, 35),
        "cap_slack": (1.20, 1.40),
        "num_conflicts": (3, 5),
        "num_unavailable": (1, 3),
    },
    "hard": {
        "num_workers": (5, 5),
        "num_tasks": (10, 12),
        "load_range": (1, 4),
        "cost_range": (5, 45),
        "cap_slack": (1.15, 1.32),
        "num_conflicts": (6, 9),
        "num_unavailable": (3, 5),
    },
}


def solve_with_cpsat(
    spec: Dict[str, Any],
    time_limit_s: float = 2.0,
) -> Optional[Tuple[int, Dict[str, str]]]:
    """Solve a scheduling problem to proven optimality using OR-Tools CP-SAT."""
    model = cp_model.CpModel()
    workers = spec["workers"]
    tasks = spec["tasks"]
    costs = spec["costs"]
    conflicts = spec["conflicts"]
    unavailable = {(p[0], p[1]) for p in spec["unavailable"]}

    worker_ids = [w["id"] for w in workers]
    task_ids = [t["id"] for t in tasks]

    # Decision variables: x[(t, w)] == 1 iff task t is assigned to worker w.
    x: Dict[Tuple[str, str], cp_model.IntVar] = {}
    for t in task_ids:
        for w in worker_ids:
            var = model.NewBoolVar(f"x_{t}_{w}")
            x[(t, w)] = var
            if (t, w) in unavailable:
                model.Add(var == 0)

    # 1. Coverage: every task assigned to exactly one worker.
    for t in task_ids:
        model.Add(sum(x[(t, w)] for w in worker_ids) == 1)

    # 2. Capacity: sum of task loads per worker <= capacity.
    task_loads = {t["id"]: int(t["load"]) for t in tasks}
    for w_info in workers:
        w = w_info["id"]
        cap = int(w_info["capacity"])
        model.Add(sum(task_loads[t] * x[(t, w)] for t in task_ids) <= cap)

    # 3. Conflicts: incompatible task pairs cannot share a worker.
    for t1, t2 in conflicts:
        for w in worker_ids:
            model.Add(x[(t1, w)] + x[(t2, w)] <= 1)

    # 4. Objective: minimize total assignment cost.
    model.Minimize(
        sum(int(costs[t][w]) * x[(t, w)] for t in task_ids for w in worker_ids)
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = 1
    status = solver.Solve(model)

    if status != cp_model.OPTIMAL:
        return None

    assignments: Dict[str, str] = {}
    for t in task_ids:
        for w in worker_ids:
            if solver.Value(x[(t, w)]) == 1:
                assignments[t] = w
                break

    optimal_cost = int(round(solver.ObjectiveValue()))
    return optimal_cost, assignments


def _sample_candidate_spec(
    rng: random.Random,
    difficulty: str,
    problem_id: str,
) -> Dict[str, Any]:
    cfg = TIER_CONFIG[difficulty]
    n_workers = rng.randint(*cfg["num_workers"])
    n_tasks = rng.randint(*cfg["num_tasks"])

    worker_ids = [f"W{i}" for i in range(n_workers)]
    task_ids = [f"T{i}" for i in range(n_tasks)]

    loads = [rng.randint(*cfg["load_range"]) for _ in range(n_tasks)]
    total_load = sum(loads)
    slack = rng.uniform(*cfg["cap_slack"])
    total_cap_target = max(total_load + n_workers, int(round(total_load * slack)))

    # Distribute capacities around the mean with slight heterogeneity, ensuring
    # each worker can at least fit the largest task.
    max_load = max(loads)
    base_cap = max(max_load, total_cap_target // n_workers)
    capacities = [base_cap for _ in range(n_workers)]
    remainder = max(0, total_cap_target - sum(capacities))
    for _ in range(remainder):
        capacities[rng.randrange(n_workers)] += 1
    # Slight random perturbations preserving total capacity.
    for _ in range(n_workers):
        i, j = rng.sample(range(n_workers), 2)
        if capacities[i] > max_load + 1:
            capacities[i] -= 1
            capacities[j] += 1

    workers = [{"id": w, "capacity": c} for w, c in zip(worker_ids, capacities)]
    tasks = [{"id": t, "load": l} for t, l in zip(task_ids, loads)]

    costs: Dict[str, Dict[str, int]] = {}
    for t in task_ids:
        costs[t] = {w: rng.randint(*cfg["cost_range"]) for w in worker_ids}

    # Sample unique conflict pairs between distinct tasks.
    all_pairs = [
        [task_ids[i], task_ids[j]]
        for i in range(n_tasks)
        for j in range(i + 1, n_tasks)
    ]
    n_conflicts = min(len(all_pairs), rng.randint(*cfg["num_conflicts"]))
    conflicts = sorted(rng.sample(all_pairs, n_conflicts))

    # Sample unavailable (task, worker) pairs.
    all_tw = [[t, w] for t in task_ids for w in worker_ids]
    n_unavail = min(len(all_tw), rng.randint(*cfg["num_unavailable"]))
    unavailable = sorted(rng.sample(all_tw, n_unavail))

    return {
        "problem_id": problem_id,
        "difficulty": difficulty,
        "workers": workers,
        "tasks": tasks,
        "costs": costs,
        "conflicts": conflicts,
        "unavailable": unavailable,
    }


def _is_greedy_trivial(spec: Dict[str, Any], optimal_cost: int) -> bool:
    """Return True if naive cheapest-worker-per-task already achieves optimal feasible schedule."""
    unavailable = {(p[0], p[1]) for p in spec["unavailable"]}
    greedy_assign: Dict[str, str] = {}
    worker_loads = {w["id"]: 0 for w in spec["workers"]}
    worker_caps = {w["id"]: w["capacity"] for w in spec["workers"]}
    task_loads = {t["id"]: t["load"] for t in spec["tasks"]}

    total = 0
    for t_info in spec["tasks"]:
        t = t_info["id"]
        eligible = [
            (spec["costs"][t][w["id"]], w["id"])
            for w in spec["workers"]
            if (t, w["id"]) not in unavailable
        ]
        if not eligible:
            return False
        best_cost, best_w = min(eligible)
        greedy_assign[t] = best_w
        worker_loads[best_w] += task_loads[t]
        total += best_cost

    if any(worker_loads[w] > worker_caps[w] for w in worker_caps):
        return False
    for t1, t2 in spec["conflicts"]:
        if greedy_assign[t1] == greedy_assign[t2]:
            return False
    return total <= optimal_cost


def format_problem_prompt(spec: Dict[str, Any]) -> str:
    """Render a problem spec into a concise, unambiguous natural-language prompt."""
    worker_lines = ", ".join(
        f"{w['id']} (capacity={w['capacity']})" for w in spec["workers"]
    )
    task_lines = ", ".join(
        f"{t['id']} (load={t['load']})" for t in spec["tasks"]
    )
    cost_lines = "\n".join(
        f"  {t['id']}: "
        + ", ".join(f"{w['id']}={spec['costs'][t['id']][w['id']]}" for w in spec["workers"])
        for t in spec["tasks"]
    )
    conflicts_str = (
        ", ".join(f"({a}, {b})" for a, b in spec["conflicts"])
        if spec["conflicts"]
        else "None"
    )
    unavail_str = (
        ", ".join(f"({t}, {w})" for t, w in spec["unavailable"])
        if spec["unavailable"]
        else "None"
    )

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


def generate_split(
    num_problems: int,
    seed: int,
    split_name: str,
) -> List[Dict[str, str]]:
    """Generate a balanced split across easy/medium/hard tiers."""
    rng = random.Random(seed)
    tiers = ["easy", "medium", "hard"]
    per_tier = num_problems // len(tiers)
    remainder = num_problems % len(tiers)

    records: List[Dict[str, str]] = []
    idx = 0
    for tier_idx, difficulty in enumerate(tiers):
        target_count = per_tier + (1 if tier_idx < remainder else 0)
        generated = 0
        attempts = 0
        while generated < target_count:
            attempts += 1
            if attempts > target_count * 100:
                raise RuntimeError(
                    f"Too many resampling attempts ({attempts}) for {split_name}/{difficulty}"
                )
            pid = f"{split_name}_{difficulty}_{idx:04d}"
            spec = _sample_candidate_spec(rng, difficulty, pid)
            solved = solve_with_cpsat(spec)
            if solved is None:
                continue
            optimal_cost, ref_assignments = solved

            # Prefer non-trivial instances on medium/hard (allow 10% fallback on high attempts).
            if difficulty in {"medium", "hard"} and attempts < target_count * 25:
                if _is_greedy_trivial(spec, optimal_cost):
                    continue

            spec["optimal_cost"] = optimal_cost
            spec["reference_assignments"] = ref_assignments
            prompt = format_problem_prompt(spec)
            records.append(
                {
                    "prompt": prompt,
                    "problem_spec": json.dumps(spec, sort_keys=True),
                    "difficulty": difficulty,
                }
            )
            generated += 1
            idx += 1
            if idx % 50 == 0 or idx == num_problems:
                print(
                    f"  [{split_name}] generated {idx}/{num_problems} problems "
                    f"(current tier: {difficulty})",
                    flush=True,
                )

    rng.shuffle(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-constraint scheduling train/eval HF Datasets."
    )
    parser.add_argument("--train-size", type=int, default=600)
    parser.add_argument("--eval-size", type=int, default=150)
    parser.add_argument("--train-out", type=str, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--eval-out", type=str, default=DEFAULT_EVAL_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()

    # Fallback cleanly to /content when Google Drive is not mounted.
    if args.train_out.startswith("/content/drive") and not os.path.exists("/content/drive/MyDrive"):
        args.train_out = "/content/neuro_symbolic_train_ds"
    if args.eval_out.startswith("/content/drive") and not os.path.exists("/content/drive/MyDrive"):
        args.eval_out = "/content/neuro_symbolic_eval_ds"

    t0 = time.perf_counter()
    print(f"Generating {args.train_size} train problems (seed={args.seed})...", flush=True)
    train_records = generate_split(args.train_size, seed=args.seed, split_name="train")

    print(f"Generating {args.eval_size} eval problems (seed={args.seed + 10_000})...", flush=True)
    eval_records = generate_split(
        args.eval_size, seed=args.seed + 10_000, split_name="eval"
    )

    from datasets import Dataset

    train_ds = Dataset.from_list(train_records)
    eval_ds = Dataset.from_list(eval_records)

    os.makedirs(os.path.dirname(os.path.abspath(args.train_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.eval_out)), exist_ok=True)

    train_ds.save_to_disk(args.train_out)
    eval_ds.save_to_disk(args.eval_out)

    elapsed = time.perf_counter() - t0
    train_counts = {
        d: sum(1 for r in train_records if r["difficulty"] == d)
        for d in ("easy", "medium", "hard")
    }
    eval_counts = {
        d: sum(1 for r in eval_records if r["difficulty"] == d)
        for d in ("easy", "medium", "hard")
    }
    print(
        f"Done in {elapsed:.1f}s!\n"
        f"  Train ({len(train_ds)}): {train_counts} -> {args.train_out}\n"
        f"  Eval  ({len(eval_ds)}): {eval_counts} -> {args.eval_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
