"""Independent ground-truth schedule validator to prevent reward hacking.

Verifies printed JSON schedules of the form:
    {"assignments": {"T0": "W1", ...}, "total_cost": 42}
directly against the problem specification's ground-truth constraints:
  1. Coverage: every task assigned to exactly one valid, available worker.
  2. Capacity: each worker's total assigned task load <= worker capacity.
  3. Conflicts: conflicting task pairs are never assigned to the same worker.
  4. Optimal cost: independently recomputed assignment cost matches the reported
     total_cost and is compared against the exact CP-SAT optimal_cost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union


@dataclass
class ValidationResult:
    """Detailed grading breakdown for a candidate schedule."""

    valid_format: bool = False
    coverage_ok: bool = False
    capacity_ok: bool = False
    conflicts_ok: bool = False
    all_constraints_ok: bool = False
    cost_reported_matches: bool = False
    is_optimal: bool = False
    actual_cost: Optional[int] = None
    reported_cost: Optional[float] = None
    optimal_cost: int = 0
    constraint_score: float = 0.0
    optimality_score: float = 0.0
    violations: List[str] = field(default_factory=list)


def _load_spec(problem_spec: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(problem_spec, str):
        return json.loads(problem_spec)
    return problem_spec


def validate_schedule(
    schedule: Any,
    problem_spec: Union[str, Dict[str, Any]],
) -> ValidationResult:
    """Independently grade a candidate JSON schedule against ground-truth constraints."""
    spec = _load_spec(problem_spec)
    optimal_cost = int(spec["optimal_cost"])
    result = ValidationResult(optimal_cost=optimal_cost)

    if not isinstance(schedule, dict):
        result.violations.append("Output JSON must be a dictionary.")
        return result

    if "assignments" not in schedule or "total_cost" not in schedule:
        result.violations.append(
            "Output JSON must contain both 'assignments' and 'total_cost' keys."
        )
        return result

    raw_assignments = schedule["assignments"]
    raw_total_cost = schedule["total_cost"]

    if not isinstance(raw_assignments, dict):
        result.violations.append("'assignments' must be a JSON object mapping task_id -> worker_id.")
        return result

    if isinstance(raw_total_cost, bool) or not isinstance(raw_total_cost, (int, float)):
        result.violations.append("'total_cost' must be a number.")
        return result

    result.valid_format = True
    result.reported_cost = float(raw_total_cost)

    workers: Dict[str, int] = {
        str(w["id"]): int(w["capacity"]) for w in spec["workers"]
    }
    tasks: Dict[str, int] = {
        str(t["id"]): int(t["load"]) for t in spec["tasks"]
    }
    costs: Dict[str, Dict[str, int]] = spec["costs"]
    conflicts: List[List[str]] = spec.get("conflicts", [])
    unavailable_pairs = {
        (str(pair[0]), str(pair[1])) for pair in spec.get("unavailable", [])
    }

    assignments: Dict[str, str] = {
        str(k): str(v) for k, v in raw_assignments.items()
    }

    # 1. Coverage (every task assigned to a valid, available worker; no extra tasks)
    valid_task_count = 0
    extra_tasks = sorted(set(assignments.keys()) - set(tasks.keys()))
    if extra_tasks:
        result.violations.append(f"Unknown task IDs in assignments: {extra_tasks}")

    for task_id in tasks:
        if task_id not in assignments:
            result.violations.append(f"Coverage violation: task '{task_id}' is unassigned.")
            continue
        worker_id = assignments[task_id]
        if worker_id not in workers:
            result.violations.append(
                f"Coverage violation: task '{task_id}' assigned to unknown worker '{worker_id}'."
            )
            continue
        if (task_id, worker_id) in unavailable_pairs:
            result.violations.append(
                f"Availability violation: worker '{worker_id}' cannot take task '{task_id}'."
            )
            continue
        if task_id not in costs or worker_id not in costs[task_id]:
            result.violations.append(
                f"Cost table missing entry for ({task_id}, {worker_id})."
            )
            continue
        valid_task_count += 1

    coverage_ratio = valid_task_count / max(len(tasks), 1)
    if extra_tasks:
        coverage_ratio = max(0.0, coverage_ratio - 0.25)
    result.coverage_ok = (valid_task_count == len(tasks)) and not extra_tasks

    # 2. Capacity (sum of loads per worker <= worker capacity)
    worker_loads: Dict[str, int] = {w_id: 0 for w_id in workers}
    for task_id, load in tasks.items():
        worker_id = assignments.get(task_id)
        if worker_id in worker_loads:
            worker_loads[worker_id] += load

    capacity_ok_count = 0
    for worker_id, cap in workers.items():
        used = worker_loads[worker_id]
        if used <= cap:
            capacity_ok_count += 1
        else:
            result.violations.append(
                f"Capacity violation: worker '{worker_id}' load {used} exceeds capacity {cap}."
            )
    capacity_ratio = capacity_ok_count / max(len(workers), 1)
    result.capacity_ok = capacity_ok_count == len(workers)

    # 3. Conflicts (conflicting task pairs cannot share a worker)
    conflicts_ok_count = 0
    for t1, t2 in conflicts:
        w1 = assignments.get(str(t1))
        w2 = assignments.get(str(t2))
        if w1 is not None and w2 is not None and w1 == w2:
            result.violations.append(
                f"Conflict violation: tasks '{t1}' and '{t2}' both assigned to worker '{w1}'."
            )
        else:
            conflicts_ok_count += 1

    if conflicts:
        conflicts_ratio = conflicts_ok_count / len(conflicts)
        result.conflicts_ok = conflicts_ok_count == len(conflicts)
    else:
        conflicts_ratio = 1.0
        result.conflicts_ok = True

    result.all_constraints_ok = (
        result.coverage_ok and result.capacity_ok and result.conflicts_ok
    )

    if result.all_constraints_ok:
        result.constraint_score = 1.0
    else:
        # Smooth partial credit capped below 1.0 so infeasible schedules
        # never tie with fully feasible schedules.
        raw_partial = (coverage_ratio + capacity_ratio + conflicts_ratio) / 3.0
        result.constraint_score = round(min(0.85, raw_partial * 0.85), 6)

    # 4. Independent cost recomputation & optimality grading
    if result.coverage_ok:
        actual_cost = sum(int(costs[t][assignments[t]]) for t in tasks)
        result.actual_cost = actual_cost
        result.cost_reported_matches = abs(result.reported_cost - actual_cost) < 1e-6
        if not result.cost_reported_matches:
            result.violations.append(
                f"Cost mismatch: reported total_cost={raw_total_cost}, "
                f"but actual assignment cost={actual_cost}."
            )

        # Anti-reward-hacking: only feasible schedules with honest total_cost
        # can earn optimality credit.
        if result.all_constraints_ok and result.cost_reported_matches:
            if actual_cost <= optimal_cost:
                result.is_optimal = True
                result.optimality_score = 1.0
            else:
                result.is_optimal = False
                # Smooth partial credit for feasible suboptimal solutions,
                # preserving a clear bonus jump for exact optimality.
                ratio = optimal_cost / max(actual_cost, 1)
                result.optimality_score = round(max(0.0, min(0.75, 0.75 * ratio)), 6)
                result.violations.append(
                    f"Suboptimal schedule: actual_cost={actual_cost} > optimal_cost={optimal_cost}."
                )

    return result


def compute_grpo_reward(
    sandbox_result: Any,
    problem_spec: Union[str, Dict[str, Any]],
) -> Tuple[float, Dict[str, Any]]:
    """Compute composite GRPO reward from sandbox execution and ground-truth validation.

    Reward formula:
      - Safety violation (disallowed import/builtin/dunder): -1.0
      - Otherwise: 0.2 * syntax_score + 0.5 * constraint_score + 0.3 * optimality_score
    """
    if sandbox_result.safety_violation:
        return -1.0, {
            "syntax_score": 0.0,
            "constraint_score": 0.0,
            "optimality_score": 0.0,
            "safety_violation": True,
            "is_optimal": False,
            "all_constraints_ok": False,
            "error": sandbox_result.error,
        }

    if sandbox_result.extracted_code is None or sandbox_result.syntax_error:
        syntax_score = 0.0
    elif sandbox_result.success and sandbox_result.parsed_json is not None:
        syntax_score = 1.0
    else:
        # Code was extracted and syntactically valid Python, but errored/timed out
        # or failed to emit JSON.
        syntax_score = 0.35

    constraint_score = 0.0
    optimality_score = 0.0
    is_optimal = False
    all_constraints_ok = False
    violations: List[str] = []

    if sandbox_result.parsed_json is not None:
        val = validate_schedule(sandbox_result.parsed_json, problem_spec)
        if not val.valid_format:
            syntax_score = min(syntax_score, 0.5)
        constraint_score = val.constraint_score
        optimality_score = val.optimality_score
        is_optimal = val.is_optimal
        all_constraints_ok = val.all_constraints_ok
        violations = val.violations

    reward = round(
        0.2 * syntax_score + 0.5 * constraint_score + 0.3 * optimality_score, 6
    )
    return reward, {
        "syntax_score": syntax_score,
        "constraint_score": constraint_score,
        "optimality_score": optimality_score,
        "safety_violation": False,
        "is_optimal": is_optimal,
        "all_constraints_ok": all_constraints_ok,
        "violations": violations,
        "error": sandbox_result.error,
    }
