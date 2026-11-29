"""Messy Natural-Language Scheduling + Z3 UNSAT Conflict Proof Suite.

Generates realistic messy workplace scheduling requests (Slack/email style with
human names and realistic engineering/hospital tasks) covering BOTH:
  1. Feasible optimization instances (with exact CP-SAT optimal_cost), AND
  2. Deliberately IMPOSSIBLE (UNSAT) instances where the agent must prove
     unsatisfiability and return a verified minimal unsatisfiable core (MUS)
     explaining *which* constraints conflict (powered by Z3 `assert_and_track`).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import z3
from ortools.sat.python import cp_model

from verifier_sandbox import verify_completion

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUT_JSON = RESULTS_DIR / "messy_unsat_suite.json"

WORKER_NAMES = ["Maya", "Devon", "Priya", "Carlos", "Elena", "Marcus", "Sora"]
TASK_NAMES = [
    "Auth Migration",
    "DB Failover Drill",
    "Checkout Hotfix",
    "Telemetry Pipeline",
    "Billing Audit",
    "GPU Cluster Upgrade",
    "Search Reindex",
    "API Rate Limiter",
    "Incident Triage",
]


def solve_z3_with_named_unsat_core(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Run Z3 with `assert_and_track` to prove UNSAT and extract human-readable conflicting rules."""
    s = z3.Solver()
    workers = spec["workers"]
    tasks = spec["tasks"]
    conflicts = spec["conflicts"]
    unavailable = spec["unavailable"]

    wids = [w["id"] for w in workers]
    tids = [t["id"] for t in tasks]
    x = {(t, w): z3.Int(f"x_{t}_{w}") for t in tids for w in wids}

    for (t, w), var in x.items():
        s.add(var >= 0, var <= 1)

    for t in tids:
        s.assert_and_track(
            z3.Sum([x[(t, w)] for w in wids]) == 1,
            f"coverage:{t}",
        )

    load_map = {t["id"]: int(t["load"]) for t in tasks}
    for w_info in workers:
        w = w_info["id"]
        cap = int(w_info["capacity"])
        s.assert_and_track(
            z3.Sum([load_map[t] * x[(t, w)] for t in tids]) <= cap,
            f"capacity:{w}(cap={cap})",
        )

    for t1, t2 in conflicts:
        s.assert_and_track(
            z3.And([x[(t1, w)] + x[(t2, w)] <= 1 for w in wids]),
            f"conflict:{t1}!={t2}",
        )

    for t, w in unavailable:
        s.assert_and_track(x[(t, w)] == 0, f"unavail:{t}!={w}")

    status = s.check()
    if status == z3.unsat:
        core = sorted(str(c) for c in s.unsat_core())
        return {"status": "UNSAT", "unsat_core": core}
    return {"status": "SAT", "unsat_core": []}


def _solve_cpsat(spec: Dict[str, Any]) -> Optional[Tuple[int, Dict[str, str]]]:
    model = cp_model.CpModel()
    workers = spec["workers"]
    tasks = spec["tasks"]
    costs = spec["costs"]
    conflicts = spec["conflicts"]
    unavail = {(p[0], p[1]) for p in spec["unavailable"]}
    wids = [w["id"] for w in workers]
    tids = [t["id"] for t in tasks]

    x = {(t, w): model.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}
    for t, w in unavail:
        model.Add(x[(t, w)] == 0)
    for t in tids:
        model.Add(sum(x[(t, w)] for w in wids) == 1)
    load_map = {t["id"]: t["load"] for t in tasks}
    for w in workers:
        model.Add(sum(load_map[t] * x[(t, w["id"])] for t in tids) <= w["capacity"])
    for t1, t2 in conflicts:
        for w in wids:
            model.Add(x[(t1, w)] + x[(t2, w)] <= 1)
    model.Minimize(sum(costs[t][w] * x[(t, w)] for t in tids for w in wids))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 1.5
    solver.parameters.num_search_workers = 1
    if solver.Solve(model) != cp_model.OPTIMAL:
        return None
    assign = {t: next(w for w in wids if solver.Value(x[(t, w)]) == 1) for t in tids}
    return int(round(solver.ObjectiveValue())), assign


def render_messy_prompt(spec: Dict[str, Any], rng: random.Random) -> str:
    """Render a scheduling spec as a realistic messy Slack/email operations request."""
    w_names = spec["worker_names"]
    t_names = spec["task_names"]
    openers = [
        "Hey team — trying to lock in this week's on-call & sprint roster before standup.",
        "Quick ops note: we need to assign these engineering tickets across the shift crew at minimum cost.",
        "Hi! Can you figure out the cheapest valid shift schedule for the team below (or tell me if it's impossible and exactly which rules clash)?",
    ]
    lines = [rng.choice(openers), ""]
    lines.append("People available this sprint (ID, name, max hours):")
    for w in spec["workers"]:
        lines.append(f"  - {w_names[w['id']]} ({w['id']}) can handle at most {w['capacity']} hrs.")

    lines.append("\nWork items that MUST each be owned by exactly one person:")
    for t in spec["tasks"]:
        costs_txt = ", ".join(
            f"{w_names[w['id']]} ({w['id']}): ${spec['costs'][t['id']][w['id']]}"
            for w in spec["workers"]
        )
        lines.append(f"  - {t_names[t['id']]} ({t['id']}, {t['load']} hrs) — cost by owner: {costs_txt}")

    if spec["conflicts"]:
        lines.append("\nHard scheduling clashes (same person CANNOT take both):")
        for a, b in spec["conflicts"]:
            lines.append(f"  - {t_names[a]} ({a}) and {t_names[b]} ({b}) overlap in time.")

    if spec["unavailable"]:
        lines.append("\nPTO / missing access (cannot be assigned):")
        for t, w in spec["unavailable"]:
            lines.append(f"  - {w_names[w]} ({w}) is blocked from taking {t_names[t]} ({t}).")

    lines.append(
        "\nWrite a Python script using `z3` or `ortools` inside ```python ... ``` that:\n"
        "- If a feasible optimal schedule exists, prints ONLY: "
        '{"status": "OPTIMAL", "assignments": {"T0": "W0", ...}, "total_cost": <int>}\n'
        "- If NO feasible schedule exists, proves UNSAT (using Z3 `assert_and_track` / `unsat_core`) "
        'and prints ONLY: {"status": "UNSAT", "unsat_core": [<conflicting constraint labels>]}'
    )
    return "\n".join(lines)


def generate_messy_unsat_suite(
    num_feasible: int = 15,
    num_unsat: int = 15,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    records: List[Dict[str, Any]] = []

    # 1. Feasible messy problems
    while sum(1 for r in records if r["ground_truth_status"] == "OPTIMAL") < num_feasible:
        nw = rng.randint(3, 4)
        nt = rng.randint(6, 8)
        wids = [f"W{i}" for i in range(nw)]
        tids = [f"T{i}" for i in range(nt)]
        loads = [rng.randint(1, 4) for _ in range(nt)]
        total_cap = int(round(sum(loads) * rng.uniform(1.25, 1.45)))
        max_l = max(loads)
        caps = [max(max_l, total_cap // nw) for _ in range(nw)]
        for _ in range(max(0, total_cap - sum(caps))):
            caps[rng.randrange(nw)] += 1

        workers = [{"id": w, "capacity": c} for w, c in zip(wids, caps)]
        tasks = [{"id": t, "load": l} for t, l in zip(tids, loads)]
        costs = {t: {w: rng.randint(10, 50) for w in wids} for t in tids}
        all_pairs = [[tids[i], tids[j]] for i in range(nt) for j in range(i + 1, nt)]
        conflicts = sorted(rng.sample(all_pairs, rng.randint(2, 4)))
        all_tw = [[t, w] for t in tids for w in wids]
        unavailable = sorted(rng.sample(all_tw, rng.randint(1, 3)))

        spec: Dict[str, Any] = {
            "problem_id": f"messy_opt_{len(records):03d}",
            "difficulty": "messy_feasible",
            "workers": workers,
            "tasks": tasks,
            "costs": costs,
            "conflicts": conflicts,
            "unavailable": unavailable,
            "worker_names": {w: WORKER_NAMES[i] for i, w in enumerate(wids)},
            "task_names": {t: TASK_NAMES[i] for i, t in enumerate(tids)},
        }
        solved = _solve_cpsat(spec)
        if solved is None:
            continue
        opt_cost, ref_assign = solved
        spec["optimal_cost"] = opt_cost
        spec["reference_assignments"] = ref_assign
        records.append(
            {
                "problem_id": spec["problem_id"],
                "ground_truth_status": "OPTIMAL",
                "conflict_reason": None,
                "prompt": render_messy_prompt(spec, rng),
                "problem_spec": json.dumps(spec, sort_keys=True),
                "ground_truth_unsat_core": [],
            }
        )

    # 2. Deliberately UNSAT messy problems (3 distinct conflict archetypes)
    archetypes = ["clique_conflict", "capacity_overload", "availability_deadlock"]
    unsat_count = 0
    while unsat_count < num_unsat:
        archetype = archetypes[unsat_count % len(archetypes)]
        nw = 3
        nt = rng.randint(6, 7)
        wids = [f"W{i}" for i in range(nw)]
        tids = [f"T{i}" for i in range(nt)]
        loads = [rng.randint(2, 4) for _ in range(nt)]
        caps = [max(loads) + 3 for _ in range(nw)]
        costs = {t: {w: rng.randint(10, 50) for w in wids} for t in tids}
        conflicts: List[List[str]] = []
        unavailable: List[List[str]] = []

        if archetype == "clique_conflict":
            # 4 mutually conflicting tasks cannot fit on 3 workers (pigeonhole K4 > 3)
            clique = tids[:4]
            conflicts = [[clique[i], clique[j]] for i in range(4) for j in range(i + 1, 4)]
            reason = f"4-task conflict clique {clique} cannot be assigned across only 3 workers."
        elif archetype == "capacity_overload":
            # Total capacity strictly smaller than total load
            tot = sum(loads)
            target_cap = tot - rng.randint(2, 4)
            caps = [target_cap // nw for _ in range(nw)]
            for i in range(target_cap - sum(caps)):
                caps[i] += 1
            conflicts = [[tids[0], tids[1]]]
            reason = f"Total required load ({tot} hrs) exceeds combined team capacity ({sum(caps)} hrs)."
        else:
            # 3 mutually conflicting tasks restricted to only 2 workers (W2 unavailable for all 3)
            triple = tids[:3]
            conflicts = [[triple[i], triple[j]] for i in range(3) for j in range(i + 1, 3)]
            unavailable = [[t, "W2"] for t in triple]
            reason = f"3 mutually conflicting tasks {triple} are all blocked from W2, leaving only 2 workers."

        workers = [{"id": w, "capacity": c} for w, c in zip(wids, caps)]
        tasks = [{"id": t, "load": l} for t, l in zip(tids, loads)]
        spec = {
            "problem_id": f"messy_unsat_{unsat_count:03d}",
            "difficulty": f"messy_unsat_{archetype}",
            "workers": workers,
            "tasks": tasks,
            "costs": costs,
            "conflicts": sorted(conflicts),
            "unavailable": sorted(unavailable),
            "worker_names": {w: WORKER_NAMES[i] for i, w in enumerate(wids)},
            "task_names": {t: TASK_NAMES[i] for i, t in enumerate(tids)},
            "optimal_cost": -1,
        }
        z3_res = solve_z3_with_named_unsat_core(spec)
        if z3_res["status"] != "UNSAT" or not z3_res["unsat_core"]:
            continue

        records.append(
            {
                "problem_id": spec["problem_id"],
                "ground_truth_status": "UNSAT",
                "conflict_reason": reason,
                "prompt": render_messy_prompt(spec, rng),
                "problem_spec": json.dumps(spec, sort_keys=True),
                "ground_truth_unsat_core": z3_res["unsat_core"],
            }
        )
        unsat_count += 1

    return records


def demo_unsat_sandbox_roundtrip(sample_unsat: Dict[str, Any]) -> Dict[str, Any]:
    """Verify our AST-rewriting sandbox extracts a live Z3 UNSAT core on a messy UNSAT problem."""
    spec = json.loads(sample_unsat["problem_spec"])
    code = f"""```python
import json
from z3 import Int, Solver, Sum, And

spec = {json.dumps(spec)}
s = Solver()
wids = [w["id"] for w in spec["workers"]]
tids = [t["id"] for t in spec["tasks"]]
x = {{(t, w): Int(f"x_{{t}}_{{w}}") for t in tids for w in wids}}
for v in x.values():
    s.add(v >= 0, v <= 1)
for t in tids:
    s.add(Sum([x[(t, w)] for w in wids]) == 1)
loads = {{t["id"]: t["load"] for t in spec["tasks"]}}
for w in spec["workers"]:
    s.add(Sum([loads[t] * x[(t, w["id"])] for t in tids]) <= w["capacity"])
for a, b in spec["conflicts"]:
    s.add(And([x[(a, w)] + x[(b, w)] <= 1 for w in wids]))
for t, w in spec["unavailable"]:
    s.add(x[(t, w)] == 0)

res = s.check()
print(json.dumps({{"status": "UNSAT" if str(res) == "unsat" else "SAT", "unsat_core": [str(c) for c in s.unsat_core()]}}))
```"""
    sres = verify_completion(code, timeout=1.5, enable_unsat_tracking=True)
    return {
        "sandbox_success": sres.success,
        "parsed_json": sres.parsed_json,
        "ast_tracked_core": sres.unsat_core,
        "execution_time_s": round(sres.execution_time_s, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Messy NL + UNSAT Conflict Proof benchmark suite.")
    parser.add_argument("--feasible", type=int, default=15)
    parser.add_argument("--unsat", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records = generate_messy_unsat_suite(
        num_feasible=args.feasible, num_unsat=args.unsat, seed=args.seed
    )
    sample_unsat = next(r for r in records if r["ground_truth_status"] == "UNSAT")
    roundtrip = demo_unsat_sandbox_roundtrip(sample_unsat)

    payload = {
        "total": len(records),
        "num_feasible": sum(1 for r in records if r["ground_truth_status"] == "OPTIMAL"),
        "num_unsat": sum(1 for r in records if r["ground_truth_status"] == "UNSAT"),
        "sandbox_unsat_roundtrip_check": roundtrip,
        "problems": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"Generated {len(records)} messy problems ({payload['num_feasible']} feasible, "
        f"{payload['num_unsat']} UNSAT) -> {OUT_JSON}\n"
        f"Sandbox Z3 AST-tracked UNSAT roundtrip: {roundtrip}",
        flush=True,
    )


if __name__ == "__main__":
    main()
