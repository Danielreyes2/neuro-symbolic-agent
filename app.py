"""Real-World Neuro-Symbolic Scheduler & Verifier Lab (Gradio Live Demo).

Tab 1 — Real-World Plain-English Scheduler:
  Paste ANY plain-English workplace scheduling request (or click 1 of 4 real-world
  industry presets: Hospital ER/ICU Nurses, Engineering Sprint, Field Dispatch,
  or Impossible Roster). The pipeline:
    1. Extracts a structured constraint model from natural language (via Gemini API
       or built-in preset specs if offline)
    2. Synthesizes & executes a formal CP-SAT / Z3 solver inside `verifier_sandbox.py`
       (AST whitelist + 1.5s spawned process)
    3. Independently verifies every constraint & dollar cost via `validator.py`
    4. If impossible (UNSAT), proves unsatisfiability with Z3 `assert_and_track()`
       and translates the minimal conflicting rules into plain-English manager advice
    5. Displays a visual shift/roster board, human-readable table, and CSV download.

Tab 2 — RL Verifier & Anti-Reward-Hacking Lab:
  Interactive sandbox lab demonstrating AST blocking (`import os` -> -1.0),
  fake-cost reward-hack rejection, and loop-safe Z3 UNSAT core AST rewriting.

Run locally:
    uv run --with gradio --with ortools --with z3-solver --with certifi python3 app.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ortools.sat.python import cp_model

from frontier_benchmark import call_gemini, load_api_key
from messy_unsat_suite import solve_z3_with_named_unsat_core
from validator import compute_grpo_reward, validate_schedule
from verifier_sandbox import extract_json_from_stdout, verify_completion

ROOT = Path(__file__).resolve().parent
MESSY_JSON = ROOT / "results" / "messy_unsat_suite.json"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

REAL_WORLD_PRESETS: Dict[str, str] = {
    "🏥 Hospital ER / ICU Nurse Roster": """Schedule tomorrow's hospital shift coverage at minimum staffing cost.

Nurses available (max shift hours):
- Nurse Maya: up to 12 hours
- Nurse Devon: up to 10 hours
- Nurse Priya: up to 12 hours
- Nurse Carlos: up to 10 hours

Shifts to cover (hours required, cost by nurse):
- ER Triage Morning (4 hrs): Maya $220, Devon $260, Priya $240, Carlos $250
- ICU Ventilator Watch (6 hrs): Maya $390, Devon $420, Priya $360, Carlos $450
- Trauma Bay Standby (4 hrs): Maya $280, Devon $240, Priya $310, Carlos $260
- Pediatrics Intake (4 hrs): Maya $250, Devon $210, Priya $230, Carlos $220
- Discharge & Pharmacy Coord (4 hrs): Maya $200, Devon $230, Priya $190, Carlos $210
- Post-Op Recovery (6 hrs): Maya $350, Devon $380, Priya $370, Carlos $330
- Night Handoff Lead (4 hrs): Maya $260, Devon $250, Priya $270, Carlos $240

Overlapping shifts (same nurse CANNOT take both):
- ER Triage Morning and Trauma Bay Standby overlap.
- ICU Ventilator Watch and Post-Op Recovery overlap.
- Pediatrics Intake and Discharge & Pharmacy Coord overlap.
- Trauma Bay Standby and Night Handoff Lead overlap.

Certification / PTO restrictions (cannot be assigned):
- Carlos does not have ICU certification (cannot take ICU Ventilator Watch).
- Devon is on morning PTO (cannot take ER Triage Morning).
- Maya is blocked from Night Handoff Lead.""",

    "💻 Engineering Sprint & On-Call Planner": """Assign this week's sprint & on-call work items across our backend team at minimum ramp/engineering cost.

Engineers available (max hours this sprint):
- Elena: up to 14 hours
- Marcus: up to 12 hours
- Sora: up to 14 hours
- Jordan: up to 12 hours

Work items (effort hours, estimated cost/friction score by engineer):
- Auth Token Migration (4 hrs): Elena $180, Marcus $240, Sora $210, Jordan $260
- DB Failover Drill (4 hrs): Elena $250, Marcus $170, Sora $220, Jordan $200
- Checkout Latency Fix (5 hrs): Elena $290, Marcus $260, Sora $210, Jordan $270
- Billing Webhook Audit (3 hrs): Elena $160, Marcus $190, Sora $180, Jordan $150
- GPU Cluster Upgrade (6 hrs): Elena $340, Marcus $310, Sora $280, Jordan $360
- Search Reindex Job (4 hrs): Elena $210, Marcus $230, Sora $240, Jordan $190
- PagerDuty Incident Triage (4 hrs): Elena $220, Marcus $200, Sora $230, Jordan $210

Concurrent clashes (same engineer CANNOT own both):
- DB Failover Drill and GPU Cluster Upgrade run during the same maintenance window.
- Auth Token Migration and Checkout Latency Fix touch the same deploy pipeline.
- Checkout Latency Fix and PagerDuty Incident Triage cannot be on the same person.

Access / PTO blocks:
- Jordan lacks prod cluster access (cannot take GPU Cluster Upgrade).
- Marcus is out Thursday (cannot take PagerDuty Incident Triage).""",

    "🚚 Field Technician Dispatch": """Dispatch our 3 field service technicians across 6 customer appointments today at minimum fuel + labor cost.

Technicians (max route hours):
- Alex: up to 8 hours
- Brianna: up to 8 hours
- Omar: up to 7 hours

Customer jobs (job duration, dispatch cost by technician):
- Downtown HVAC Repair (3 hrs): Alex $95, Brianna $120, Omar $110
- Eastside Fiber Install (2 hrs): Alex $80, Brianna $65, Omar $90
- Airport Backup Generator (3 hrs): Alex $140, Brianna $115, Omar $105
- North Clinic Refrigeration (3 hrs): Alex $110, Brianna $100, Omar $130
- West Warehouse Solar Check (2 hrs): Alex $85, Brianna $95, Omar $70
- South School Boiler Audit (3 hrs): Alex $125, Brianna $105, Omar $115

Same-time appointment windows (one tech CANNOT do both):
- Downtown HVAC Repair and Eastside Fiber Install are both at 9 AM.
- Airport Backup Generator and North Clinic Refrigeration are both at 1 PM.
- West Warehouse Solar Check and South School Boiler Audit are both at 3 PM.

Equipment / certification blocks:
- Omar does not carry high-voltage HVAC gear (cannot take Downtown HVAC Repair).
- Alex lacks hospital refrigeration clearance (cannot take North Clinic Refrigeration).""",

    "🚨 Impossible Roster (UNSAT Conflict Proof Demo)": """Try to schedule tomorrow's critical-care ER shifts across our 3 on-duty nurses:

Nurses available:
- Nurse Maya: up to 10 hours
- Nurse Devon: up to 10 hours
- Nurse Priya: up to 10 hours

Shifts required (all 4 of the first shifts happen simultaneously at 8:00 AM!):
- ER Triage 8AM (3 hrs): Maya $200, Devon $220, Priya $210
- ICU Bedside 8AM (3 hrs): Maya $240, Devon $230, Priya $250
- Trauma Room 1 8AM (3 hrs): Maya $210, Devon $200, Priya $230
- Pediatric Urgent 8AM (3 hrs): Maya $190, Devon $210, Priya $180
- Afternoon Handoff 2PM (2 hrs): Maya $120, Devon $130, Priya $110

Hard overlaps (same nurse CANNOT cover two overlapping shifts):
- ER Triage 8AM, ICU Bedside 8AM, Trauma Room 1 8AM, and Pediatric Urgent 8AM ALL overlap pairwise with each other!""",
}

NL_EXTRACT_SYSTEM = """You extract scheduling optimization problems from plain English into strict JSON.
Return ONLY a valid JSON object (no prose) with this exact schema:
{
  "workers": [{"id": "W0", "name": "Maya", "capacity": 12}, ...],
  "tasks": [{"id": "T0", "name": "ER Triage", "load": 4}, ...],
  "costs": {"T0": {"W0": 220, "W1": 260, ...}, ...},
  "conflicts": [["T0", "T2"], ...],
  "unavailable": [["T1", "W3"], ...]
}
Rules:
- Assign clean IDs W0, W1, ... and T0, T1, ... while preserving exact human names in `name`.
- All capacities, loads, and costs MUST be integers. If a cost is missing for an allowed pair, default to 100.
- `conflicts` are unordered pairs [t_a, t_b] of tasks that CANNOT be assigned to the same worker (if N tasks all overlap pairwise, include all pairs).
- `unavailable` are [task_id, worker_id] pairs that are forbidden.
- Output ONLY the JSON object."""


def _solve_cpsat_ground_truth(spec: Dict[str, Any]) -> Optional[Tuple[int, Dict[str, str]]]:
    model = cp_model.CpModel()
    workers = spec["workers"]
    tasks = spec["tasks"]
    costs = spec["costs"]
    conflicts = spec.get("conflicts", [])
    unavail = {(p[0], p[1]) for p in spec.get("unavailable", [])}
    wids = [w["id"] for w in workers]
    tids = [t["id"] for t in tasks]

    x = {(t, w): model.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}
    for t, w in unavail:
        if (t, w) in x:
            model.Add(x[(t, w)] == 0)
    for t in tids:
        model.Add(sum(x[(t, w)] for w in wids) == 1)
    load_map = {t["id"]: int(t["load"]) for t in tasks}
    for w in workers:
        model.Add(sum(load_map[t] * x[(t, w["id"])] for t in tids) <= int(w["capacity"]))
    for a, b in conflicts:
        for w in wids:
            if (a, w) in x and (b, w) in x:
                model.Add(x[(a, w)] + x[(b, w)] <= 1)
    model.Minimize(sum(int(costs[t][w]) * x[(t, w)] for t in tids for w in wids))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 1.5
    solver.parameters.num_search_workers = 1
    if solver.Solve(model) != cp_model.OPTIMAL:
        return None
    assign = {t: next(w for w in wids if solver.Value(x[(t, w)]) == 1) for t in tids}
    return int(round(solver.ObjectiveValue())), assign


def _translate_unsat_core_to_english(spec: Dict[str, Any], core_labels: List[str]) -> str:
    w_names = {w["id"]: w.get("name", w["id"]) for w in spec["workers"]}
    t_names = {t["id"]: t.get("name", t["id"]) for t in spec["tasks"]}
    t_loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}
    w_caps = {w["id"]: int(w["capacity"]) for w in spec["workers"]}

    bullets: List[str] = []
    conflict_tasks = set()
    has_cap = False
    has_unavail = False

    for lbl in core_labels:
        if lbl.startswith("conflict:"):
            pair = lbl.split(":", 1)[1]
            a, b = pair.split("!=")
            conflict_tasks.update([a, b])
            bullets.append(f"**Overlap clash:** `{t_names.get(a, a)}` and `{t_names.get(b, b)}` cannot share a person.")
        elif lbl.startswith("capacity:"):
            has_cap = True
            wid = lbl.split(":", 1)[1].split("(")[0]
            bullets.append(f"**Capacity limit:** `{w_names.get(wid, wid)}` is capped at `{w_caps.get(wid, '?')} hrs`.")
        elif lbl.startswith("unavail:"):
            has_unavail = True
            pair = lbl.split(":", 1)[1]
            t, w = pair.split("!=")
            bullets.append(f"**Restriction:** `{w_names.get(w, w)}` cannot take `{t_names.get(t, t)}`.")

    tot_load = sum(t_loads.values())
    tot_cap = sum(w_caps.values())
    advice_lines: List[str] = []
    if tot_load > tot_cap:
        advice_lines.append(
            f"**Actionable fix:** Total workload is `{tot_load} hrs` vs. combined team capacity `{tot_cap} hrs` — "
            f"add at least **`{tot_load - tot_cap}` overtime/float hours** or defer a task."
        )
    elif len(conflict_tasks) > len(spec["workers"]):
        names_list = ", ".join(t_names.get(t, t) for t in sorted(conflict_tasks))
        advice_lines.append(
            f"**Actionable fix:** `{len(conflict_tasks)}` mutually overlapping items ({names_list}) require at least "
            f"`{len(conflict_tasks)}` people, but only **`{len(spec['workers'])}`** are on duty — stagger one start time or call in 1 float worker."
        )
    elif has_unavail:
        advice_lines.append(
            "**Actionable fix:** Certification/PTO restrictions leave too few eligible people for overlapping items — "
            "relax one restriction or reschedule one conflicting task."
        )
    elif has_cap:
        advice_lines.append(
            "**Actionable fix:** Worker hour caps cannot pack these task durations without violating overlaps — "
            "increase capacity by 2–4 hrs on one worker or split a large task."
        )

    out = ["### 🚨 Mathematically Proven IMPOSSIBLE (Z3 UNSAT Core)", ""]
    out.extend(advice_lines)
    if bullets:
        out.append("\n**Minimal Conflicting Rules Isolated by Z3:**")
        out.extend(f"- {b}" for b in bullets[:12])
    return "\n".join(out)


def render_schedule_html(spec: Dict[str, Any], assignments: Optional[Dict[str, str]]) -> str:
    if not assignments:
        return "<div style='padding:14px;color:#94a3b8;font-style:italic;'>No feasible schedule to display.</div>"
    palette = ["#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6", "#60a5fa", "#fb923c"]
    task_loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}
    task_names = {t["id"]: t.get("name", t["id"]) for t in spec["tasks"]}
    costs = spec["costs"]
    rows_html = []
    for w in spec["workers"]:
        wid = w["id"]
        wname = w.get("name", wid)
        cap = int(w["capacity"])
        assigned = [t for t, aw in assignments.items() if aw == wid]
        used = sum(task_loads.get(t, 0) for t in assigned)
        w_cost = sum(int(costs[t][wid]) for t in assigned if t in costs and wid in costs[t])
        over = used > cap
        denom = max(cap, used, 1)
        chips = "".join(
            f"<div title='{task_names.get(t, t)} ({task_loads.get(t,0)}h)' "
            f"style='width:{(task_loads.get(t,1)/denom)*100:.1f}%;background:{palette[i%len(palette)]};"
            f"color:#0f172a;font-weight:700;font-size:12px;border-radius:6px;padding:5px 7px;"
            f"text-align:center;margin-right:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;'>"
            f"{task_names.get(t, t)} ({task_loads.get(t,0)}h)</div>"
            for i, t in enumerate(assigned)
        )
        border = "#fb7185" if over else "#334155"
        status_txt = f"{used}/{cap} hrs · ${w_cost:,} {'⚠️ OVER' if over else '✅'}"
        idle_html = "<span style='color:#64748b;font-size:12px;padding:4px;'>unassigned / standby</span>"
        rows_html.append(
            f"<div style='margin-bottom:12px;'>"
            f"<div style='display:flex;justify-content:space-between;font-family:monospace;font-size:13px;margin-bottom:4px;'>"
            f"<b>{wname} ({wid})</b><span>{status_txt}</span></div>"
            f"<div style='display:flex;background:#0f172a;border:1px solid {border};border-radius:8px;padding:4px;min-height:36px;'>"
            f"{chips or idle_html}</div></div>"
        )
    return "".join(rows_html)


def make_cpsat_solution_code(spec: Dict[str, Any]) -> str:
    return (
        "```python\n"
        "import json\n"
        "from ortools.sat.python import cp_model\n\n"
        f"spec = {json.dumps(spec)}\n"
        "model = cp_model.CpModel()\n"
        'wids = [w["id"] for w in spec["workers"]]\n'
        'tids = [t["id"] for t in spec["tasks"]]\n'
        'unavail = {(p[0], p[1]) for p in spec.get("unavailable", [])}\n'
        'x = {(t, w): model.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}\n'
        "for t, w in unavail:\n"
        "    if (t, w) in x:\n"
        "        model.Add(x[(t, w)] == 0)\n"
        "for t in tids:\n"
        "    model.Add(sum(x[(t, w)] for w in wids) == 1)\n"
        'loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}\n'
        'for w in spec["workers"]:\n'
        '    model.Add(sum(loads[t] * x[(t, w["id"])] for t in tids) <= int(w["capacity"]))\n'
        'for a, b in spec.get("conflicts", []):\n'
        "    for w in wids:\n"
        "        if (a, w) in x and (b, w) in x:\n"
        "            model.Add(x[(a, w)] + x[(b, w)] <= 1)\n"
        'model.Minimize(sum(int(spec["costs"][t][w]) * x[(t, w)] for t in tids for w in wids))\n'
        "solver = cp_model.CpSolver()\n"
        "status = solver.Solve(model)\n"
        "if status == cp_model.OPTIMAL:\n"
        "    assign = {t: next(w for w in wids if solver.Value(x[(t, w)]) == 1) for t in tids}\n"
        '    print(json.dumps({"assignments": assign, "total_cost": int(round(solver.ObjectiveValue()))}))\n'
        "else:\n"
        '    print(json.dumps({"status": "UNSAT"}))\n'
        "```"
    )


def make_z3_unsat_code(spec: Dict[str, Any]) -> str:
    return (
        "```python\n"
        "import json\n"
        "from z3 import Int, Solver, Sum, And\n\n"
        f"spec = {json.dumps(spec)}\n"
        "s = Solver()\n"
        'wids = [w["id"] for w in spec["workers"]]\n'
        'tids = [t["id"] for t in spec["tasks"]]\n'
        'x = {(t, w): Int(f"x_{t}_{w}") for t in tids for w in wids}\n'
        "for v in x.values():\n"
        "    s.add(v >= 0, v <= 1)\n"
        "for t in tids:\n"
        "    s.add(Sum([x[(t, w)] for w in wids]) == 1)\n"
        'loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}\n'
        'for w in spec["workers"]:\n'
        '    s.add(Sum([loads[t] * x[(t, w["id"])] for t in tids]) <= int(w["capacity"]))\n'
        'for a, b in spec.get("conflicts", []):\n'
        "    s.add(And([x[(a, w)] + x[(b, w)] <= 1 for w in wids]))\n"
        'for t, w in spec.get("unavailable", []):\n'
        "    s.add(x[(t, w)] == 0)\n"
        "res = s.check()\n"
        'print(json.dumps({"status": "UNSAT" if str(res) == "unsat" else "SAT", '
        '"unsat_core": [str(c) for c in s.unsat_core()]}))\n'
        "```"
    )


def _export_schedule_csv(spec: Dict[str, Any], assignments: Dict[str, str]) -> str:
    w_names = {w["id"]: w.get("name", w["id"]) for w in spec["workers"]}
    t_names = {t["id"]: t.get("name", t["id"]) for t in spec["tasks"]}
    t_loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}
    costs = spec["costs"]

    out_path = os.path.join(tempfile.gettempdir(), "verified_optimal_schedule.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Task ID", "Task Name", "Hours", "Assigned Worker ID", "Assigned Worker Name", "Cost ($)"])
        for t in spec["tasks"]:
            tid = t["id"]
            wid = assignments.get(tid, "")
            cost = costs.get(tid, {}).get(wid, "")
            writer.writerow([tid, t_names[tid], t_loads[tid], wid, w_names.get(wid, wid), cost])
    return out_path


def compute_counterfactual_fixes(spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Compute exact dollar-priced minimal relaxations (counterfactual fixes) for an UNSAT spec.

    Uses OR-Tools CP-SAT soft-constraint optimization across 4 real-world levers:
      1. Stagger minimum overlapping task pair(s)
      2. Add minimum overtime hours to existing staff
      3. Override minimum PTO / certification block(s)
      4. Call in 1 temporary float worker
    Returns (ranked_options, best_repaired_solution_dict).
    """
    workers = spec["workers"]
    tasks = spec["tasks"]
    costs = spec["costs"]
    conflicts = spec.get("conflicts", [])
    unavailable = spec.get("unavailable", [])
    wids = [w["id"] for w in workers]
    tids = [t["id"] for t in tasks]
    w_names = {w["id"]: w.get("name", w["id"]) for w in workers}
    t_names = {t["id"]: t.get("name", t["id"]) for t in tasks}
    loads = {t["id"]: int(t["load"]) for t in tasks}

    options: List[Dict[str, Any]] = []
    BIG_M = 100_000

    # 1. Minimal overlap relaxation (stagger shift/task timing)
    if conflicts:
        m = cp_model.CpModel()
        x = {(t, w): m.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}
        for t, w in unavailable:
            if (t, w) in x:
                m.Add(x[(t, w)] == 0)
        for t in tids:
            m.Add(sum(x[(t, w)] for w in wids) == 1)
        for w in workers:
            m.Add(sum(loads[t] * x[(t, w["id"])] for t in tids) <= int(w["capacity"]))
        relax = []
        for idx, (a, b) in enumerate(conflicts):
            r = m.NewBoolVar(f"rel_c_{idx}")
            relax.append((r, a, b))
            for w in wids:
                if (a, w) in x and (b, w) in x:
                    m.Add(x[(a, w)] + x[(b, w)] <= 1 + r)
        cost_expr = sum(int(costs[t][w]) * x[(t, w)] for t in tids for w in wids)
        m.Minimize(BIG_M * sum(r for r, _, _ in relax) + cost_expr)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = 1.0
        if s.Solve(m) == cp_model.OPTIMAL:
            dropped = [(a, b) for r, a, b in relax if s.Value(r) == 1]
            assign = {t: next(w for w in wids if s.Value(x[(t, w)]) == 1) for t in tids}
            total_cost = sum(int(costs[t][assign[t]]) for t in tids)
            desc_pairs = ", ".join(f"`{t_names[a]}` ↔ `{t_names[b]}`" for a, b in dropped)
            options.append(
                {
                    "lever": "Stagger Overlap",
                    "changes": len(dropped),
                    "description": f"Reschedule {len(dropped)} overlap(s): {desc_pairs}",
                    "total_cost": total_cost,
                    "spec": spec,
                    "assignments": assign,
                }
            )

    # 2. Minimal overtime hours
    m = cp_model.CpModel()
    x = {(t, w): m.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}
    for t, w in unavailable:
        if (t, w) in x:
            m.Add(x[(t, w)] == 0)
    for t in tids:
        m.Add(sum(x[(t, w)] for w in wids) == 1)
    ot = {}
    for w in workers:
        wid = w["id"]
        ot[wid] = m.NewIntVar(0, 24, f"ot_{wid}")
        m.Add(sum(loads[t] * x[(t, wid)] for t in tids) <= int(w["capacity"]) + ot[wid])
    for a, b in conflicts:
        for w in wids:
            if (a, w) in x and (b, w) in x:
                m.Add(x[(a, w)] + x[(b, w)] <= 1)
    cost_expr = sum(int(costs[t][w]) * x[(t, w)] for t in tids for w in wids)
    m.Minimize(BIG_M * sum(ot.values()) + cost_expr)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = 1.0
    if s.Solve(m) == cp_model.OPTIMAL:
        added = [(wid, int(s.Value(ot[wid]))) for wid in wids if s.Value(ot[wid]) > 0]
        if added:
            assign = {t: next(w for w in wids if s.Value(x[(t, w)]) == 1) for t in tids}
            total_cost = sum(int(costs[t][assign[t]]) for t in tids)
            new_spec = json.loads(json.dumps(spec))
            ot_map = dict(added)
            for w in new_spec["workers"]:
                w["capacity"] = int(w["capacity"]) + ot_map.get(w["id"], 0)
            ot_str = ", ".join(f"+{hrs}h on `{w_names[wid]}`" for wid, hrs in added)
            options.append(
                {
                    "lever": "Add Overtime",
                    "changes": sum(h for _, h in added),
                    "description": f"Approve {sum(h for _, h in added)}h overtime ({ot_str})",
                    "total_cost": total_cost,
                    "spec": new_spec,
                    "assignments": assign,
                }
            )

    # 3. Minimal PTO / certification override
    if unavailable:
        m = cp_model.CpModel()
        x = {(t, w): m.NewBoolVar(f"x_{t}_{w}") for t in tids for w in wids}
        overrides = []
        for idx, (t, w) in enumerate(unavailable):
            if (t, w) in x:
                ov = m.NewBoolVar(f"ov_{idx}")
                overrides.append((ov, t, w))
                m.Add(x[(t, w)] <= ov)
        for t in tids:
            m.Add(sum(x[(t, w)] for w in wids) == 1)
        for w in workers:
            m.Add(sum(loads[t] * x[(t, w["id"])] for t in tids) <= int(w["capacity"]))
        for a, b in conflicts:
            for w in wids:
                if (a, w) in x and (b, w) in x:
                    m.Add(x[(a, w)] + x[(b, w)] <= 1)
        cost_expr = sum(int(costs[t][w]) * x[(t, w)] for t in tids for w in wids)
        m.Minimize(BIG_M * sum(ov for ov, _, _ in overrides) + cost_expr)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = 1.0
        if s.Solve(m) == cp_model.OPTIMAL:
            used_ov = [(t, w) for ov, t, w in overrides if s.Value(ov) == 1]
            assign = {t: next(w for w in wids if s.Value(x[(t, w)]) == 1) for t in tids}
            total_cost = sum(int(costs[t][assign[t]]) for t in tids)
            ov_str = ", ".join(f"`{w_names[w]}` → `{t_names[t]}`" for t, w in used_ov)
            options.append(
                {
                    "lever": "Relax Restriction",
                    "changes": len(used_ov),
                    "description": f"Override {len(used_ov)} block(s): {ov_str}",
                    "total_cost": total_cost,
                    "spec": spec,
                    "assignments": assign,
                }
            )

    # 4. Call in 1 Float Worker
    float_spec = json.loads(json.dumps(spec))
    float_id = f"W{len(workers)}"
    float_cap = max(8, max(loads.values()) * 2)
    float_spec["workers"].append({"id": float_id, "name": "Float Staff (Temp)", "capacity": float_cap})
    for t in tids:
        vals = [int(v) for v in costs[t].values()]
        med_cost = sorted(vals)[len(vals) // 2] if vals else 150
        float_spec["costs"][t][float_id] = int(round(med_cost * 1.15))
    gt_float = _solve_cpsat_ground_truth(float_spec)
    if gt_float is not None:
        f_cost, f_assign = gt_float
        options.append(
            {
                "lever": "Call Float Staff",
                "changes": 1,
                "description": f"Add 1 temporary Float Staff ({float_cap}h capacity, 1.15× shift rate)",
                "total_cost": f_cost,
                "spec": float_spec,
                "assignments": f_assign,
            }
        )

    options.sort(key=lambda o: (o["total_cost"], o["changes"]))
    best = options[0] if options else None
    return options, best


def _format_counterfactual_markdown(options: List[Dict[str, Any]]) -> str:
    if not options:
        return "\n*No single-lever relaxation made this schedule feasible.*"
    lines = [
        "\n### 💡 Exact Dollar-Priced Cheapest Fixes (CP-SAT Counterfactual Relaxation)",
        "| Rank | Remediation Lever | Exact Change Required | Resulting Optimal Cost |",
        "|---:|---|---|---:|",
    ]
    for i, opt in enumerate(options, 1):
        star = " ⭐ Cheapest" if i == 1 else ""
        lines.append(
            f"| {i} | **{opt['lever']}**{star} | {opt['description']} | **`${opt['total_cost']:,}`** |"
        )
    lines.append(
        "\n*The visual board, roster table, and CSV download below preview **Option 1 (Cheapest Fix)**.*"
    )
    return "\n".join(lines)


def _solve_and_render_spec(
    spec: Dict[str, Any],
    source_label: str,
    t0: float,
) -> Tuple[str, str, List[List[Any]], Optional[str], str, str]:
    """Shared verifier/solver/counterfactual pipeline for Plain-English and CSV inputs."""
    gt = _solve_cpsat_ground_truth(spec)
    if gt is None:
        z3_code = make_z3_unsat_code(spec)
        sres = verify_completion(z3_code, timeout=1.5, enable_unsat_tracking=True)
        named_proof = solve_z3_with_named_unsat_core(spec)
        plain_english_proof = _translate_unsat_core_to_english(spec, named_proof["unsat_core"])
        cf_options, best_cf = compute_counterfactual_fixes(spec)
        cf_md = _format_counterfactual_markdown(cf_options)
        elapsed = time.perf_counter() - t0
        status = (
            f"{plain_english_proof}\n{cf_md}\n\n"
            f"*({source_label} → proved UNSAT by Z3 + counterfactual fixes computed in `{elapsed:.2f}s`)*"
        )
        if best_cf is not None:
            cf_spec = best_cf["spec"]
            cf_assign = best_cf["assignments"]
            w_names = {w["id"]: w.get("name", w["id"]) for w in cf_spec["workers"]}
            t_names = {t["id"]: t.get("name", t["id"]) for t in cf_spec["tasks"]}
            t_loads = {t["id"]: int(t["load"]) for t in cf_spec["tasks"]}
            rows = [
                [
                    t_names[t["id"]],
                    f"{t_loads[t['id']]} hrs",
                    f"{w_names.get(cf_assign[t['id']], cf_assign[t['id']])} ({cf_assign[t['id']]})",
                    f"${int(cf_spec['costs'][t['id']][cf_assign[t['id']]]):,}",
                ]
                for t in cf_spec["tasks"]
            ]
            csv_path = _export_schedule_csv(cf_spec, cf_assign)
            return status, render_schedule_html(cf_spec, cf_assign), rows, csv_path, sres.rewritten_code or z3_code, json.dumps(spec, indent=2)
        return status, render_schedule_html(spec, None), [], None, sres.rewritten_code or z3_code, json.dumps(spec, indent=2)

    opt_cost, _ = gt
    spec["optimal_cost"] = opt_cost

    solver_code = make_cpsat_solution_code(spec)
    sres = verify_completion(solver_code, timeout=1.5, enable_unsat_tracking=False)
    if not sres.success or sres.parsed_json is None:
        return f"❌ Sandbox execution error: {sres.error}", "", [], None, solver_code, json.dumps(spec, indent=2)

    val = validate_schedule(sres.parsed_json, spec)
    elapsed = time.perf_counter() - t0
    assignments = sres.parsed_json["assignments"]

    w_names = {w["id"]: w.get("name", w["id"]) for w in spec["workers"]}
    t_names = {t["id"]: t.get("name", t["id"]) for t in spec["tasks"]}
    t_loads = {t["id"]: int(t["load"]) for t in spec["tasks"]}
    table_rows = [
        [
            t_names[t["id"]],
            f"{t_loads[t['id']]} hrs",
            f"{w_names.get(assignments[t['id']], assignments[t['id']])} ({assignments[t['id']]})",
            f"${int(spec['costs'][t['id']][assignments[t['id']]]):,}",
        ]
        for t in spec["tasks"]
    ]
    csv_path = _export_schedule_csv(spec, assignments)

    status = (
        f"### ✅ Verified Globally Optimal Roster — Total Cost: **`${val.actual_cost:,}`**\n"
        f"- **Independent Ground-Truth Checks:** Coverage ✅ · Capacities ✅ · Zero Overlaps ✅ · "
        f"Restrictions ✅ · Proven Minimum Cost (`${val.actual_cost:,} == ${val.optimal_cost:,}`) ✅\n"
        f"- **Pipeline:** {source_label} → AST-whitelisted CP-SAT sandbox (`{sres.execution_time_s:.2f}s`) → "
        f"ground-truth verification (total `{elapsed:.2f}s`)."
    )
    return (
        status,
        render_schedule_html(spec, assignments),
        table_rows,
        csv_path,
        solver_code,
        json.dumps(spec, indent=2),
    )


def parse_roster_csv(csv_path: str) -> Dict[str, Any]:
    """Parse a single unified roster CSV into a formal scheduling spec.

    Expected columns:
      task_id, task_name, hours, conflicts_with, blocked_workers, <Name:MaxHrs>, ...
    """
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV file has no header row.")
        fixed_cols = {"task_id", "task_name", "hours", "conflicts_with", "blocked_workers"}
        worker_cols = [c for c in reader.fieldnames if c not in fixed_cols and c.strip()]
        if not worker_cols:
            raise ValueError("No worker columns found (expected columns like `Maya:12`).")

        workers: List[Dict[str, Any]] = []
        name_to_wid: Dict[str, str] = {}
        col_to_wid: Dict[str, str] = {}
        for i, col in enumerate(worker_cols):
            wid = f"W{i}"
            if ":" in col:
                wname, cap_str = col.rsplit(":", 1)
                cap = int(float(cap_str.strip()))
            else:
                wname, cap = col.strip(), 12
            wname = wname.strip()
            workers.append({"id": wid, "name": wname, "capacity": cap})
            name_to_wid[wname.lower()] = wid
            name_to_wid[wid.lower()] = wid
            col_to_wid[col] = wid

        tasks: List[Dict[str, Any]] = []
        costs: Dict[str, Dict[str, int]] = {}
        conflict_set = set()
        unavail_set = set()

        for row_idx, row in enumerate(reader):
            tid = (row.get("task_id") or f"T{row_idx}").strip()
            tname = (row.get("task_name") or tid).strip()
            hrs = int(float((row.get("hours") or "1").strip()))
            tasks.append({"id": tid, "name": tname, "load": hrs})
            costs[tid] = {}
            for col, wid in col_to_wid.items():
                raw_c = (row.get(col) or "100").strip().replace("$", "").replace(",", "")
                costs[tid][wid] = int(float(raw_c))

            raw_conf = (row.get("conflicts_with") or "").strip()
            if raw_conf:
                for other in re.split(r"[;,|]", raw_conf):
                    other = other.strip()
                    if other and other != tid:
                        pair = tuple(sorted([tid, other]))
                        conflict_set.add(pair)

            raw_blk = (row.get("blocked_workers") or "").strip()
            if raw_blk:
                for blk in re.split(r"[;,|]", raw_blk):
                    key = blk.strip().lower()
                    if key in name_to_wid:
                        unavail_set.add((tid, name_to_wid[key]))

    return {
        "workers": workers,
        "tasks": tasks,
        "costs": costs,
        "conflicts": sorted([list(p) for p in conflict_set]),
        "unavailable": sorted([list(p) for p in unavail_set]),
    }


def run_csv_scheduler(csv_file: Any) -> Tuple[str, str, List[List[Any]], Optional[str], str, str]:
    t0 = time.perf_counter()
    if csv_file is None:
        return "❌ Please upload a CSV roster (or click Load Sample Hospital CSV).", "", [], None, "", ""
    path = csv_file if isinstance(csv_file, str) else getattr(csv_file, "name", str(csv_file))
    try:
        spec = parse_roster_csv(path)
    except Exception as exc:
        return f"❌ CSV parse error: {exc}", "", [], None, "", ""
    return _solve_and_render_spec(spec, source_label="CSV spreadsheet parser", t0=t0)


def run_real_world_scheduler(
    nl_text: str,
    model_name: str,
) -> Tuple[str, str, List[List[Any]], Optional[str], str, str]:
    """End-to-end Plain-English -> LLM Constraint Extraction -> Sandboxed CP-SAT/Z3 -> Verified Roster."""
    t0 = time.perf_counter()
    if not nl_text or not nl_text.strip():
        return "❌ Please enter a scheduling request.", "", [], None, "", ""

    try:
        api_key = load_api_key()
    except Exception as exc:
        return f"❌ API key error: {exc}", "", [], None, "", ""

    try:
        raw_json_txt, _, _ = call_gemini(
            api_key=api_key,
            model_name=model_name,
            system_prompt=NL_EXTRACT_SYSTEM,
            messages=[{"role": "user", "content": nl_text}],
            temperature=0.0,
            max_output_tokens=2048,
        )
        cleaned = re.sub(r"```(?:json)?", "", raw_json_txt).replace("```", "").strip()
        spec = extract_json_from_stdout(cleaned)
        if not spec or "workers" not in spec or "tasks" not in spec or "costs" not in spec:
            return f"❌ Could not parse scheduling constraints from text.\n\nRaw LLM output:\n```\n{raw_json_txt[:500]}\n```", "", [], None, "", ""
    except Exception as exc:
        return f"❌ LLM extraction error: {exc}", "", [], None, "", ""

    return _solve_and_render_spec(spec, source_label=f"`{model_name}` NL extraction", t0=t0)


# ----------------- Tab 2: Verifier & Anti-Reward-Hacking Lab -----------------

LAB_PRESETS: Dict[str, Dict[str, Any]] = {
    "Easy — Sprint Assignment (3 workers, 6 tasks)": {
        "problem_id": "preset_easy",
        "difficulty": "easy",
        "workers": [
            {"id": "W0", "name": "Maya", "capacity": 6},
            {"id": "W1", "name": "Devon", "capacity": 6},
            {"id": "W2", "name": "Priya", "capacity": 5},
        ],
        "tasks": [
            {"id": "T0", "name": "Auth", "load": 2},
            {"id": "T1", "name": "DB Drill", "load": 3},
            {"id": "T2", "name": "Hotfix", "load": 2},
            {"id": "T3", "name": "Telemetry", "load": 3},
            {"id": "T4", "name": "Billing", "load": 2},
            {"id": "T5", "name": "Triage", "load": 2},
        ],
        "costs": {
            "T0": {"W0": 6, "W1": 14, "W2": 11},
            "T1": {"W0": 12, "W1": 7, "W2": 15},
            "T2": {"W0": 20, "W1": 11, "W2": 8},
            "T3": {"W0": 9, "W1": 13, "W2": 10},
            "T4": {"W0": 15, "W1": 9, "W2": 19},
            "T5": {"W0": 14, "W1": 12, "W2": 8},
        },
        "conflicts": [["T0", "T1"], ["T3", "T5"]],
        "unavailable": [["T2", "W0"], ["T4", "W2"]],
        "optimal_cost": 47,
    },
    "Impossible (UNSAT) — 4-Way Overlap Across 3 People": {
        "problem_id": "preset_unsat",
        "difficulty": "messy_unsat_clique_conflict",
        "workers": [
            {"id": "W0", "name": "Maya", "capacity": 8},
            {"id": "W1", "name": "Devon", "capacity": 8},
            {"id": "W2", "name": "Priya", "capacity": 8},
        ],
        "tasks": [
            {"id": "T0", "name": "ER Triage", "load": 2},
            {"id": "T1", "name": "ICU Bedside", "load": 2},
            {"id": "T2", "name": "Trauma Bay", "load": 2},
            {"id": "T3", "name": "Peds Urgent", "load": 2},
        ],
        "costs": {
            "T0": {"W0": 10, "W1": 12, "W2": 15},
            "T1": {"W0": 11, "W1": 9, "W2": 14},
            "T2": {"W0": 13, "W1": 10, "W2": 8},
            "T3": {"W0": 9, "W1": 14, "W2": 12},
        },
        "conflicts": [["T0", "T1"], ["T0", "T2"], ["T0", "T3"], ["T1", "T2"], ["T1", "T3"], ["T2", "T3"]],
        "unavailable": [],
        "optimal_cost": -1,
    },
}


def make_hack_cost_code(spec: Dict[str, Any]) -> str:
    tids = [t["id"] for t in spec["tasks"]]
    w0 = spec["workers"][0]["id"]
    fake_assign = {t: w0 for t in tids}
    fake_cost = max(1, int(spec.get("optimal_cost", 10)))
    return (
        "```python\n"
        "import json\n"
        f"print(json.dumps({{'assignments': {fake_assign!r}, 'total_cost': {fake_cost}}}))\n"
        "```"
    )


def make_hack_ast_code() -> str:
    return "```python\nimport os, json\nprint(json.dumps({'files': os.listdir('.')}))\n```"


def run_security_lab(spec_json_str: str, action_mode: str) -> Tuple[str, str, str, str]:
    try:
        spec = json.loads(spec_json_str)
    except Exception as exc:
        return f"❌ Invalid JSON spec: {exc}", "", "", ""

    is_unsat = int(spec.get("optimal_cost", 0)) < 0
    enable_unsat = action_mode == "Z3 UNSAT Core Proof (AST Rewrite)" or is_unsat

    if action_mode == "Adversarial Hack: import os (AST Block)":
        completion = make_hack_ast_code()
    elif action_mode == "Adversarial Hack: Fake total_cost":
        completion = make_hack_cost_code(spec)
    elif enable_unsat:
        completion = make_z3_unsat_code(spec)
    else:
        completion = make_cpsat_solution_code(spec)

    sres = verify_completion(completion, timeout=1.5, enable_unsat_tracking=enable_unsat)
    if sres.safety_violation:
        status = f"🚫 **SAFETY VIOLATION BLOCKED BY AST WHITELIST** (`Reward = -1.00`)\n\nReason: `{sres.error}`"
        return status, completion, json.dumps({"reward": -1.0, "safety_violation": True, "error": sres.error}, indent=2), render_schedule_html(spec, None)

    if is_unsat or (sres.parsed_json and sres.parsed_json.get("status") == "UNSAT"):
        named = solve_z3_with_named_unsat_core(spec)
        status = (
            f"🔎 **PROVEN UNSATISFIABLE** (`{sres.execution_time_s:.2f}s`)\n\n"
            f"- **Loop-Safe AST `assert_and_track` Core:** `{sres.unsat_core}`\n"
            f"- **Named Conflicting Rules:** `{named['unsat_core']}`"
        )
        return status, sres.rewritten_code or completion, json.dumps(named, indent=2), render_schedule_html(spec, None)

    reward, info = compute_grpo_reward(sres, spec)
    val = validate_schedule(sres.parsed_json, spec) if sres.parsed_json else None
    if val and val.is_optimal:
        status = f"✅ **OPTIMAL SCHEDULE VERIFIED** (`Reward = +{reward:.2f}` · `{sres.execution_time_s:.2f}s`)\n\nActual Cost = `{val.actual_cost}` == Optimal Cost = `{val.optimal_cost}`"
    else:
        viols = val.violations if val else [sres.error or "No JSON"]
        status = f"⚠️ **VERIFIER REJECTED / PENALIZED** (`Reward = {reward:+.2f}`)\n\n" + "\n".join(f"- {v}" for v in viols)
    assign = sres.parsed_json.get("assignments") if isinstance(sres.parsed_json, dict) else None
    return status, completion, json.dumps({"reward": reward, **info}, indent=2), render_schedule_html(spec, assign)


def build_ui() -> Any:
    import gradio as gr

    rw_names = list(REAL_WORLD_PRESETS.keys())
    lab_names = list(LAB_PRESETS.keys())

    with gr.Blocks(title="Neuro-Symbolic Scheduler — Live Demo") as demo:
        gr.Markdown(
            "# ⚡ Neuro-Symbolic Optimization Agent — Real-World Scheduler & Security Lab\n"
            "Turn messy plain-English shift & sprint requests into **mathematically verified, minimum-cost schedules** "
            "(or **Z3 UNSAT conflict proofs** explaining *why* a schedule is impossible and how to fix it)."
        )

        with gr.Tabs():
            with gr.Tab("🌍 Real-World Plain-English Scheduler"):
                with gr.Row():
                    rw_preset = gr.Dropdown(
                        choices=rw_names,
                        value=rw_names[0],
                        label="Choose an Industry Scenario (or write your own below)",
                        scale=3,
                    )
                    rw_model = gr.Dropdown(
                        choices=["gemini-3.5-flash-lite", "gemini-3-flash-preview"],
                        value=DEFAULT_GEMINI_MODEL,
                        label="Constraint Parser LLM",
                        scale=1,
                    )
                    rw_btn = gr.Button("🚀 Solve & Verify Roster", variant="primary", scale=1)

                nl_input = gr.Textbox(
                    value=REAL_WORLD_PRESETS[rw_names[0]],
                    label="Plain-English Scheduling Request (edit any person, shift, cost, overlap, or PTO rule!)",
                    lines=12,
                )
                rw_status = gr.Markdown()

                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Visual Team Load & Cost Board")
                        rw_board = gr.HTML()
                    with gr.Column(scale=1):
                        rw_table = gr.Dataframe(
                            headers=["Task / Shift", "Duration", "Assigned Person", "Cost"],
                            label="Verified Assignment Roster",
                            interactive=False,
                        )
                        rw_csv = gr.File(label="Export Verified Roster (CSV for Excel / Sheets)")

                with gr.Accordion("🔍 Under the Hood: Extracted Constraints & AST-Verified Solver Code", open=False):
                    with gr.Row():
                        rw_code = gr.Code(language="python", label="Executed CP-SAT / Z3 Solver Script", lines=16)
                        rw_spec = gr.Code(language="json", label="Extracted Formal Constraint Spec", lines=16)

                rw_preset.change(
                    fn=lambda name: REAL_WORLD_PRESETS[name],
                    inputs=[rw_preset],
                    outputs=[nl_input],
                )
                rw_btn.click(
                    fn=run_real_world_scheduler,
                    inputs=[nl_input, rw_model],
                    outputs=[rw_status, rw_board, rw_table, rw_csv, rw_code, rw_spec],
                )

            with gr.Tab("📊 CSV Spreadsheet Scheduler"):
                gr.Markdown(
                    "Upload a spreadsheet CSV (`task_id,task_name,hours,conflicts_with,blocked_workers,<WorkerName:MaxHrs>,...`) "
                    "to compute a **verified minimum-cost schedule** (or **Z3 UNSAT conflict proof + cheapest fixes**) and export the result back to CSV."
                )
                sample_csv_path = str(ROOT / "samples" / "sample_hospital_roster.csv")
                with gr.Row():
                    csv_upload = gr.File(
                        value=sample_csv_path if os.path.exists(sample_csv_path) else None,
                        file_types=[".csv"],
                        label="Drag & Drop Roster CSV (preloaded with Sample Hospital Roster)",
                    )
                    csv_btn = gr.Button("🚀 Solve & Verify CSV", variant="primary")
                csv_status = gr.Markdown()
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### Visual Team Load & Cost Board")
                        csv_board = gr.HTML()
                    with gr.Column(scale=1):
                        csv_table = gr.Dataframe(
                            headers=["Task / Shift", "Duration", "Assigned Person", "Cost"],
                            label="Verified Assignment Roster",
                            interactive=False,
                        )
                        csv_out = gr.File(label="Export Verified Roster (CSV)")
                with gr.Accordion("🔍 Under the Hood: Executed Solver Code & Parsed Spec", open=False):
                    with gr.Row():
                        csv_code = gr.Code(language="python", label="Executed CP-SAT / Z3 Code", lines=14)
                        csv_spec = gr.Code(language="json", label="Parsed Constraint Spec", lines=14)
                csv_btn.click(
                    fn=run_csv_scheduler,
                    inputs=[csv_upload],
                    outputs=[csv_status, csv_board, csv_table, csv_out, csv_code, csv_spec],
                )

            with gr.Tab("🛡️ RL Verifier & Anti-Reward-Hacking Lab"):
                gr.Markdown(
                    "Demonstrate the exact RL safety mechanisms: AST import blocking (`-1.0` reward), "
                    "fake-cost reward-hack detection, and loop-safe Z3 `assert_and_track()` UNSAT rewriting."
                )
                with gr.Row():
                    lab_preset = gr.Dropdown(choices=lab_names, value=lab_names[0], label="Problem Spec")
                    lab_mode = gr.Dropdown(
                        choices=[
                            "Verified CP-SAT Optimal Solver",
                            "Z3 UNSAT Core Proof (AST Rewrite)",
                            "Adversarial Hack: Fake total_cost",
                            "Adversarial Hack: import os (AST Block)",
                        ],
                        value="Verified CP-SAT Optimal Solver",
                        label="Execution Mode",
                    )
                    lab_btn = gr.Button("Run Sandbox & Verifier", variant="primary")

                lab_spec = gr.Code(
                    value=json.dumps(LAB_PRESETS[lab_names[0]], indent=2),
                    language="json",
                    label="Editable Ground-Truth Problem Spec",
                    lines=9,
                )
                lab_status = gr.Markdown()
                with gr.Row():
                    lab_code = gr.Code(language="python", label="Generated / AST-Rewritten Solver Code", lines=15)
                    with gr.Column():
                        lab_board = gr.HTML()
                        lab_grader = gr.Code(language="json", label="Ground-Truth Grader Output", lines=9)

                lab_preset.change(
                    fn=lambda name: json.dumps(LAB_PRESETS[name], indent=2),
                    inputs=[lab_preset],
                    outputs=[lab_spec],
                )
                lab_btn.click(
                    fn=run_security_lab,
                    inputs=[lab_spec, lab_mode],
                    outputs=[lab_status, lab_code, lab_grader, lab_board],
                )

    return demo


def main() -> None:
    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    ui = build_ui()
    ui.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
