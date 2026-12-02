"""Sandboxed execution engine for LLM-generated symbolic solver scripts.

Extracts Python code from LLM completions, enforces an AST import & builtin
whitelist, optionally rewrites Z3 `s.add(...)` calls to `s.assert_and_track(...)`
for UNSAT core extraction, and executes the code inside a spawned
`multiprocessing.Process` with a hard timeout.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import multiprocessing
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

ALLOWED_IMPORTS: FrozenSet[str] = frozenset(
    {"z3", "ortools", "json", "math", "collections", "itertools"}
)

POKER_ALLOWED_IMPORTS: FrozenSet[str] = frozenset(
    {"random", "math", "json", "collections", "itertools", "ortools", "z3", "treys", "poker_tools"}
)

FORBIDDEN_CALLS: FrozenSet[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)

FORBIDDEN_ATTR_CALLS: FrozenSet[str] = frozenset(
    {
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)

SAFE_BUILTINS_NAMES: Tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "bool",
    "bytes",
    "chr",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "frozenset",
    "hash",
    "hex",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "RuntimeError",
    "ZeroDivisionError",
    "AssertionError",
    "StopIteration",
    "True",
    "False",
    "None",
)

_CODE_BLOCK_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class SandboxResult:
    """Structured result from extracting, checking, and executing LLM code."""

    extracted_code: Optional[str] = None
    rewritten_code: Optional[str] = None
    success: bool = False
    safety_violation: bool = False
    syntax_error: bool = False
    timed_out: bool = False
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    unsat_core: List[str] = field(default_factory=list)
    execution_time_s: float = 0.0


def extract_python_code(completion: str) -> Optional[str]:
    """Extract the final Python code block from an LLM completion.

    Prefers fenced code blocks appearing after any `<think>...</think>` section.
    Falls back to fenced blocks anywhere in the completion, or to raw Python if
    the stripped completion parses cleanly.
    """
    if not completion or not isinstance(completion, str):
        return None

    # Prefer text outside Qwen3-style <think> blocks.
    without_think = _THINK_BLOCK_RE.sub("", completion).strip()

    for candidate_text in (without_think, completion):
        matches = _CODE_BLOCK_RE.findall(candidate_text)
        if matches:
            # Prefer the last non-empty fenced block.
            for block in reversed(matches):
                cleaned = block.strip()
                if cleaned:
                    return cleaned

    # Fallback: raw Python code without markdown fences.
    if without_think:
        try:
            ast.parse(without_think)
            if any(
                kw in without_think
                for kw in ("import ", "from ", "json.dumps", "print(")
            ):
                return without_think
        except SyntaxError:
            pass

    return None


def validate_ast(
    code: str,
    allowed_imports: FrozenSet[str] = ALLOWED_IMPORTS,
) -> Tuple[bool, bool, Optional[str], Optional[ast.Module]]:
    """Parse and statically verify Python source against the security whitelist.

    Returns:
        (ok, is_safety_violation, error_message, parsed_tree)
        - If a SyntaxError occurs: (False, False, msg, None)
        - If a policy violation occurs: (False, True, msg, tree)
        - If clean: (True, False, None, tree)
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, False, f"SyntaxError: {exc}", None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in allowed_imports:
                    return (
                        False,
                        True,
                        f"Disallowed import: '{alias.name}' (allowed: {sorted(allowed_imports)})",
                        tree,
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, True, "Relative imports are disallowed", tree
            if not node.module:
                return False, True, "Empty import module is disallowed", tree
            root_pkg = node.module.split(".")[0]
            if root_pkg not in allowed_imports:
                return (
                    False,
                    True,
                    f"Disallowed import from: '{node.module}' (allowed: {sorted(allowed_imports)})",
                    tree,
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALLS:
                return False, True, f"Disallowed builtin call: '{func.id}'", tree
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_ATTR_CALLS:
                return False, True, f"Disallowed attribute call: '{func.attr}'", tree
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return (
                    False,
                    True,
                    f"Disallowed dunder attribute access: '{node.attr}'",
                    tree,
                )
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__import__", "__loader__", "__spec__"}:
                return False, True, f"Disallowed identifier: '{node.id}'", tree

    return True, False, None, tree


class _Z3AssertAndTrackRewriter(ast.NodeTransformer):
    """Rewrite Z3 `solver.add(c1, ...)` calls into `solver.assert_and_track(c, label)`.

    Uses static labels (`c_1`, `c_2`, ...) outside loops and a runtime counter
    inside `for`/`while` loops so repeated iterations never collide on Z3
    tracking label names.
    """

    def __init__(self, solver_names: Set[str]) -> None:
        super().__init__()
        self.solver_names = solver_names
        self.counter = 0
        self.loop_depth = 0
        self.used_runtime_counter = False

    def _is_solver_add_call(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self.solver_names
            and len(node.args) >= 1
            and not node.keywords
        )

    def _make_track_call(self, solver_node: ast.expr, constraint: ast.expr) -> ast.Call:
        self.counter += 1
        if self.loop_depth > 0:
            self.used_runtime_counter = True
            # f"c_{counter}_{len(_z3_tc)}" after _z3_tc.append(1)
            label_expr: ast.expr = ast.JoinedStr(
                values=[
                    ast.Constant(value=f"c_{self.counter}_"),
                    ast.FormattedValue(
                        value=ast.BoolOp(
                            op=ast.Or(),
                            values=[
                                ast.Call(
                                    func=ast.Attribute(
                                        value=ast.Name(id="_z3_tc", ctx=ast.Load()),
                                        attr="append",
                                        ctx=ast.Load(),
                                    ),
                                    args=[ast.Constant(value=1)],
                                    keywords=[],
                                ),
                                ast.Call(
                                    func=ast.Name(id="len", ctx=ast.Load()),
                                    args=[ast.Name(id="_z3_tc", ctx=ast.Load())],
                                    keywords=[],
                                ),
                            ],
                        ),
                        conversion=-1,
                    ),
                ]
            )
        else:
            label_expr = ast.Constant(value=f"c_{self.counter}")
        return ast.Call(
            func=ast.Attribute(
                value=solver_node,
                attr="assert_and_track",
                ctx=ast.Load(),
            ),
            args=[constraint, label_expr],
            keywords=[],
        )

    def visit_For(self, node: ast.For) -> ast.AST:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1
        return node

    def visit_Expr(self, node: ast.Expr) -> Any:
        self.generic_visit(node)
        if self._is_solver_add_call(node.value):
            call = node.value
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            stmts = [
                ast.Expr(value=self._make_track_call(call.func.value, arg))
                for arg in call.args
            ]
            return stmts if len(stmts) > 1 else stmts[0]
        return node


def _find_z3_solver_names(tree: ast.Module) -> Set[str]:
    """Identify variable names bound to Z3 `Solver()` instances (excluding `Optimize` and `set`)."""
    solver_names: Set[str] = set()
    non_solver_names: Set[str] = set()
    uses_z3 = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "z3" for a in node.names):
                uses_z3 = True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "z3":
                uses_z3 = True
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            ctor_name = None
            if isinstance(func, ast.Name):
                ctor_name = func.id
            elif isinstance(func, ast.Attribute):
                ctor_name = func.attr
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if ctor_name == "Solver":
                        solver_names.add(target.id)
                    elif ctor_name in {"Optimize", "set", "frozenset"}:
                        non_solver_names.add(target.id)

    if uses_z3 and not solver_names and "s" not in non_solver_names:
        solver_names.add("s")

    return solver_names - non_solver_names


def rewrite_z3_add_to_assert_and_track(code: str) -> str:
    """Rewrite Z3 `s.add(...)` calls to `s.assert_and_track(..., label)` via AST."""
    tree = ast.parse(code)
    solver_names = _find_z3_solver_names(tree)
    if not solver_names:
        return code
    rewriter = _Z3AssertAndTrackRewriter(solver_names)
    new_tree = rewriter.visit(tree)
    if rewriter.used_runtime_counter and isinstance(new_tree, ast.Module):
        init_stmt = ast.Assign(
            targets=[ast.Name(id="_z3_tc", ctx=ast.Store())],
            value=ast.List(elts=[], ctx=ast.Load()),
        )
        # Insert after any `from __future__` imports.
        insert_idx = 0
        while (
            insert_idx < len(new_tree.body)
            and isinstance(new_tree.body[insert_idx], ast.ImportFrom)
            and new_tree.body[insert_idx].module == "__future__"
        ):
            insert_idx += 1
        new_tree.body.insert(insert_idx, init_stmt)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def extract_json_from_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object (dict) from stdout, tolerating leading log lines."""
    if not stdout or not stdout.strip():
        return None

    stripped = stdout.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Try each line from bottom to top.
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    # Fallback: scan for the last balanced JSON object in stdout.
    decoder = json.JSONDecoder()
    best_obj: Optional[Dict[str, Any]] = None
    idx = 0
    while idx < len(stripped):
        brace_pos = stripped.find("{", idx)
        if brace_pos == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(stripped, brace_pos)
            if isinstance(obj, dict):
                best_obj = obj
            idx = end_idx
        except json.JSONDecodeError:
            idx = brace_pos + 1

    return best_obj


def _make_restricted_builtins(allowed_imports: FrozenSet[str]) -> Dict[str, Any]:
    """Build a restricted `__builtins__` dictionary for sandboxed exec."""
    safe_dict: Dict[str, Any] = {}
    for name in SAFE_BUILTINS_NAMES:
        if hasattr(builtins, name):
            safe_dict[name] = getattr(builtins, name)

    real_import = builtins.__import__

    def _safe_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: Tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise ImportError("Relative imports are disallowed in sandbox")
        root_pkg = name.split(".")[0]
        if root_pkg not in allowed_imports:
            raise ImportError(
                f"Import '{name}' is not allowed in sandbox (allowed: {sorted(allowed_imports)})"
            )
        return real_import(name, globals, locals, fromlist, level)

    safe_dict["__import__"] = _safe_import
    return safe_dict


def _sandbox_worker(
    code: str,
    conn: Any,
    allowed_imports: FrozenSet[str],
    enable_unsat_tracking: bool,
) -> None:
    """Child process entrypoint executing user code with captured stdout/stderr."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout_buf, stderr_buf

    error_msg: Optional[str] = None
    unsat_core: List[str] = []

    exec_globals: Dict[str, Any] = {
        "__name__": "__main__",
        "__builtins__": _make_restricted_builtins(allowed_imports),
    }

    try:
        compiled = compile(code, "<sandbox>", "exec")
        exec(compiled, exec_globals, exec_globals)
    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        stderr_buf.write(traceback.format_exc())

    if enable_unsat_tracking:
        try:
            import z3  # type: ignore

            for val in exec_globals.values():
                if isinstance(val, z3.Solver):
                    try:
                        core = val.unsat_core()
                        if core:
                            unsat_core = [str(c) for c in core]
                            break
                    except Exception:
                        pass
        except Exception:
            pass

    sys.stdout, sys.stderr = orig_stdout, orig_stderr
    try:
        conn.send(
            {
                "stdout": stdout_buf.getvalue(),
                "stderr": stderr_buf.getvalue(),
                "error": error_msg,
                "unsat_core": unsat_core,
            }
        )
    finally:
        conn.close()


def run_in_sandbox(
    code: str,
    timeout: float = 1.5,
    enable_unsat_tracking: bool = False,
    allowed_imports: FrozenSet[str] = ALLOWED_IMPORTS,
) -> SandboxResult:
    """Validate AST, optionally rewrite Z3 adds, and run code in a spawned process."""
    t0 = time.perf_counter()
    result = SandboxResult(extracted_code=code)

    ok, is_safety, err_msg, _ = validate_ast(code, allowed_imports=allowed_imports)
    if not ok:
        result.safety_violation = is_safety
        result.syntax_error = not is_safety
        result.error = err_msg
        result.execution_time_s = time.perf_counter() - t0
        return result

    exec_code = code
    if enable_unsat_tracking:
        try:
            exec_code = rewrite_z3_add_to_assert_and_track(code)
            result.rewritten_code = exec_code
        except Exception:
            exec_code = code

    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_sandbox_worker,
        args=(exec_code, child_conn, allowed_imports, enable_unsat_tracking),
        daemon=True,
    )

    try:
        proc.start()
        child_conn.close()

        # Poll with hard wall-clock deadline so we never block past `timeout`.
        deadline = time.perf_counter() + timeout
        payload = None
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            if parent_conn.poll(min(0.05, remaining)):
                try:
                    payload = parent_conn.recv()
                except EOFError:
                    payload = None
                break
            if not proc.is_alive():
                if parent_conn.poll(0.05):
                    try:
                        payload = parent_conn.recv()
                    except EOFError:
                        payload = None
                break

        if payload is None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=0.2)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.2)
            result.timed_out = True
            result.error = f"Execution timed out after {timeout:.2f}s"
            result.execution_time_s = time.perf_counter() - t0
            return result

        proc.join(timeout=0.2)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.1)

        if payload is None:
            result.error = f"Sandbox process exited unexpectedly (exitcode={proc.exitcode})"
            result.execution_time_s = time.perf_counter() - t0
            return result

        result.stdout = payload.get("stdout", "")
        result.stderr = payload.get("stderr", "")
        result.error = payload.get("error")
        result.unsat_core = payload.get("unsat_core", [])
        result.parsed_json = extract_json_from_stdout(result.stdout)
        result.success = result.error is None and result.parsed_json is not None
        result.execution_time_s = time.perf_counter() - t0
        return result
    finally:
        parent_conn.close()


def verify_completion(
    completion: str,
    timeout: float = 1.5,
    enable_unsat_tracking: bool = False,
    allowed_imports: FrozenSet[str] = ALLOWED_IMPORTS,
) -> SandboxResult:
    """End-to-end helper: extract Python code from an LLM completion and run it."""
    code = extract_python_code(completion)
    if code is None:
        return SandboxResult(
            extracted_code=None,
            success=False,
            syntax_error=True,
            error="No Python code block found in completion",
        )
    return run_in_sandbox(
        code=code,
        timeout=timeout,
        enable_unsat_tracking=enable_unsat_tracking,
        allowed_imports=allowed_imports,
    )


if __name__ == "__main__":
    # Minimal standalone self-test.
    safe_completion = (
        "```python\n"
        "import json\n"
        'print(json.dumps({"assignments": {"T0": "W0"}, "total_cost": 5}))\n'
        "```"
    )
    print("Safe test:", verify_completion(safe_completion))

    unsafe_completion = "```python\nimport os\nprint(os.listdir('.'))\n```"
    print("Unsafe test:", verify_completion(unsafe_completion))

    slow_completion = (
        "```python\n"
        "x = 0\n"
        "while True:\n"
        "    x += 1\n"
        "```"
    )
    print("Timeout test:", verify_completion(slow_completion, timeout=0.5))
