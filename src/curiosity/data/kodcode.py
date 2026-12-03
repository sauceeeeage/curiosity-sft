"""KodCode-V1: loading, filtering and the one prompt format used everywhere
(SFT data, learnability check, held-out eval).

Filters (PLAN §2.1 + approved decision 10 in docs/STATUS.md):
- the `train` split only (not `use_with_caution`)
- `instruct` style only: natural-language questions, like chat data. (`complete`
  is a code-stub completion format; `online_judge` uses stdin/stdout tests.)
- difficulty easy/medium (final choice depends on the learnability check)
- the test file imports the solution (`from solution import ...`), so it runs in
  our sandbox
- no third-party imports in the test or the reference solution (stdlib + pytest only)
"""

from __future__ import annotations

import ast
import glob
import os
import re
import sys

import pandas as pd
import pyarrow.parquet as pq

from curiosity.data.tulu import local_dataset_dir

KODCODE_ID = "KodCode/KodCode-V1"
_ALLOWED_NONSTDLIB = {"solution", "pytest"}
_FROM_SOLUTION_RE = re.compile(r"^\s*from\s+solution\s+import\s+(.+)$", re.MULTILINE)


def load_kodcode(columns: list[str] | None = None) -> pd.DataFrame:
    root = local_dataset_dir(KODCODE_ID)
    files = sorted(glob.glob(os.path.join(root, "data", "train-*.parquet")))
    return pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in files],
                     ignore_index=True)


def top_level_imports(code: str) -> set[str] | None:
    """Top-level module names imported by `code`, or None if it doesn't parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return mods


def third_party_imports(code: str) -> set[str] | None:
    mods = top_level_imports(code)
    if mods is None:
        return None
    return {m for m in mods if m not in sys.stdlib_module_names and m not in _ALLOWED_NONSTDLIB}


def imported_names(test_code: str) -> list[str] | None:
    """Names the test imports from `solution`; ['*'] for a star import; None if none."""
    names: list[str] = []
    for m in _FROM_SOLUTION_RE.finditer(test_code):
        part = m.group(1).split("#")[0].strip().strip("()").strip()
        for n in part.split(","):
            n = n.strip().split(" as ")[0].strip()
            if n:
                names.append(n)
    return names or None


def required_signature(test_code: str, test_info) -> str | None:
    """What the solution must define, as shown in the prompt.

    Uses the `function_declaration`s from `test_info` for the names the test imports;
    falls back to the bare names (e.g. for classes) when a declaration is missing.
    """
    names = imported_names(test_code)
    if names is None:
        return None
    infos = [] if test_info is None else list(test_info)
    decls = {d["function_name"]: d["function_declaration"].strip() for d in infos
             if d.get("function_name") and d.get("function_declaration")}
    if names == ["*"]:
        parts = list(decls.values())
    else:
        parts = [decls.get(n, n) for n in names]
    if not parts:
        return None
    return ", ".join(f"`{p}`" for p in parts)


def test_file(test: str) -> str:
    """The test file we run. Some KodCode tests use names they never import (e.g. `os`,
    or a solution helper), because KodCode's own harness ran solution and tests in one
    namespace; a star import reproduces that."""
    return "from solution import *  # noqa\n" + test


def reference_passes(solution: str, test: str, timeout_s: float = 10.0) -> bool:
    from curiosity.eval.sandbox import run_tests

    return run_tests(solution, test_file(test), timeout_s=timeout_s).passed


def make_prompt(question: str, signature: str) -> str:
    """The user message. Identical for SFT data, the learnability check and eval."""
    return (
        f"{question.strip()}\n\n"
        f"Your solution must define {signature}. "
        f"Write your solution in a single Python code block."
    )


def make_target(solution: str) -> str:
    """The assistant reply used as the SFT target."""
    return f"```python\n{solution.strip()}\n```"


def to_messages(question: str, signature: str, solution: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": make_prompt(question, signature)}]
    if solution is not None:
        msgs.append({"role": "assistant", "content": make_target(solution)})
    return msgs


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add filter columns: signature, third-party imports, and a final `keep_base` flag
    (everything except the difficulty choice)."""
    df = df.copy()
    df["signature"] = [required_signature(t, ti) for t, ti in zip(df["test"], df["test_info"])]
    tp_test = df["test"].map(third_party_imports)
    tp_sol = df["solution"].map(third_party_imports)
    df["parse_ok"] = tp_test.notna() & tp_sol.notna()
    df["third_party"] = [
        sorted((a or set()) | (b or set())) for a, b in zip(tp_test, tp_sol)
    ]
    df["needs_third_party"] = df["third_party"].map(len) > 0
    df["imports_solution"] = df["signature"].notna()
    df["keep_base"] = (
        (df["style"] == "instruct") & df["imports_solution"] & df["parse_ok"]
        & ~df["needs_third_party"]
    )
    return df
