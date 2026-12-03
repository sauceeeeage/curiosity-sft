"""Run untrusted Python code (model output, dataset tests) outside this process.

Each call:
- writes `solution.py` and `test_solution.py` into a fresh temp dir outside the repo,
- runs `python -I -m pytest` there in a subprocess with a wall-clock timeout,
  a memory limit (RLIMIT_AS), a file-size limit and no core dumps,
- cuts network access with `unshare -rn` when the kernel allows it (no sudo needed),
- kills the whole process group on timeout, and deletes the temp dir.

Model output is never imported or exec'd in this process.
"""

from __future__ import annotations

import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from functools import lru_cache

_CODE_BLOCK_RE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


@dataclass
class SandboxResult:
    passed: bool
    status: str  # "pass", "fail", "timeout", "error"
    output_tail: str


def extract_code(response: str) -> str:
    """First fenced code block (python-tagged preferred), else the whole reply."""
    m = re.search(r"```(?:python|py|Python)[ \t]*\n(.*?)```", response, re.DOTALL)
    if m:
        return m.group(1)
    m = _CODE_BLOCK_RE.search(response)
    if m:
        return m.group(1)
    return response


@lru_cache(maxsize=1)
def network_isolation_available() -> bool:
    if shutil.which("unshare") is None:
        return False
    try:
        r = subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _limits(mem_mb: int):
    def apply():
        os.setsid()
        mem = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))

    return apply


def run_tests(
    solution_code: str,
    test_code: str,
    timeout_s: float = 10.0,
    mem_mb: int = 2048,
    python: str = sys.executable,
    extra_files: dict[str, str] | None = None,
) -> SandboxResult:
    """Run `test_code` (pytest style, `from solution import ...`) against `solution_code`.
    `extra_files` are written next to them (e.g. a test body the test file runs)."""
    tmp = tempfile.mkdtemp(prefix="cur_sandbox_")
    try:
        with open(os.path.join(tmp, "solution.py"), "w") as f:
            f.write(solution_code)
        with open(os.path.join(tmp, "test_solution.py"), "w") as f:
            f.write(test_code)
        for name, text in (extra_files or {}).items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        cmd = [
            python, "-I", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
            "--rootdir", tmp, "test_solution.py",
        ]
        if network_isolation_available():
            cmd = ["unshare", "-rn"] + cmd
        env = {"PATH": "/usr/bin:/bin", "HOME": tmp, "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONHASHSEED": "0"}
        proc = subprocess.Popen(
            cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, preexec_fn=_limits(mem_mb),
        )
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return SandboxResult(False, "timeout", "")
        text = out.decode("utf-8", errors="replace")[-2000:]
        if proc.returncode == 0:
            return SandboxResult(True, "pass", text)
        # pytest exit codes: 1 = tests failed; 2-5 = collection/usage errors
        status = "fail" if proc.returncode == 1 else "error"
        return SandboxResult(False, status, text)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
