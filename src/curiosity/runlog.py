"""Run directories, JSONL logs and environment capture (PLAN §8.3)."""

from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import json
import os
import platform
import re
import subprocess

import yaml

PACKAGES = ["torch", "transformers", "peft", "datasets", "numpy", "scikit-learn",
            "sentence-transformers", "bitsandbytes"]


def run_dir_name(exp: str, method: str, seed: int, date: str | None = None) -> str:
    date = date or dt.date.today().strftime("%Y%m%d")
    return f"{date}_{exp}_{method}_s{seed}"


def find_existing_run(root: str, exp: str, method: str, seed: int) -> str | None:
    """A run dir for (exp, method, seed) from any date, if one exists."""
    if not os.path.isdir(root):
        return None
    suffix = f"_{exp}_{method}_s{seed}"
    hits = sorted(d for d in os.listdir(root) if d.endswith(suffix) and d[:8].isdigit())
    return os.path.join(root, hits[-1]) if hits else None


def _git(*args) -> str:
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def gpu_processes() -> dict:
    """GPU memory used by all processes (including desktop/graphics ones), from nvidia-smi."""
    out = {"total_used_mb": None, "processes": []}
    try:
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                               "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout
        out["total_used_mb"] = int(used.strip().splitlines()[0])
        table = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return out
    row = re.compile(r"\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.+?)\s+(\d+)MiB\s+\|")
    for m in row.finditer(table):
        out["processes"].append({"pid": int(m.group(1)), "type": m.group(2),
                                 "name": os.path.basename(m.group(3).split()[0]),
                                 "used_mb": int(m.group(4))})
    out["other_processes_mb"] = sum(p["used_mb"] for p in out["processes"]
                                    if p["pid"] != os.getpid())
    return out


def environment(precision: dict | None = None) -> dict:
    import torch

    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(_git("status", "--porcelain")),
        "python": platform.python_version(),
        "packages": versions,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_at_start": gpu_processes(),
        "precision": precision,
        "hostname": platform.node(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }


def _jsonable(x):
    import numpy as np

    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


class RunLog:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(path, exist_ok=True)
        self._files = {}
        self.lines: dict[str, int] = {}  # JSONL lines written per stream (for resume)
        for f in os.listdir(path):
            if f.endswith(".jsonl"):
                with open(os.path.join(path, f)) as fh:
                    self.lines[f[:-6]] = sum(1 for _ in fh)

    def truncate(self, stream: str, n_lines: int) -> None:
        """Keep only the first n_lines of <stream>.jsonl (drop records after a checkpoint)."""
        p = os.path.join(self.path, f"{stream}.jsonl")
        if stream in self._files:
            self._files.pop(stream).close()
        if not os.path.exists(p):
            return
        with open(p) as fh:
            keep = [line for _, line in zip(range(n_lines), fh)]
        with open(p, "w") as fh:
            fh.writelines(keep)
        self.lines[stream] = len(keep)

    def write_json(self, name: str, obj) -> None:
        with open(os.path.join(self.path, name), "w") as f:
            json.dump(obj, f, indent=2, default=str)

    def write_yaml(self, name: str, obj) -> None:
        with open(os.path.join(self.path, name), "w") as f:
            yaml.safe_dump(obj, f, sort_keys=False)

    def log(self, stream: str, record: dict) -> None:
        """Append one JSON line to <stream>.jsonl (metrics, selection, scores, compute, eval)."""
        if stream not in self._files:
            self._files[stream] = open(os.path.join(self.path, f"{stream}.jsonl"), "a")
        self._files[stream].write(json.dumps(record, default=_jsonable) + "\n")
        self._files[stream].flush()
        self.lines[stream] = self.lines.get(stream, 0) + 1

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        self._files = {}
