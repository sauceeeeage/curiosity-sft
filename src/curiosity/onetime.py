"""One-time computations (PLAN §8.2): results that are identical in every run are
computed once, cached under cache/one_time/, and not charged to any run.

Each cache entry is keyed by the model name, what was measured, and a hash of the exact
token ids being measured, so a changed probe set can never silently reuse old numbers.
Every new entry also adds a row to results/one_time_costs.csv (FLOPs, GPU-seconds,
and which methods use it).
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os

import numpy as np

CACHE_DIR = "cache/one_time"
COSTS_CSV = "results/one_time_costs.csv"
COST_FIELDS = ["item", "model", "key", "n_examples", "tokens", "flops", "gpu_s", "used_by",
               "created"]


def tokens_hash(tset, extra: dict | None = None) -> str:
    """Hash of example ids, token ids and labels (+ any settings in `extra`)."""
    h = hashlib.sha1()
    for i, ids, lab in zip(tset.ids, tset.input_ids, tset.labels):
        h.update(i.encode())
        h.update(np.asarray(ids, dtype=np.int64).tobytes())
        h.update(np.asarray(lab, dtype=np.int64).tobytes())
    if extra:
        h.update(json.dumps(extra, sort_keys=True).encode())
    return h.hexdigest()[:16]


def _slug(name: str) -> str:
    return name.replace("/", "__")


def cache_path(item: str, model: str, key: str) -> str:
    return os.path.join(CACHE_DIR, f"{item}__{_slug(model)}__{key}.json")


def load(item: str, model: str, key: str) -> dict | None:
    p = cache_path(item, model, key)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save(item: str, model: str, key: str, result: dict, used_by: str) -> None:
    """Store a result (must include 'flops', 'gpu_s', 'tokens', 'n_examples') and log its cost."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path(item, model, key), "w") as f:
        json.dump({**result, "item": item, "model": model, "key": key}, f)
    os.makedirs(os.path.dirname(COSTS_CSV), exist_ok=True)
    new = not os.path.exists(COSTS_CSV)
    with open(COSTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COST_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"item": item, "model": model, "key": key, "n_examples": result["n_examples"],
                    "tokens": result["tokens"], "flops": f"{result['flops']:.4e}",
                    "gpu_s": f"{result['gpu_s']:.1f}", "used_by": used_by,
                    "created": dt.datetime.now().isoformat(timespec="seconds")})
