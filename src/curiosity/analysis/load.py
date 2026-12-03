"""Read finished runs from runs/ into tables. Figures and tables are built only from these."""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
import yaml


def _jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def finished_runs(exp: str, root: str = "runs") -> list[dict]:
    """All runs of `exp` that have a summary.json, newest dir per (method, seed)."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, f"*_{exp}_*_s*"))):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        with open(os.path.join(d, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        if cfg["exp"] != exp:
            continue
        with open(os.path.join(d, "summary.json")) as f:
            summary = json.load(f)
        runs[(cfg["method"], cfg["seed"])] = {"dir": d, "method": cfg["method"],
                                              "seed": cfg["seed"], "cfg": cfg,
                                              "summary": summary}
    return [runs[k] for k in sorted(runs)]


def cluster_ids(cfg: dict) -> dict:
    with open(os.path.join(cfg["pool_dir"], "manifest.json")) as f:
        man = json.load(f)
    return {**man["cluster_ids"], "uniform_guess_loss": man["uniform_guess_loss"],
            "pool_share_planted": man["spec"]["planted_share"]}


def target_loss_curve(run: dict) -> pd.DataFrame:
    """Per measurement: round, charged FLOPs, fraction of F, target loss (eval subset/full)."""
    ev = [r for r in _jsonl(os.path.join(run["dir"], "eval.jsonl")) if r.get("task") == "target_loss"]
    return pd.DataFrame([{k: r[k] for k in ["round", "final", "charged_flops", "frac_budget",
                                             "target_loss", "subset"]} for r in ev])


def probe_losses(run: dict) -> pd.DataFrame:
    sc = _jsonl(os.path.join(run["dir"], "scores.jsonl"))
    return pd.DataFrame(sc)


def selection(run: dict) -> pd.DataFrame:
    """One row per trained example: step, cluster, and the fraction of F charged before
    the step (training progress)."""
    sel = _jsonl(os.path.join(run["dir"], "selection.jsonl"))
    met = [m for m in _jsonl(os.path.join(run["dir"], "metrics.jsonl")) if "loss" in m]
    F = run["summary"]["budget_flops"]
    rows = []
    prev = 0.0  # charged FLOPs before this step (includes earlier probing for adaptive methods)
    for m, s in zip(met, sel):
        assert m["step"] == s["step"]
        for c in s["clusters"]:
            rows.append({"step": s["step"], "cluster": c, "progress": prev / F})
        prev = m["charged_flops"]
    return pd.DataFrame(rows)


def window_shares(sel: pd.DataFrame, n_windows: int, n_clusters: int) -> np.ndarray:
    """[n_windows, n_clusters] share of trained examples per cluster in each progress window."""
    w = np.minimum((sel["progress"].to_numpy() * n_windows).astype(int), n_windows - 1)
    out = np.zeros((n_windows, n_clusters))
    for i in range(n_windows):
        cl = sel["cluster"].to_numpy()[w == i]
        if len(cl):
            out[i] = np.bincount(cl, minlength=n_clusters)[:n_clusters] / len(cl)
    return out
