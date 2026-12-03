"""Per-run numbers and method tables, read from runs/ and results/evals/ only."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs, selection

GEN_TASKS = {"gsm8k_test": "gsm8k", "genmath": "genmath", "ifeval": "ifeval",
             "kodcode_heldout": "kodcode"}
FINALIST_TASKS = {"math500": "math500", "humanevalplus": "humaneval_plus", "mbppplus": "mbpp_plus"}


def final_per_cluster_loss(run: dict) -> dict[int, float]:
    ev = [e for e in _jsonl(os.path.join(run["dir"], "eval.jsonl"))
          if e.get("task") == "target_loss" and e.get("final") and e.get("subset") == "full"]
    return {int(k): v for k, v in ev[-1]["per_cluster"].items()}


def finalist_scores(run_dir: str, evals_dir: str = "results/evals") -> dict[str, float]:
    p = os.path.join(evals_dir, f"{os.path.basename(run_dir.rstrip('/'))}__finalists__vllm.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        sc = json.load(f)["scores"]
    return {FINALIST_TASKS[t]: v["score"] for t, v in sc.items() if t in FINALIST_TASKS}


def run_rows(exps: list[str]) -> pd.DataFrame:
    """One row per finished run: target loss (natural mix and macro over clusters),
    benchmarks (percent), budget use, overhead, NOISE/REPEAT shares of trained examples."""
    rows = []
    for exp in exps:
        for r in finished_runs(exp):
            s, ids = r["summary"], cluster_ids(r["cfg"])
            c = s["compute"]
            sel = selection(r)
            cl = sel["cluster"].to_numpy()
            pcl = final_per_cluster_loss(r)
            row = {"exp": exp, "method": r["method"], "seed": r["seed"],
                   "tau": r["cfg"]["selection"]["tau"], "budget_mode": s["budget_mode"],
                   "target_loss": s["final_target_loss"],
                   "target_loss_macro": float(np.mean([pcl[k] for k in ids["real"]])),
                   **{v: 100 * s["generation_evals"][k] for k, v in GEN_TASKS.items()},
                   **{k: 100 * v for k, v in finalist_scores(r["dir"]).items()},
                   "examples": s["examples_trained"], "steps": s["steps"],
                   "charged_over_F": s["charged_over_budget"],
                   "overhead_share": 1 - c["flops"]["train"] / s["charged_flops"],
                   "final_lr": s["final_lr"], "wall_clock_s": s["wall_clock_s"],
                   "noise_share": float(np.mean(cl == ids["noise"])),
                   "repeat_share": float(np.mean(cl == ids["repeat"])),
                   "dir": r["dir"]}
            rows.append(row)
    return pd.DataFrame(rows)


def reference_rows(evals_dir: str = "results/evals") -> pd.DataFrame:
    """Base model and AI2-SFT (every-run + finalist tiers), for the reference rows."""
    rows = []
    for name, model in [("base", "allenai__OLMo-2-0425-1B"), ("ai2-sft", "allenai__OLMo-2-0425-1B-SFT")]:
        row = {"method": name}
        for tier, names in [("every_run", GEN_TASKS), ("finalists", FINALIST_TASKS)]:
            p = os.path.join(evals_dir, f"{model}__{tier}__vllm.json")
            with open(p) as f:
                sc = json.load(f)["scores"]
            row.update({v: 100 * sc[k]["score"] for k, v in names.items() if k in sc})
        rows.append(row)
    return pd.DataFrame(rows)


METRICS = ["target_loss", "target_loss_macro", "gsm8k", "genmath", "ifeval", "kodcode",
           "math500", "humaneval_plus", "mbpp_plus", "examples", "overhead_share",
           "noise_share", "repeat_share"]


def mean_std(df: pd.DataFrame, by: str = "method") -> pd.DataFrame:
    """Mean and sample std over seeds for every metric present; n = seeds."""
    cols = [m for m in METRICS if m in df.columns]
    g = df.groupby(by)
    out = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    out.insert(0, "n_seeds", g.size())
    out.insert(1, "seeds", g["seed"].apply(lambda s: " ".join(str(x) for x in sorted(s))))
    return out


def paired_vs(df: pd.DataFrame, ref: str = "rand") -> pd.DataFrame:
    """Method minus `ref` on the same seed, for every metric present; mean, std, and how
    many seeds the method is better (lower loss / higher score)."""
    cols = [m for m in METRICS if m in df.columns and m not in ("examples", "overhead_share",
                                                                 "noise_share", "repeat_share")]
    base = df[df["method"] == ref].set_index("seed")
    rows = []
    for m, g in df[df["method"] != ref].groupby("method"):
        g = g.set_index("seed")
        seeds = sorted(set(g.index) & set(base.index))
        row = {"method": m, "n_seeds": len(seeds)}
        for c in cols:
            d = (g.loc[seeds, c] - base.loc[seeds, c]).dropna()
            if d.empty:
                continue
            better = (d < 0) if c.startswith("target_loss") else (d > 0)
            row[f"{c}_diff_mean"] = d.mean()
            row[f"{c}_diff_std"] = d.std(ddof=1) if len(d) > 1 else np.nan
            row[f"{c}_seeds_better"] = int(better.sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")
