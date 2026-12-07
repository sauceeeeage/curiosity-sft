"""MIX-T's fixed mix and RAND-short's tilt (follow-ups after Exp 3, item P2). CPU only, logged numbers.

MIX-T: T-LEARN's training share per cluster on the main pool, seeds 0-4 (from selection.jsonl:
the examples it trained on, counted per cluster over the whole run, as a share of all its trained
examples), averaged over the 5 seeds. All 34 clusters, NOISE and REPEAT included.
-> results/followups/mix_t_shares.json (with each seed's shares and the one-time cost: the charged
FLOPs and GPU-hours of the five T-LEARN runs it comes from).

RAND-short: target = T-LEARN's mean length (tokens per trained example, prompt + reply, as the
FLOPs count them) over seeds 0-4. Tilt rule: P(next example = i) ∝ exp(−λ·length_i), drawn without
replacement (selectors/followups.py: short_tilt_order) and trained in that order until the budget F
is spent. λ is found by bisection so that the mean length of the examples trained within F,
averaged over 20 simulated draws (seeds 100-119, not the run seeds), equals the target. The exact
mean for the run seeds 5-9 is then computed with the same code the run uses.
-> results/followups/rand_short_lambda.json

Added Dec 7 (item C, post hoc): the same tilt rule on the junk20 pool, with T-LEARN's junk20 mean length
(seeds 0-4) as the target -> results/followups/rand_short_lambda_junk20.json (--junk20).

Usage: uv run python scripts/followup_mixt_shares.py [--junk20]
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, finished_runs
from curiosity.compute import budget_flops, train_flops
from curiosity.selectors.followups import short_tilt_order

OUT = "results/followups"
POOL = "data/pools/main"


def tlearn_runs():
    runs = [r for r in finished_runs("exp3") if r["method"] == "t-learn" and r["seed"] in range(5)]
    assert sorted(r["seed"] for r in runs) == [0, 1, 2, 3, 4]
    return runs


def mix_t(pool, n_clusters):
    shares, cost, lens = [], [], []
    ntok = dict(zip(pool["id"], pool["n_tokens"]))
    for r in tlearn_runs():
        cnt = np.zeros(n_clusters)
        L = []
        for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")):
            cnt += np.bincount(s["clusters"], minlength=n_clusters)
            L += [ntok[i] for i in s["ids"]]
        shares.append(cnt / cnt.sum())
        lens.append(float(np.mean(L)))
        comp = r["summary"]["compute"]
        cost.append({"seed": r["seed"], "dir": r["dir"], "charged_flops": comp["charged_flops"],
                     "gpu_h_all": sum(comp["gpu_s"].values()) / 3600, "wall_h": r["summary"]["wall_clock_s"] / 3600,
                     "n_examples": int(cnt.sum()), "mean_tokens": lens[-1]})
    return np.array(shares), cost, lens


def trained_prefix(order, n_tokens, n_mm, F):
    f = np.array([train_flops(n_mm, int(t), "lora") for t in n_tokens[order]])
    k = int(np.searchsorted(np.cumsum(f), F, side="right"))
    return order[:k]


def mean_len(lam, n_tokens, n_mm, F, seeds):
    out = []
    for s in seeds:
        o = short_tilt_order(n_tokens, lam, np.random.default_rng(s))
        out.append(n_tokens[trained_prefix(o, n_tokens, n_mm, F)].mean())
    return float(np.mean(out)), out


def main():
    pool = pd.read_parquet(os.path.join(POOL, "pool.parquet"), columns=["id", "cluster", "n_tokens"])
    with open(os.path.join(POOL, "manifest.json")) as f:
        man = json.load(f)
    n_clusters = int(pool["cluster"].max()) + 1
    shares, cost, lens = mix_t(pool, n_clusters)
    natural = pool.groupby("cluster").size().reindex(range(n_clusters)).to_numpy() / len(pool)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "mix_t_shares.json"), "w") as f:
        json.dump({"what": "MIX-T's fixed mix: T-LEARN's mean training share per cluster, main pool seeds 0-4 "
                           "(selection.jsonl); scripts/followup_mixt_shares.py",
                   "share": shares.mean(0).tolist(), "per_seed": shares.tolist(), "pool_share": natural.tolist(),
                   "one_time_cost": {"runs": cost, "charged_flops_total": sum(c["charged_flops"] for c in cost),
                                     "gpu_h_total": sum(c["gpu_h_all"] for c in cost),
                                     "wall_h_total": sum(c["wall_h"] for c in cost)}}, f, indent=1)
    print("MIX-T shares written; one-time cost", round(sum(c["gpu_h_all"] for c in cost), 2), "GPU-h")

    # RAND-short
    import yaml

    with open("runs/20261203_exp1a_rand_s0/config.yaml") as f:
        n_mm = int(yaml.safe_load(f)["resolved"]["matmul_params"])
    n_tokens = pool["n_tokens"].to_numpy()
    F = budget_flops(n_mm, 10000, man["pool_mean_tokens"], "lora")
    target = float(np.mean(lens))
    rand_mean, _ = mean_len(0.0, n_tokens, n_mm, F, range(100, 120))
    lo, hi = 0.0, 0.02
    for _ in range(40):
        mid = (lo + hi) / 2
        m, _ = mean_len(mid, n_tokens, n_mm, F, range(100, 120))
        lo, hi = (mid, hi) if m > target else (lo, mid)
    lam = (lo + hi) / 2
    m_sim, _ = mean_len(lam, n_tokens, n_mm, F, range(100, 120))
    m_runs, per = mean_len(lam, n_tokens, n_mm, F, range(5, 10))
    w = np.exp(-lam * n_tokens)
    prefix = [trained_prefix(short_tilt_order(n_tokens, lam, np.random.default_rng(s)), n_tokens, n_mm, F) for s in range(5, 10)]
    cl = pool["cluster"].to_numpy()
    sh = np.mean([np.bincount(cl[p], minlength=n_clusters) / len(p) for p in prefix], 0)
    d = {"what": "RAND-short's tilt: P(next = i) ∝ exp(-lambda * n_tokens_i), without replacement; "
                 "scripts/followup_mixt_shares.py",
         "lambda_per_token": lam, "target_mean_tokens": target, "tlearn_mean_tokens_per_seed": lens,
         "rand_mean_tokens_sim": rand_mean, "pool_mean_tokens": float(n_tokens.mean()),
         "sim_mean_tokens": m_sim, "run_seeds_mean_tokens": dict(zip(range(5, 10), per)),
         "run_seeds_n_examples": dict(zip(range(5, 10), [len(p) for p in prefix])),
         "weight_ratio_median_vs_p90_length": float(np.exp(-lam * (np.median(n_tokens) - np.quantile(n_tokens, 0.9)))),
         "cluster_share_run_seeds": sh.tolist(), "pool_share": natural.tolist(),
         "relative_weight_quantiles": {q: float(np.quantile(w / w.mean(), q)) for q in (0.1, 0.5, 0.9)}}
    with open(os.path.join(OUT, "rand_short_lambda.json"), "w") as f:
        json.dump(d, f, indent=1)
    print(json.dumps({k: d[k] for k in ("lambda_per_token", "target_mean_tokens", "rand_mean_tokens_sim",
                                        "sim_mean_tokens", "run_seeds_mean_tokens", "run_seeds_n_examples")}, indent=1))


def junk20():
    """RAND-short's tilt on junk20: lambda so the mean trained length matches T-LEARN's on junk20 (seeds 0-4)."""
    import yaml

    pool = pd.read_parquet("data/pools/junk20/pool.parquet", columns=["id", "n_tokens"])
    with open("data/pools/junk20/manifest.json") as f:
        man = json.load(f)
    ntok = dict(zip(pool["id"], pool["n_tokens"]))
    lens = {}
    for r in finished_runs("junk20"):
        if r["method"] == "t-learn" and r["seed"] in range(5):
            L = [ntok[i] for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")) for i in s["ids"]]
            lens[r["seed"]] = float(np.mean(L))
    assert sorted(lens) == [0, 1, 2, 3, 4]
    with open("configs/junk20/rand.yaml") as f:
        cfg = yaml.safe_load(f)
    with open("runs/20261203_exp1a_rand_s0/config.yaml") as f:
        n_mm = int(yaml.safe_load(f)["resolved"]["matmul_params"])
    n_tokens = pool["n_tokens"].to_numpy()
    F = budget_flops(n_mm, cfg["budget"]["examples"], man["pool_mean_tokens"], "lora")
    target = float(np.mean(list(lens.values())))
    lo, hi = 0.0, 0.02
    for _ in range(40):
        mid = (lo + hi) / 2
        m, _ = mean_len(mid, n_tokens, n_mm, F, range(100, 120))
        lo, hi = (mid, hi) if m > target else (lo, mid)
    lam = (lo + hi) / 2
    m_runs, per = mean_len(lam, n_tokens, n_mm, F, range(5))
    with open("results/followups/rand_short_lambda.json") as f:
        lam_main = json.load(f)["lambda_per_token"]
    d = {"what": "RAND-short's tilt on junk20 (item C, post hoc): lambda so the mean trained length matches T-LEARN's "
                 "on junk20, seeds 0-4; scripts/followup_mixt_shares.py --junk20",
         "lambda_per_token": lam, "target_mean_tokens": target, "tlearn_mean_tokens_per_seed": lens,
         "run_seeds_mean_tokens": dict(zip(range(5), per)), "main_pool_lambda": lam_main,
         "main_pool_lambda_mean_tokens_on_junk20": mean_len(lam_main, n_tokens, n_mm, F, range(100, 120))[0]}
    with open(os.path.join(OUT, "rand_short_lambda_junk20.json"), "w") as f:
        json.dump(d, f, indent=1)
    print(json.dumps({k: d[k] for k in ("lambda_per_token", "target_mean_tokens", "run_seeds_mean_tokens",
                                        "main_pool_lambda_mean_tokens_on_junk20")}, indent=1))


if __name__ == "__main__":
    if "--junk20" in sys.argv:
        junk20()
    else:
        main()
