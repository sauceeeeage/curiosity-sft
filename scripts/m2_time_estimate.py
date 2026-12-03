"""M2: measured selection overhead, time per run, and a GPU-hour estimate for the active
scope, from the half-budget tuning runs (main pool) and the measured eval times.

Overhead (share of F charged to selection) is measured directly at half budget. Probing
costs the same per round at any budget, so at the full 10k budget it is half as large a
share; WC runs add the backward pass on their 4 WC probes per cluster (measured tokens).

Writes results/main/time_estimate.json.
Usage: uv run python scripts/m2_time_estimate.py --gen-eval-minutes 2.0
"""

import argparse
import glob
import json

import numpy as np
import yaml

# Active scope after the Dec 3 scope change (STATUS decisions 19, 20).
SCOPE = {
    "Exp 1a (10 methods x 3 seeds)": {"runs": 30, "kind": "mix_1a"},
    "Exp 1b (LP-solve, GOLD-solve x 2 seeds)": {"runs": 4, "kind": "solve"},
    "Exp 2 (4 orders x 2 seeds)": {"runs": 8, "kind": "static"},
    "Exp 3 (T-LEARN, T-EXCESS x 3 seeds)": {"runs": 6, "kind": "adaptive"},
}
IF_TIME = {
    "a. secondary budget (best measure x 2 seeds)": {"runs": 2, "kind": "adaptive", "scale": 1.1},
    "b. FULL (50k pool, 1 seed)": {"runs": 1, "kind": "static", "scale": 5.0},
    "c. Exp 2 constant-LR arm (2 orders x 2 seeds)": {"runs": 4, "kind": "static"},
    "d. M5 full-FT repeat (3 methods x 2 seeds)": {"runs": 6, "kind": "adaptive", "scale": 1.45},
}


def load(d):
    s = json.load(open(f"{d}/summary.json"))
    cfg = yaml.safe_load(open(f"{d}/config.yaml"))
    return s, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-eval-minutes", type=float, required=True,
                    help="measured end-of-run generation eval time (merge + vLLM + scoring)")
    args = ap.parse_args()
    rand = [load(d) for d in sorted(glob.glob("runs/*_tune-lr*_rand_s0")) if glob.glob(f"{d}/summary.json")]
    lprel = [load(d) for d in sorted(glob.glob("runs/*_tune-tau*_lp-rel_s0")) if glob.glob(f"{d}/summary.json")]
    s_r, _ = rand[0]
    c = s_r["compute"]
    train_tok_s = c["tokens"]["train"] / c["gpu_s"]["train"]
    log_tok_s = c["tokens"]["logging"] / max(c["gpu_s"]["logging"], 1e-9)
    F_half = s_r["budget_flops"]
    probe_share_half = np.mean([s["compute"]["flops"].get("probe", 0) / s["budget_flops"] for s, _ in lprel])
    probe_s_half = np.mean([s["compute"]["gpu_s"].get("probe", 0) for s, _ in lprel])
    # WC backward: 4 of 8 probes per cluster, backward = forward cost for LoRA (2N per token)
    wc_share_half = probe_share_half / 2
    full_train_min = 2 * c["tokens"]["train"] / train_tok_s / 60
    # eval at full scale: 500-example subset at rounds 1-7 (round 0 is cached), full 2,000 at the end
    eval_tokens = 7 * 500 * 483 + 2000 * 483
    probe_log_tokens = 9 * 34 * 8 * 483  # logging-only probe measurements in non-adaptive runs
    eval_min = (eval_tokens + probe_log_tokens) / log_tok_s / 60
    setup_min = 1.5
    per_run = {
        "static": full_train_min + eval_min + setup_min + args.gen_eval_minutes,
        "adaptive": full_train_min * (1 - probe_share_half / 2) + probe_s_half / 60 + eval_min + setup_min + args.gen_eval_minutes,
    }
    per_run["wc"] = per_run["adaptive"] + probe_s_half / 60 * 1.0
    per_run["solve"] = per_run["adaptive"] + 3.0  # greedy generation for solve rates (vLLM-free, HF)
    per_run["mix_1a"] = (3 * per_run["static"] + 1 * per_run["static"] + 4 * per_run["adaptive"]
                         + 2 * per_run["wc"]) / 10  # RAND, UNIF, MID-PPL, STATIC-E2H | 4 adaptive | 2 WC
    total, rows = 0.0, {}
    for name, v in SCOPE.items():
        h = v["runs"] * per_run[v["kind"]] / 60
        rows[name] = round(h, 2)
        total += h
    one_time_h = 0.5  # main-pool caches + 7B teacher scoring (M7), measured/estimated
    if_time = {name: round(v["runs"] * per_run[v["kind"]] * v.get("scale", 1.0) / 60, 2)
               for name, v in IF_TIME.items()}
    out = {
        "measured": {"train_tokens_per_s": train_tok_s, "logging_tokens_per_s": log_tok_s,
                     "probe_overhead_share_half_budget": probe_share_half,
                     "probe_gpu_s_half_budget": probe_s_half},
        "overhead_share_full_budget": {"probing (LP, GOLD, HIGH-LOSS)": probe_share_half / 2,
                                       "probing + WC backward (WC runs)": (probe_share_half + wc_share_half) / 2},
        "minutes_per_full_run": {k: round(v, 1) for k, v in per_run.items()},
        "gpu_hours_active_scope": rows, "gpu_hours_one_time": one_time_h,
        "gpu_hours_active_total": round(total + one_time_h, 1),
        "gpu_hours_if_time": if_time,
    }
    json.dump(out, open("results/main/time_estimate.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
