"""M2 WC check (PLAN §4): from a run that logged every WC number, report per round how
often weights "pass" each WC-Count threshold, separately for LoRA's A and B matrices, and
whether the bf16 variant saturates (> 95% of weights passing for most clusters at most
rounds). Writes <out>.csv and <out>.json (default results/main/wc_check). Also used for the
M5 full-FT check (decision 32.4), where there are no A/B matrices (all weights count).

Usage: uv run python scripts/m2_wc_check.py --run-dir runs/<date>_tune-tau0.5_lp-rel_s0
       uv run python scripts/m2_wc_check.py --run-dir runs/<date>_tune-full-lr2e-5_rand_s0 --out results/m5/wc_check_full
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COLS = ["wc_count_x01", "wc_count_x1", "wc_count_x10", "wc_count_x01_A", "wc_count_x1_A",
        "wc_count_x10_A", "wc_count_x01_B", "wc_count_x1_B", "wc_count_x10_B", "wc_count_sigma",
        "wc_adam", "wc_sgd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="results/main/wc_check")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    sc = pd.DataFrame([json.loads(line) for line in open(os.path.join(args.run_dir, "scores.jsonl"))])
    sc = sc[sc["wc_adam"].notna()] if "wc_adam" in sc else sc.iloc[0:0]
    if sc.empty:
        raise SystemExit("no WC numbers in this run")
    cols = [c for c in COLS if c in sc]
    per_round = sc.groupby("round")[cols].median()
    per_round.to_csv(f"{args.out}.csv", float_format="%.4g")
    sat = {}
    for col in [c for c in ["wc_count_x1", "wc_count_x1_A", "wc_count_x1_B", "wc_count_x10", "wc_count_sigma"]
                if c in sc]:
        frac_clusters = sc.groupby("round")[col].apply(lambda x: float((x > 0.95).mean()))
        sat[col] = {"share_of_clusters_above_95pct_by_round": frac_clusters.round(3).to_dict(),
                    "saturated_most_rounds": bool((frac_clusters > 0.5).mean() > 0.5)}
    # how do the WC numbers rank clusters compared with each other and with LP-rel's score?
    rank_corr = {}
    for col in ["wc_count_x1", "wc_count_x10", "wc_count_sigma", "wc_sgd"]:
        rs = [spearmanr(g["wc_adam"], g[col]).statistic for _, g in sc.groupby("round")]
        rank_corr[f"wc_adam_vs_{col}"] = float(np.nanmean(rs))
    if "raw_score" in sc:
        rs = [spearmanr(g["raw_score"], g["wc_adam"]).statistic for _, g in sc.groupby("round")]
        rank_corr["lp_rel_vs_wc_adam"] = float(np.nanmean(rs))
    out = {"run": args.run_dir, "saturation": sat, "mean_spearman_across_rounds": rank_corr}
    with open(f"{args.out}.json", "w") as f:
        json.dump(out, f, indent=2)
    pd.set_option("display.width", 250)
    print(per_round.round(4).to_string())
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
