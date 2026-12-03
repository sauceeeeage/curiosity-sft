"""Per-round NOISE/REPEAT diagnostics for one run: probe loss, raw score, rank, p, the
median real cluster's raw score, and NOISE/REPEAT shares of the examples trained between
rounds. Writes results/<exp>/noise_diag_<method>_s<seed>.csv.

Usage: uv run python scripts/noise_diag.py --exp mvp-diag --method lp-rel --seed 0
"""

import argparse
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import cluster_ids, finished_runs, probe_losses, selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = next(r for r in finished_runs(args.exp) if r["method"] == args.method and r["seed"] == args.seed)
    ids = cluster_ids(run["cfg"])
    R = run["cfg"]["rounds"]
    sc = probe_losses(run)
    sel = selection(run)
    rows = []
    for rd in sorted(sc["round"].unique()):
        s = sc[sc["round"] == rd].set_index("cluster")
        real = s.loc[[c for c in s.index if c in ids["real"]]]
        lo, hi = rd / (R + 1), (rd + 1) / (R + 1)
        win = sel[(sel["progress"] >= lo) & (sel["progress"] < hi)]
        row = {"round": rd, "noise_loss": s.loc[ids["noise"], "probe_loss"],
               "repeat_loss": s.loc[ids["repeat"], "probe_loss"],
               "noise_share_until_next_round": float((win["cluster"] == ids["noise"]).mean()) if len(win) else np.nan,
               "repeat_share_until_next_round": float((win["cluster"] == ids["repeat"]).mean()) if len(win) else np.nan}
        if "raw_score" in s and not pd.isna(s.loc[ids["noise"]].get("raw_score", np.nan)):
            row.update(noise_raw=s.loc[ids["noise"], "raw_score"], noise_rank=s.loc[ids["noise"], "rank_score"],
                       noise_p=s.loc[ids["noise"], "p"], repeat_rank=s.loc[ids["repeat"], "rank_score"],
                       real_raw_median=float(real["raw_score"].median()))
        rows.append(row)
    df = pd.DataFrame(rows)
    out = os.path.join("results", args.exp)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"noise_diag_{args.method}_s{args.seed}.csv"), index=False,
              float_format="%.4f")
    used = int((sel["cluster"] == ids["noise"]).sum())
    print(df.round(4).to_string(index=False))
    print(f"NOISE examples trained: {used}; uniform-guessing loss {ids['uniform_guess_loss']:.3f}; "
          f"1/n_clusters = {1 / (ids['repeat'] + 1):.4f}")


if __name__ == "__main__":
    main()
