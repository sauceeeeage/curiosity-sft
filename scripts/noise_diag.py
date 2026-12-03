"""Per-round NOISE/REPEAT diagnostics for one score-based run (STATUS decision 18).

For each scoring round: NOISE and REPEAT probe loss, raw score, rank (0–1), sampling
probability p, whether the cluster is still active (has unused examples), how many of its
examples have been trained on so far, and its share of the examples trained until the
next round. For comparison: the same shares in a RAND run (`--compare-exp`) and the
uniform-over-clusters level 1/n_clusters. A cluster "runs out" in the first round where
it is no longer active.

Writes results/<exp>/noise_diag_<method>_s<seed>.csv.
Usage: uv run python scripts/noise_diag.py --exp tune-tau0.5 --method lp-rel --compare-exp tune-lr1e-4
"""

import argparse
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import cluster_ids, finished_runs, probe_losses, selection


def window_share(sel, cluster, lo, hi):
    w = sel[(sel["progress"] >= lo) & (sel["progress"] < hi)]
    return float((w["cluster"] == cluster).mean()) if len(w) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare-exp", default=None, help="exp of a RAND run with the same budget")
    args = ap.parse_args()
    run = next(r for r in finished_runs(args.exp) if r["method"] == args.method and r["seed"] == args.seed)
    rand = None
    if args.compare_exp:
        rand = next(r for r in finished_runs(args.compare_exp) if r["method"] == "rand")
        rand_sel = selection(rand)
    ids = cluster_ids(run["cfg"])
    n_clusters = ids["repeat"] + 1
    R = run["cfg"]["rounds"]
    sc = probe_losses(run)
    sel = selection(run)
    rows = []
    for rd in sorted(sc["round"].unique()):
        s = sc[sc["round"] == rd].set_index("cluster")
        lo, hi = rd / (R + 1), (rd + 1) / (R + 1)
        before = sel[sel["progress"] < lo] if rd > 0 else sel.iloc[0:0]
        row = {"round": rd, "uniform_level": 1.0 / n_clusters}
        for name in ("noise", "repeat"):
            c = ids[name]
            row[f"{name}_loss"] = s.loc[c, "probe_loss"]
            for k in ("raw_score", "rank_score", "p", "active"):
                if k in s and not pd.isna(s.loc[c].get(k, np.nan)):
                    row[f"{name}_{k.replace('_score', '')}"] = s.loc[c, k]
            row[f"{name}_used_before_round"] = int((before["cluster"] == c).sum())
            row[f"{name}_share_to_next_round"] = window_share(sel, c, lo, hi)
            if rand is not None:
                row[f"rand_{name}_share_to_next_round"] = window_share(rand_sel, c, lo, hi)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = os.path.join("results", args.exp)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"noise_diag_{args.method}_s{args.seed}.csv"), index=False,
              float_format="%.4f")
    pool = pd.read_parquet(os.path.join(run["cfg"]["pool_dir"], "pool.parquet"), columns=["cluster"])
    sizes = {n: int((pool["cluster"] == ids[n]).sum()) for n in ("noise", "repeat")}
    for n in ("noise", "repeat"):
        out_rounds = [int(r["round"]) for r in rows if r.get(f"{n}_active") is False]
        print(f"{n.upper()}: pool size {sizes[n]}, trained {int((sel['cluster'] == ids[n]).sum())}, "
              f"first round inactive (ran out): {out_rounds[0] if out_rounds else 'never'}")
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    print(f"uniform-guessing loss {ids['uniform_guess_loss']:.3f}")


if __name__ == "__main__":
    main()
