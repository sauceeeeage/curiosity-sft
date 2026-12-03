"""M2 pool report: decontamination counts, cluster purity at K = 32, and the share of
checkable (verifiable) examples in every cluster, in the pool and among the 16 probes
(STATUS decision 16). Writes results/main/pool_report.json and results/main/clusters.csv.

Usage: uv run python scripts/m2_pool_report.py --pool-dir data/pools/main
"""

import argparse
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/main")
    args = ap.parse_args()
    with open(os.path.join(args.pool_dir, "manifest.json")) as f:
        man = json.load(f)
    pool = pd.read_parquet(os.path.join(args.pool_dir, "pool.parquet"))
    probes = pd.read_parquet(os.path.join(args.pool_dir, "probes.parquet"))
    name = man["spec"]["name"]
    out = os.path.join("results", name)
    os.makedirs(out, exist_ok=True)

    real = pool[pool["kind"] == "real"]
    rows = []
    for c, g in real.groupby("cluster"):
        vc = g["source"].str.replace("ai2-adapt-dev/", "").value_counts()
        pr = probes[probes["cluster"] == c]
        rows.append({"cluster": int(c), "size": len(g), "top_source": vc.index[0],
                     "top_share": vc.iloc[0] / len(g), "mean_tokens": g["n_tokens"].mean(),
                     "checkable_share_pool": g["verifiable"].mean(),
                     "checkable_probes_of_16": int(pr["verifiable"].sum()),
                     "kodcode_share": (g["source"] == "kodcode").mean(),
                     "math_checkable_share": (g["verifiable"] & (g["source"] != "kodcode")).mean()})
    cl = pd.DataFrame(rows).sort_values("checkable_share_pool", ascending=False)
    cl.to_csv(os.path.join(out, "clusters.csv"), index=False, float_format="%.3f")
    weighted = (cl["top_share"] * cl["size"]).sum() / cl["size"].sum()
    n80 = int((cl["checkable_probes_of_16"] >= 0.8 * 16).sum())
    n50 = int((cl["checkable_probes_of_16"] >= 0.5 * 16).sum())
    src = pool.groupby("source").size().rename("n").reset_index()
    rep = {"sizes": man["sizes"], "pool_mean_tokens": man["pool_mean_tokens"],
           "decontamination": man.get("decontamination"),
           "purity_size_weighted": weighted,
           "clusters_with_>=80pct_checkable_probes": n80,
           "clusters_with_>=50pct_checkable_probes": n50,
           "composition": {r.source: int(r.n) for r in src.itertuples()}}
    with open(os.path.join(out, "pool_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    pd.set_option("display.width", 200)
    print(json.dumps({k: v for k, v in rep.items() if k != "composition"}, indent=2))
    print(cl.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
