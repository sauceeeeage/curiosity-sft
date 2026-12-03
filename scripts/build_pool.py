"""Build a pool and its splits, then write the purity table.

Usage: uv run python scripts/build_pool.py --config configs/pool_mvp.yaml
Writes data/pools/<name>/ (gitignored) and results/<name>_purity.csv.
"""

import argparse
import json
import os
import time

import pandas as pd
import yaml

from curiosity.data.pool import PoolSpec, build_pool


def purity_table(pool_dir: str) -> pd.DataFrame:
    """Per real cluster: size, top source and its share (PLAN §2.2), verifiable share."""
    with open(os.path.join(pool_dir, "manifest.json")) as f:
        man = json.load(f)
    pool = pd.read_parquet(os.path.join(pool_dir, "pool.parquet"))
    real = pool[pool["kind"] == "real"]
    rows = []
    for c, g in real.groupby("cluster"):
        vc = g["source"].value_counts()
        rows.append({"cluster": int(c), "size": len(g),
                     "top_source": vc.index[0].replace("ai2-adapt-dev/", ""),
                     "top_share": vc.iloc[0] / len(g),
                     "second_source": vc.index[1].replace("ai2-adapt-dev/", "") if len(vc) > 1 else "",
                     "second_share": vc.iloc[1] / len(g) if len(vc) > 1 else 0.0,
                     "n_sources": len(vc), "verifiable_share": g["verifiable"].mean(),
                     "mean_tokens": g["n_tokens"].mean()})
    out = pd.DataFrame(rows).sort_values("cluster")
    weighted = (out["top_share"] * out["size"]).sum() / out["size"].sum()
    print(f"size-weighted purity (top-source share): {weighted:.3f}")
    for name, cid in [("NOISE", man["cluster_ids"]["noise"]), ("REPEAT", man["cluster_ids"]["repeat"])]:
        print(f"{name}: cluster {cid}, {int((pool['cluster'] == cid).sum())} examples")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    spec = PoolSpec(**cfg)
    out_dir = os.path.join("data/pools", spec.name)
    t = time.time()
    man = build_pool(spec, out_dir)
    print(json.dumps({k: man[k] for k in ["sizes", "probes_borrowed_from_pool", "cluster_ids",
                                          "pool_mean_tokens", "uniform_guess_loss"]}, indent=2))
    print(f"built in {time.time() - t:.0f}s")
    tab = purity_table(out_dir)
    os.makedirs("results", exist_ok=True)
    tab.to_csv(f"results/{spec.name}_purity.csv", index=False, float_format="%.3f")
    print(tab.to_string(index=False))


if __name__ == "__main__":
    main()
