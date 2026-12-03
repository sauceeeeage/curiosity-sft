"""Build Exp 1b's solve probes (data/solve_probes.py): 16 checkable hold-out examples for
each verifiable cluster (>= 50% checkable probes; STATUS decision 24). Writes
<pool_dir>/solve_probes.parquet and solve_probes.json, and copies the report to
results/main/solve_probes.json.

Usage: uv run python scripts/build_solve_probes.py --pool-dir data/pools/main
"""

import argparse
import json
import os

from curiosity.data.solve_probes import build_solve_probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/main")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--per-cluster", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rep = build_solve_probes(args.pool_dir, threshold=args.threshold, per_cluster=args.per_cluster,
                             seed=0, device=args.device)
    os.makedirs("results/main", exist_ok=True)
    with open("results/main/solve_probes.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
