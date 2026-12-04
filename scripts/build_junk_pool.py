"""Build the junk20 pool for the junk-cluster stress test (src/curiosity/data/junk.py;
docs/proposals/junk_stress.md; STATUS decision 30.1). CPU only.

Usage: uv run python scripts/build_junk_pool.py [--main data/pools/main --out data/pools/junk20]
"""

import argparse
import json

from curiosity.data.junk import build_junk_pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="data/pools/main")
    ap.add_argument("--out", default="data/pools/junk20")
    ap.add_argument("--n-remove", type=int, default=9000)
    ap.add_argument("--per-cluster", type=int, default=2500)
    a = ap.parse_args()
    man = build_junk_pool(a.main, a.out, a.n_remove, a.per_cluster)
    print(json.dumps({k: man[k] for k in ("sizes", "cluster_ids", "pool_mean_tokens", "main_pool_mean_tokens")},
                     indent=1))


if __name__ == "__main__":
    main()
