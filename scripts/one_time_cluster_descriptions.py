"""One-time (PLAN §7; STATUS decision 27.4): the T-LLM judge writes a one-sentence
description of every cluster from 5 fixed sample prompts. Shared by T-LLM and T-LLM-BLIND.

Writes <pool_dir>/cluster_descriptions.json and results/main/cluster_descriptions.csv, and
logs the cost in results/one_time_costs.csv (item `cluster_descriptions`).

Usage: uv run python scripts/one_time_cluster_descriptions.py --pool-dir data/pools/main
"""

import argparse
import csv
import datetime as dt
import json
import os
import time

import pandas as pd

from curiosity import onetime
from curiosity.selectors.judge import Judge
from curiosity.selectors.teachers_llm import DESC_FILE, DESC_PROMPT, sample_prompts

JUDGE = "allenai/Olmo-3-7B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/main")
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--precision", choices=["4bit", "bf16"], default="4bit")
    args = ap.parse_args()
    pool = pd.read_parquet(os.path.join(args.pool_dir, "pool.parquet"), columns=["cluster", "messages"])
    samples = sample_prompts(pool)
    judge = Judge(args.judge, args.precision)
    judge.load()
    t = time.time()
    desc = {}
    for c, ex in samples.items():
        text = "\n".join(f"{i + 1}. " + e.replace("\n", " ") for i, e in enumerate(ex))
        desc[c] = judge.generate([{"role": "user", "content": DESC_PROMPT.format(examples=text)}]).strip()
        print(c, desc[c])
    judge.unload()
    cost = judge.pop_costs()
    with open(os.path.join(args.pool_dir, DESC_FILE), "w") as f:
        json.dump({"judge_model": args.judge, "precision": args.precision,
                   "descriptions": {str(c): d for c, d in desc.items()},
                   "samples": {str(c): v for c, v in samples.items()}}, f, indent=2)
    os.makedirs("results/main", exist_ok=True)
    pd.DataFrame([{"cluster": c, "description": d} for c, d in desc.items()]).to_csv(
        "results/main/cluster_descriptions.csv", index=False)
    new = not os.path.exists(onetime.COSTS_CSV)
    with open(onetime.COSTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=onetime.COST_FIELDS)
        if new:
            w.writeheader()
        w.writerow({"item": "cluster_descriptions", "model": args.judge, "key": args.precision,
                    "n_examples": len(desc), "tokens": cost["tokens"], "flops": f"{cost['flops']:.4e}",
                    "gpu_s": f"{cost['gpu_s']:.1f}", "used_by": "T-LLM, T-LLM-BLIND (Exp 3)",
                    "created": dt.datetime.now().isoformat(timespec="seconds")})
    print(json.dumps({**cost, "wall_s": time.time() - t}))


if __name__ == "__main__":
    main()
