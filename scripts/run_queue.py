"""Run an experiment queue seed-major (every method for seed 0, then seed 1, ...), one
process per run, skipping runs that already have a summary.json and resuming crashed ones
from their checkpoints. Each run's output goes to logs/<exp>/<method>_s<seed>.log.

Usage (inside tmux):
    uv run python scripts/run_queue.py --exp mvp --methods rand high-loss lp-rel --seeds 0 1
"""

import argparse
import datetime as dt
import os
import subprocess
import sys
import time

from curiosity.runlog import find_existing_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--configs-dir", default=None, help="default: configs/<exp>")
    ap.add_argument("--config-name", default=None,
                    help="config file stem when it differs from the method (tuning runs)")
    args = ap.parse_args()
    os.makedirs(f"logs/{args.exp}", exist_ok=True)
    failures = []
    t_queue = time.time()
    for seed in args.seeds:
        for method in args.methods:
            cfg = os.path.join(args.configs_dir or f"configs/{args.exp}",
                               f"{args.config_name or method}.yaml")
            done = find_existing_run(args.runs_root, args.exp, method, seed)
            if done and os.path.exists(os.path.join(done, "summary.json")):
                print(f"[skip] {method} s{seed}: {done}", flush=True)
                continue
            log = f"logs/{args.exp}/{method}_s{seed}.log"
            print(f"[{dt.datetime.now():%H:%M:%S}] start {method} s{seed} -> {log}", flush=True)
            t = time.time()
            with open(log, "a") as f:
                rc = subprocess.run([sys.executable, "-m", "curiosity.run", "--config", cfg,
                                     "--seed", str(seed)], stdout=f, stderr=subprocess.STDOUT).returncode
            status = "ok" if rc == 0 else f"FAILED (exit {rc})"
            print(f"[{dt.datetime.now():%H:%M:%S}] {status} {method} s{seed} "
                  f"in {time.time() - t:.0f}s", flush=True)
            if rc != 0:
                failures.append((method, seed, rc))
    print(f"queue done in {(time.time() - t_queue) / 60:.1f} min; failures: {failures}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
