"""The "best measure" (STATUS decision 26, fixed before any results): among the curiosity
measures LP-rel, LP-abs, WC-Adam, WC-Count and GOLD-ref, the one with the lowest mean
final target loss on the full 2,000-example held-out set over Exp 1a seeds 0, 1 and 2.

Refuses to decide until all 15 runs are finished. Prints the method name on the last
line and writes results/exp1a/best_measure.json.
Usage: uv run python scripts/best_measure.py
"""

import glob
import json
import os
import sys

import yaml

MEASURES = ["lp-rel", "lp-abs", "wc-adam", "wc-count", "gold-ref"]
SEEDS = [0, 1, 2]


def final_full_loss(run_dir: str) -> float:
    with open(os.path.join(run_dir, "eval.jsonl")) as f:
        ev = [json.loads(line) for line in f]
    recs = [e for e in ev if e.get("task") == "target_loss" and e.get("final")
            and e.get("subset") == "full"]
    return recs[-1]["target_loss"]


def main():
    losses: dict[str, dict[int, float]] = {m: {} for m in MEASURES}
    for d in glob.glob("runs/*_exp1a_*_s*"):
        if not os.path.exists(os.path.join(d, "summary.json")):
            continue
        cfg = yaml.safe_load(open(os.path.join(d, "config.yaml")))
        if cfg["method"] in MEASURES and cfg["seed"] in SEEDS:
            losses[cfg["method"]][cfg["seed"]] = final_full_loss(d)
    missing = [(m, s) for m in MEASURES for s in SEEDS if s not in losses[m]]
    if missing:
        sys.exit(f"not all runs finished; missing {missing}")
    means = {m: sum(v.values()) / len(v) for m, v in losses.items()}
    best = min(means, key=means.get)
    os.makedirs("results/exp1a", exist_ok=True)
    out = {"rule": "lowest mean final full-held-out target loss over seeds 0-2 (decision 26)",
           "per_seed": losses, "mean": means, "best": best}
    json.dump(out, open("results/exp1a/best_measure.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(best)


if __name__ == "__main__":
    main()
