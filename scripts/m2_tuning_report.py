"""M2 tuning summary: LR search (RAND) and τ search (LP-rel), half budget, dev data only.
Selection rule: the lowest final dev-split target loss; dev GSM8K (500 GSM8K-train
problems) is reported as a secondary signal. Writes results/main/tuning.csv.

Usage: uv run python scripts/m2_tuning_report.py
"""

import glob
import json
import os

import pandas as pd
import yaml


def main():
    rows = []
    for d in sorted(glob.glob("runs/*_tune-*_s0")):
        if not os.path.exists(f"{d}/summary.json"):
            continue
        cfg = yaml.safe_load(open(f"{d}/config.yaml"))
        s = json.load(open(f"{d}/summary.json"))
        ev = [json.loads(line) for line in open(f"{d}/eval.jsonl")]
        final = [e for e in ev if e.get("task") == "target_loss" and e["final"]][-1]
        r0 = [e for e in ev if e.get("task") == "target_loss" and e["round"] == 0][0]
        gsm = [e for e in ev if e.get("task") == "gsm8k_dev"]
        rows.append({"search": "lr" if cfg["exp"].startswith("tune-lr") else "tau",
                     "exp": cfg["exp"], "method": cfg["method"], "lr": cfg["optim"]["lr"],
                     "tau": cfg["selection"]["tau"] if cfg["method"] != "rand" else None,
                     "dev_loss_round0": r0["target_loss"], "dev_loss_final": final["target_loss"],
                     "gsm8k_dev": gsm[0]["score"] if gsm else None,
                     "examples": s["examples_trained"], "steps": s["steps"],
                     "charged_over_F": s["charged_over_budget"],
                     "probe_overhead_share": s["compute"]["flops"].get("probe", 0) / s["budget_flops"],
                     "wall_min": s["wall_clock_s"] / 60, "dir": d})
    df = pd.DataFrame(rows)
    os.makedirs("results/main", exist_ok=True)
    df.to_csv("results/main/tuning.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 220)
    print(df.drop(columns=["dir"]).round(4).to_string(index=False))
    for search in ("lr", "tau"):
        d = df[df["search"] == search]
        if len(d):
            best = d.loc[d["dev_loss_final"].idxmin()]
            print(f"best {search}: {best['lr'] if search == 'lr' else best['tau']} "
                  f"(dev loss {best['dev_loss_final']:.4f})")


if __name__ == "__main__":
    main()
