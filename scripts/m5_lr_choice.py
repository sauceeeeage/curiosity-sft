"""M5 full-FT LR choice (STATUS decision 32.3): the lowest final dev-split loss among the
three half-budget RAND runs (1e-5, 2e-5, 4e-5); no extension past the grid, whichever end
wins. Writes results/m5/lr_search.json.

Usage: uv run python scripts/m5_lr_choice.py
"""

import glob
import json
import os

import yaml

rows = []
for d in sorted(glob.glob("runs/*_tune-full-lr*_rand_s0")):
    if not os.path.exists(os.path.join(d, "summary.json")):
        continue
    s = json.load(open(os.path.join(d, "summary.json")))
    lr = float(yaml.safe_load(open(os.path.join(d, "config.yaml")))["optim"]["lr"])
    gen = s.get("generation_evals", {})
    rows.append({"run": d, "lr": lr, "dev_loss": s["final_target_loss"], "dev_generation": gen,
                 "peak_mem_gb": s["peak_mem_gb"], "wall_clock_s": s["wall_clock_s"]})
rows.sort(key=lambda r: r["lr"])
best = min(rows, key=lambda r: r["dev_loss"])
out = {"grid": [r["lr"] for r in rows], "runs": rows, "chosen_lr": best["lr"],
       "at_grid_edge": best["lr"] in (rows[0]["lr"], rows[-1]["lr"]),
       "rule": "lowest final dev-split loss; no extension past the grid (decision 32.3)"}
os.makedirs("results/m5", exist_ok=True)
with open("results/m5/lr_search.json", "w") as f:
    json.dump(out, f, indent=2)
for r in rows:
    print(f"lr {r['lr']:.0e}: dev loss {r['dev_loss']:.4f}  ({r['wall_clock_s'] / 60:.1f} min)")
print(f"chosen LR: {best['lr']:.0e}" + (" (at the edge of the grid)" if out["at_grid_edge"] else ""))
