"""Overnight Dec 6, analysis D (follow-ups after Exp 3; exploratory, CPU only, logged numbers only):
did any cluster run out of unused examples in any run?

The cluster sampler draws each example once; a cluster whose examples are all used becomes
inactive and its share goes to the other clusters. For every finished run (all experiments except
fast-dev and timing runs), this counts the examples trained per cluster (selection.jsonl) against
the cluster's size in the run's pool, and records the budget fraction (charged, from metrics.jsonl)
at which a cluster's last example was used. Exp 2 replays train on their source run's examples, so
they repeat its exhaustion and are left out. FULL trains on the whole pool by design and is listed
separately. Also checks that no run trained an example twice.

Outputs: results/overnight/exhaustion.csv (one row per run x exhausted cluster), exhaustion.md.
Usage: uv run python scripts/overnight_exhaustion.py
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, finished_runs

OUT = "results/overnight"
SKIP = ("fastdev", "m0timing", "exp2")


def pool_info(pool_dir: str, cache: dict):
    if pool_dir not in cache:
        cl = pd.read_parquet(os.path.join(pool_dir, "pool.parquet"), columns=["cluster"])["cluster"].to_numpy()
        man = json.load(open(os.path.join(pool_dir, "manifest.json")))
        ids = man["cluster_ids"]
        names = {c: f"real {c}" for c in ids["real"]}
        names[ids["noise"]] = "NOISE"
        names[ids["repeat"]] = "REPEAT"
        for c, k in ids.get("junk_kind", {}).items():
            names[int(c)] = {"noise": "random-token junk", "mismatch": "mismatched-reply junk"}[k] + f" {c}"
        cache[pool_dir] = (np.bincount(cl), names)
    return cache[pool_dir]


def main():
    os.makedirs(OUT, exist_ok=True)
    exps = sorted({os.path.basename(d).split("_")[1] for d in glob.glob("runs/2026*_*_*_s*")})
    exps = [e for e in exps if not any(s in e for s in SKIP)]
    cache, rows, per_run, dupes = {}, [], [], []
    for exp in exps:
        for r in finished_runs(exp):
            if exp in ("exp1a", "exp3") and r["seed"] > 4:
                continue  # tonight's confirmation seeds stay out of exploratory analyses
            size, names = pool_info(r["cfg"]["pool_dir"], cache)
            sel = _jsonl(os.path.join(r["dir"], "selection.jsonl"))
            met = [m for m in _jsonl(os.path.join(r["dir"], "metrics.jsonl")) if "loss" in m]
            prog = {m["step"]: m["frac_budget"] for m in met}
            ids = [i for s in sel for i in s["ids"]]
            if len(ids) != len(set(ids)):
                dupes.append(r["dir"])
            count = np.zeros(len(size), int)
            done = {}
            for s in sel:
                count += np.bincount(s["clusters"], minlength=len(size))[:len(size)]
                for c in np.nonzero((count >= size) & (size > 0))[0]:
                    done.setdefault(int(c), prog[s["step"]])
            per_run.append({"exp": exp, "method": r["method"], "seed": r["seed"], "n_exhausted": len(done)})
            for c, f in done.items():
                rows.append({"exp": exp, "method": r["method"], "seed": r["seed"], "cluster": c,
                             "name": names.get(c, str(c)), "size": int(size[c]), "frac_of_F": f})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/exhaustion.csv", index=False)
    pr = pd.DataFrame(per_run)
    L = ["## D. Cluster exhaustion", "",
         f"Checked {len(pr)} finished runs in {len(set(pr['exp']))} experiments ({', '.join(sorted(set(pr['exp'])))}); "
         "Exp 2 replays repeat their source's examples and are left out; main-pool seeds 5–9 (tonight's "
         "confirmation pairs) are left out. "
         f"Runs that trained an example twice: {len(dupes)}.", ""]
    non_full = df[df["exp"] != "full"] if len(df) else df
    if len(non_full) == 0:
        L.append("**No cluster ran out of unused examples in any run** (other than FULL, which uses the whole pool by design).")
    else:
        g = non_full.groupby(["exp", "method", "name", "size"]).agg(
            seeds=("seed", lambda x: ",".join(str(v) for v in sorted(x))),
            first=("frac_of_F", "min"), mean=("frac_of_F", "mean")).reset_index()
        tot = pr[pr["exp"] != "full"].groupby(["exp", "method"])["seed"].nunique()
        L += ["| Experiment | Method | Cluster | Size | Seeds where it ran out (of all) | Point in the budget (frac. of F): earliest, mean |",
              "|---|---|---|---|---|---|"]
        for _, r in g.sort_values(["exp", "method", "mean"]).iterrows():
            L.append(f"| {r['exp']} | {r['method']} | {r['name']} | {r['size']} | {r['seeds']} (of {tot[(r['exp'], r['method'])]}) | "
                     f"{r['first']:.2f}, {r['mean']:.2f} |")
        rest = pr[pr["exp"] != "full"]
        never = sorted(set(rest["exp"] + "/" + rest["method"]) - set(non_full["exp"] + "/" + non_full["method"]))
        L += ["", f"No cluster ran out in: {', '.join(never)}."]
    if "full" in set(pr["exp"]):
        f = df[df["exp"] == "full"]
        L += ["", f"FULL (5× data, the whole pool): {f['cluster'].nunique()} clusters used up, the first at "
              f"{f['frac_of_F'].min():.2f} of its budget (expected: it trains on every example)."]
    with open(f"{OUT}/exhaustion.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
