"""Item 6 (follow-ups after Exp 3): analysis B redone with RAND at 0.5 x F as a third anchor.
CPU, logged numbers and the fresh-set scores.

Last night's B (scripts/overnight_equiv_data.py) had two anchors, RAND at F (mean of seeds 0-4) and
FULL at 5 x F (one seed), and assumed the loss changes by a fixed amount b per doubling of data. Every
main-loss gap was worse than RAND, so every conversion landed below F, outside the anchors.

Now a third anchor: RAND at 0.5 x F (seeds 0-2, configs/fu-half/rand.yaml, same settings as RAND
except the budget). In words:
- b_low  = loss(RAND 0.5F) - loss(RAND F): the change for the one doubling from 0.5F to F;
- b_high = (loss(RAND F) - loss(FULL 5F)) / log2(5): the change per doubling from F to 5F (last
  night's b).
If the "fixed change per doubling" assumption held, the two would be equal; their ratio is reported
as a check. A gap g (method minus RAND, paired by seed, mean over the method's seeds) converts to
D = F x 2^(-g / b), using b_low when g > 0 (worse than RAND, D < F) and b_high when g < 0. A worse
gap is now an interpolation if D >= 0.5F and an extrapolation only below that.

Losses: main (natural mix) and cluster-balanced (mean of the 32 real clusters), on
- the old held-out set (every run's own end-of-run eval; methods: Exp 1a, 1b, 3 and FULL);
Seeds (changed Dec 6 evening, "one number per method everywhere"): every method uses all its available
seeds, each paired with RAND on the same seed, and the RAND-at-F anchor is the mean of all RAND seeds
(0-9). The first version used seeds 0-4 only, keeping the confirmation seeds 5-9 out until they had
been scored; they now are.
- the fresh sets, where scored (results/followups/scores/): main loss on the fresh natural-mix set,
  cluster-balanced loss on the balanced companion set (the primary sets fixed before scoring).
Seed noise converted the same way: RAND's seed sd as a factor 2^(sd / b_low).

Outputs: results/followups/equiv_data.csv, equiv_data_anchors.csv, equiv_data.md
Usage: uv run python scripts/followup_equiv_data.py
"""

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs

OUT = "results/followups"
SCORES = f"{OUT}/scores"
EXPS = ("exp1a", "exp1b", "exp3", "full")


def old(r: dict) -> dict:
    ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("task") == "target_loss" and e["final"]][0]
    real = cluster_ids(r["cfg"])["real"]
    return {"loss": r["summary"]["final_target_loss"], "macro": float(np.mean([ev["per_cluster"][str(c)] for c in real]))}


def fresh(r: dict):
    p = f"{SCORES}/{r['cfg']['exp']}_{r['method']}_s{r['seed']}.json"
    if not os.path.exists(p):
        return None
    with open(p) as f:
        s = json.load(f)["sets"]
    return {"loss": s["fresh_natural"]["loss"], "macro": s["fresh_balanced"]["macro"]}


def convert(res: dict, col: str, label: str):
    rand = sorted(s for m, s in res if m == "rand")
    half = sorted(s for m, s in res if m == "rand-half")
    if len(rand) < 2 or not half or ("full", 0) not in res:
        return None, []
    rv = np.array([res[("rand", s)][col] for s in rand])
    hv = np.array([res[("rand-half", s)][col] for s in half])
    L_R, sd_R, L_H, L_F = rv.mean(), rv.std(ddof=1), hv.mean(), res[("full", 0)][col]
    b_low, b_high = L_H - L_R, (L_R - L_F) / np.log2(5)
    paired_low = [res[("rand-half", s)][col] - res[("rand", s)][col] for s in half if ("rand", s) in res]
    anchors = {"set": label, "loss": col, "rand_F": L_R, "rand_F_sd": sd_R, "rand_F_seeds": len(rand),
               "rand_half": L_H, "rand_half_seeds": len(half), "rand_half_per_seed": hv.tolist(),
               "full_5F": L_F, "b_low": b_low, "b_low_paired_mean": float(np.mean(paired_low)),
               "b_high": b_high, "b_low_over_b_high": b_low / b_high,
               "rand_noise_factor_low": 2 ** (sd_R / b_low), "rand_noise_factor_high": 2 ** (sd_R / b_high)}
    rows = []
    for m in sorted({m for m, _ in res} - {"rand", "full", "rand-half"}):
        seeds = sorted(s for mm, s in res if mm == m and ("rand", s) in res)
        if not seeds:
            continue
        g = np.array([res[(m, s)][col] - res[("rand", s)][col] for s in seeds])

        def D(x):
            return 2 ** (-x / (b_low if x > 0 else b_high))

        d = D(g.mean())
        rows.append({"set": label, "loss": col, "method": m, "seeds": len(seeds), "gap": g.mean(),
                     "gap_min": g.min(), "gap_max": g.max(), "equiv_data_xF": d,
                     "equiv_lo_xF": D(g.max()), "equiv_hi_xF": D(g.min()),
                     "equiv_two_anchor_xF": 2 ** (-g.mean() / b_high),
                     "position": "between F and 5F" if d >= 1 else ("between 0.5F and F" if d >= 0.5 else "below 0.5F (extrapolated)")})
    return anchors, rows


def main():
    res_old, res_fresh = {}, {}
    for exp in EXPS + ("fu-half",):
        for r in finished_runs(exp):
            m = "rand-half" if exp == "fu-half" else r["method"]
            res_old[(m, r["seed"])] = old(r)
            fr = fresh(r)
            if fr:
                res_fresh[(m, r["seed"])] = fr
    A, R = [], []
    for res, label in ((res_old, "old held-out"), (res_fresh, "fresh (natural / balanced)")):
        for col in ("loss", "macro"):
            a, rows = convert(res, col, label)
            if a:
                A.append(a)
                R += rows
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(A).to_csv(f"{OUT}/equiv_data_anchors.csv", index=False)
    df = pd.DataFrame(R)
    df.to_csv(f"{OUT}/equiv_data.csv", index=False)
    name = {"loss": "main loss", "macro": "cluster-balanced loss"}
    L = ["# Item 6: gaps as equivalent data, with RAND at 0.5F as a third anchor", ""]
    for a in A:
        L += [f"**{a['set']}, {name[a['loss']]}.** RAND at 0.5F {a['rand_half']:.4f} ({a['rand_half_seeds']} seeds), "
              f"RAND at F {a['rand_F']:.4f} ({a['rand_F_seeds']} seeds, sd {a['rand_F_sd']:.4f}), FULL at 5F {a['full_5F']:.4f}. "
              f"Change per doubling: {a['b_low']:.4f} from 0.5F to F (paired seeds: {a['b_low_paired_mean']:.4f}), "
              f"{a['b_high']:.4f} from F to 5F; ratio {a['b_low_over_b_high']:.2f}. One RAND seed sd = "
              f"{(a['rand_noise_factor_low'] - 1) * 100:.0f}% of data below F.", ""]
    if len(df):
        for (st, col), d in df.groupby(["set", "loss"], sort=False):
            L += [f"**{st}, {name[col]}**", "",
                  "| Method | Seeds | Gap to RAND | Equivalent data (x F) | Seed range (x F) | Two anchors only (x F) | Where |",
                  "|---|---|---|---|---|---|---|"]
            for _, r in d.sort_values("equiv_data_xF", ascending=False).iterrows():
                L.append(f"| {r.method} | {r.seeds} | {r.gap:+.4f} | {r.equiv_data_xF:.2f} | {r.equiv_lo_xF:.2f}–{r.equiv_hi_xF:.2f} | "
                         f"{r.equiv_two_anchor_xF:.2f} | {r.position} |")
            L.append("")
    with open(f"{OUT}/equiv_data.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
