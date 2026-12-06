"""Overnight Dec 6, analysis B (follow-ups after Exp 3; exploratory, CPU only, logged numbers only):
each method's final gap to RAND as "equivalent data": how much training data RAND would need to
reach the same loss.

Anchors: RAND at budget F (mean over its 5 seeds) and FULL at 5 x F (one seed). Assumption: the loss
changes by a fixed amount b per doubling of data, b = (RAND - FULL) / log2(5). A gap g (method minus
RAND, paired by seed, mean over the method's seeds) then corresponds to RAND trained on
D = F x 2^(-g / b). A better-than-RAND gap (g < 0) lands between F and 5F (interpolation); a worse gap
(g > 0) lands below F, outside the anchors (extrapolation). Seed noise is converted the same way:
the method's seed range of gaps, and RAND's own seed standard deviation as a factor 2^(sd / b).
Done for the main (natural-mix) loss and the cluster-balanced loss (mean over the 32 real clusters).
Main-pool seeds that existed before tonight (0-4).

Other runs considered as anchors are listed in the report; none is usable (see there).
Outputs: results/overnight/equiv_data.csv, equiv_data.md.
Usage: uv run python scripts/overnight_equiv_data.py
"""

import os

import numpy as np
import pandas as pd

from curiosity.analysis import style
from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs

OUT = "results/overnight"


def final(r: dict) -> dict:
    ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("task") == "target_loss" and e["final"]][0]
    real = cluster_ids(r["cfg"])["real"]
    return {"loss": r["summary"]["final_target_loss"], "macro": float(np.mean([ev["per_cluster"][str(c)] for c in real]))}


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for exp in ("exp1a", "exp1b", "exp3", "full"):
        for r in finished_runs(exp):
            if r["seed"] <= 4:
                res[(r["method"], r["seed"])] = final(r)
    rand_seeds = sorted(s for m, s in res if m == "rand")
    rows, consts = [], {}
    for col in ("loss", "macro"):
        rv = np.array([res[("rand", s)][col] for s in rand_seeds])
        L_R, sd_R, L_F = rv.mean(), rv.std(ddof=1), res[("full", 0)][col]
        b = (L_R - L_F) / np.log2(5)
        consts[col] = {"rand": L_R, "rand_sd": sd_R, "full": L_F, "b": b,
                       "rand_noise_factor": 2 ** (sd_R / b)}
        for m in sorted({m for m, _ in res} - {"rand", "full"}):
            seeds = sorted(s for mm, s in res if mm == m and ("rand", s) in res)
            g = np.array([res[(m, s)][col] - res[("rand", s)][col] for s in seeds])
            D = lambda x: 2 ** (-x / b)  # noqa: E731  (as a multiple of F)
            rows.append({"loss": col, "method": m, "seeds": len(seeds), "gap": g.mean(),
                         "gap_min": g.min(), "gap_max": g.max(), "equiv_data_xF": D(g.mean()),
                         "equiv_lo_xF": D(g.max()), "equiv_hi_xF": D(g.min()),
                         "extrapolated": bool(g.mean() > 0)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/equiv_data.csv", index=False)
    pd.DataFrame(consts).T.to_csv(f"{OUT}/equiv_data_anchors.csv")

    lab = lambda m: style.METHOD_STYLE.get(m, {"label": m})["label"]  # noqa: E731
    f = lambda v: f"{v:+.4f}".replace("-", "−")  # noqa: E731
    c, cm = consts["loss"], consts["macro"]
    L = ["## B. Gaps as equivalent data", "",
         f"Anchors: RAND at F (mean of {len(rand_seeds)} seeds) and FULL at 5×F (seed 0 only). Main loss: RAND "
         f"{c['rand']:.4f} (seed sd {c['rand_sd']:.4f}), FULL {c['full']:.4f}, so b = {c['b']:.4f} per doubling of data. "
         f"Cluster-balanced loss: RAND {cm['rand']:.4f} (sd {cm['rand_sd']:.4f}), FULL {cm['full']:.4f}, b = {cm['b']:.4f}. "
         "Equivalent data = the amount RAND would need for the method's loss, as a multiple of F, assuming a fixed "
         "change per doubling between and beyond the anchors.", "",
         f"**Seed noise in the same units:** RAND's own seed sd is worth a factor of {c['rand_noise_factor']:.3f} in data "
         f"(main loss) and {cm['rand_noise_factor']:.3f} (cluster-balanced): one seed standard deviation of RAND is worth about "
         f"{100 * (c['rand_noise_factor'] - 1):.0f}% / {100 * (cm['rand_noise_factor'] - 1):.0f}% more or less data.", "",
         "**Extrapolation:** every method at or above RAND maps to F or below, outside the two anchors (F and 5F); only "
         "better-than-RAND gaps are interpolated. On the main loss "
         f"{int(df[(df['loss'] == 'loss')]['extrapolated'].sum())} of {int((df['loss'] == 'loss').sum())} methods are "
         f"extrapolated; on the cluster-balanced loss {int(df[(df['loss'] == 'macro')]['extrapolated'].sum())} of "
         f"{int((df['loss'] == 'macro').sum())}. FULL is a single seed, so b itself carries RAND's and FULL's seed noise "
         f"(one RAND sd moves b by about {100 * c['rand_sd'] / (c['rand'] - c['full']):.0f}%).", "",
         "| Method | Seeds | Main gap | Equivalent data (seed range) | Cluster-bal. gap | Equivalent data (seed range) |",
         "|---|---|---|---|---|---|"]
    a = df[df["loss"] == "loss"].set_index("method")
    mm = df[df["loss"] == "macro"].set_index("method")
    for m in a.sort_values("gap").index:
        r, q = a.loc[m], mm.loc[m]
        L.append(f"| {lab(m)} | {r['seeds']} | {f(r['gap'])} | {r['equiv_data_xF']:.2f}×F ({r['equiv_lo_xF']:.2f}–{r['equiv_hi_xF']:.2f})"
                 f"{'' if r['extrapolated'] else ' (interp.)'} | {f(q['gap'])} | {q['equiv_data_xF']:.2f}×F "
                 f"({q['equiv_lo_xF']:.2f}–{q['equiv_hi_xF']:.2f}){'' if q['extrapolated'] else ' (interp.)'} |")
    L += ["", "**Other runs considered as anchors (none usable):** the M2 tuning runs at half budget "
          "(`tune-lr4e-4` etc., RAND at 0.5×F with the same LR) measured their loss on the dev split, not the held-out "
          "set, and no RAND run at F was measured on dev, so they can't be put on this scale; the mid-run evals of RAND "
          "and FULL are not runs with a smaller budget (the LR hasn't decayed there, analysis A); the secondary-budget, "
          "τ-sensitivity and M5 runs are not RAND (or not LoRA).", "",
          "**Proposal (not run):** RAND at 0.5×F on the held-out set, seeds 0–2. It adds a third anchor below F, where "
          "every worse-than-RAND method lands, and tests the fixed-per-doubling assumption there. Estimate: about half "
          "of a RAND run's training (≈ 4 of 8 GPU-min) plus the same measurement and generation evals (≈ 5–6 min), so "
          "≈ 10 min per seed, ≈ 0.5 GPU-h for 3 seeds. Optional: 0.25×F as well (≈ 0.4 GPU-h)."]
    with open(f"{OUT}/equiv_data.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
