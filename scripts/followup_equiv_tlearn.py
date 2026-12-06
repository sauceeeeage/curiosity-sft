"""T-LEARN's cluster-balanced gain over RAND as equivalent data, on the balanced set, with RAND at 0.5F
as an anchor (follow-ups after Exp 3, Dec 6; CPU, scores already computed).

Loss = cluster-balanced loss on the balanced companion set (the primary set for this loss). Gap =
T-LEARN minus RAND, same seed; the confirmation seeds 5-9 and the earlier seeds 0-4 separately.
Anchors on the balanced set: RAND at 0.5F (seeds 0-2), RAND at F (seeds 0-9), FULL at 5F (one seed).
Assumption, as in analysis B: the loss changes by a fixed amount b per doubling of data, so a gap g
corresponds to RAND trained on D = F x 2^(-g / b). T-LEARN's gap is negative (lower loss), so D > F,
above the 0.5F anchor; the new anchor enters through b. Three choices of b, all reported:
- b_high = (RAND at F - FULL at 5F) / log2(5): the segment the gain falls in (analysis B's b);
- b_low  = RAND at 0.5F - RAND at F, paired by seed (0-2): the new anchor's local change per doubling;
- b_fit  = minus the slope of a least-squares line through the three anchors (loss vs log2 of data).
The same is reported for the main loss on the fresh natural-mix set (its primary set) for reference.

Output: results/followups/equiv_tlearn.csv, equiv_tlearn.md
Usage: uv run python scripts/followup_equiv_tlearn.py
"""

import json
import os

import numpy as np
import pandas as pd

OUT = "results/followups"


def score(exp, method, seed, key):
    p = f"{OUT}/scores/{exp}_{method}_s{seed}.json"
    with open(p) as f:
        s = json.load(f)["sets"]
    return {"cb": s["fresh_balanced"]["macro"], "main": s["fresh_natural"]["loss"]}[key]


def main():
    rows, L = [], ["# T-LEARN's gain as equivalent data, with RAND at 0.5F as an anchor (fresh sets)", ""]
    for key, label in (("cb", "cluster-balanced loss, balanced set (primary)"), ("main", "main loss, fresh natural-mix set (primary)")):
        rand = {s: score("exp1a", "rand", s, key) for s in range(10)}
        tl = {s: score("exp3", "t-learn", s, key) for s in range(10)}
        half = {s: score("fu-half", "rand", s, key) for s in range(3)}
        full = score("full", "full", 0, key)
        L_F = np.mean(list(rand.values()))
        L_H = np.mean(list(half.values()))
        b_high = (L_F - full) / np.log2(5)
        b_low = float(np.mean([half[s] - rand[s] for s in range(3)]))
        x = np.array([-1.0] * 3 + [0.0] * 10 + [np.log2(5)])
        y = np.array(list(half.values()) + list(rand.values()) + [full])
        b_fit = -np.polyfit(x, y, 1)[0]
        L += [f"**{label}.** Anchors: RAND at 0.5F {L_H:.4f} (seeds 0–2), RAND at F {L_F:.4f} (seeds 0–9, sd "
              f"{np.std(list(rand.values()), ddof=1):.4f}), FULL at 5F {full:.4f}. Change per doubling: b_high {b_high:.4f} "
              f"(F→5F), b_low {b_low:.4f} (0.5F→F, paired seeds 0–2), b_fit {b_fit:.4f} (line through the three anchors).", "",
              "| Seeds | Gap (T-LEARN − RAND) | Per seed | Equivalent data, b_high | b_low | b_fit | Seed range (b_high) |",
              "|---|---|---|---|---|---|---|"]
        for name, seeds in (("5–9 (confirmation)", range(5, 10)), ("0–4 (already seen)", range(5)), ("0–9", range(10))):
            g = np.array([tl[s] - rand[s] for s in seeds])
            D = {k: 2 ** (-g.mean() / b) for k, b in (("high", b_high), ("low", b_low), ("fit", b_fit))}
            lo, hi = 2 ** (-g.max() / b_high), 2 ** (-g.min() / b_high)
            rows.append({"loss": key, "seeds": name, "gap": g.mean(), "gap_min": g.min(), "gap_max": g.max(),
                         "D_b_high": D["high"], "D_b_low": D["low"], "D_b_fit": D["fit"], "D_lo": lo, "D_hi": hi,
                         "b_high": b_high, "b_low": b_low, "b_fit": b_fit})
            L.append(f"| {name} | {g.mean():+.4f} | {', '.join(f'{v:+.4f}' for v in g)} | {D['high']:.2f}×F | "
                     f"{D['low']:.2f}×F | {D['fit']:.2f}×F | {lo:.2f}–{hi:.2f}×F |")
        L.append("")
    pd.DataFrame(rows).to_csv(f"{OUT}/equiv_tlearn.csv", index=False)
    with open(f"{OUT}/equiv_tlearn.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
