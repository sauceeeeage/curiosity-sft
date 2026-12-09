"""Exploratory (post hoc, Dec 6 evening): every Part 2 method's gaps to RAND next to how long its trained
examples are and how many it trained on. CPU, logged numbers.

Per method, all its available seeds (each paired with RAND on the same seed): mean trained example length
(prompt + reply tokens, as the FLOPs count them), mean number of training examples and optimizer steps
within F, and the gap to RAND on the main test and the topic-balanced (cluster-balanced) loss, both on the
old held-out set (the one set every method was scored on). Rank correlations across methods are given.
These numbers are confounded (length, count and which clusters a method picks move together); no rule.

Outputs: results/followups/length_scatter.{csv,md}; figures/appendix/followups_length_scatter.{pdf,png}
(one scatter per loss: x = mean trained length, y = gap, marker area = number of examples).
Usage: uv run python scripts/followup_length_scatter.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import figs_v2 as F  # noqa: E402

from curiosity.analysis import style_v2 as S  # noqa: E402

OUT = "results/followups"
# label placement for crowded points: (dx, dy) in points and alignment, per panel ("main", "cb")
OFF = {"WC-Count": {"main": (-5, 0, "right"), "cb": (-5, 2, "right")},
       "WC-Adam": {"main": (5, 5, "left"), "cb": (0, 7, "center")},
       "T-LEARN": {"main": (5, 4, "left"), "cb": (5, 6, "left")},
       "WC-ONCE": {"main": (-5, 0, "right"), "cb": (-5, 3, "right")},
       "RAND-short": {"main": (-5, -3, "right"), "cb": (-5, -5, "right")},
       "PRETRAIN-T": {"main": (5, -3, "left"), "cb": (5, -5, "left")},
       "LP-abs": {"main": (5, 0, "left"), "cb": (0, 8, "center")},
       "GOLD-solve": {"main": (5, 0, "left"), "cb": (-5, -5, "right")},
       "GOLD-ref": {"main": (5, 0, "left"), "cb": (5, -3, "left")},
       "HIGH-LOSS": {"main": (5, -3, "left"), "cb": (5, 1, "left")},
       "T-EXCESS": {"main": (5, 0, "left"), "cb": (5, -8, "left")}}


def table(D):
    rows = []
    for fam, ms in F.FAMILIES:
        for m in ms:
            r = D.runs(m)
            if r.empty:
                continue
            g, cb = D.gaps(m, "main_old"), D.gaps(m, "cb_old")
            rows.append({"method": F.LABEL[m], "key": m, "family": fam.replace("\n", " "), "n": len(r),
                         "mean_tokens": r.mean_tokens.mean(), "examples": r.examples.mean(), "steps": r.steps.mean(),
                         "main_gap": g.mean(), "cb_gap": cb.mean()})
    r = D.rand
    rows.append({"method": "RAND", "key": "rand", "family": "reference", "n": len(r), "mean_tokens": r.mean_tokens.mean(),
                 "examples": r.examples.mean(), "steps": r.steps.mean(), "main_gap": 0.0, "cb_gap": 0.0})
    return pd.DataFrame(rows)


def main():
    D = F.Data()
    t = table(D)
    t.to_csv(f"{OUT}/length_scatter.csv", index=False)
    x = t[t.key != "rand"]
    rho = {(c, v): spearmanr(x[c], x[v])[0] for c in ("mean_tokens", "examples") for v in ("main_gap", "cb_gap")}
    L = ["# Gaps vs trained example length and count (exploratory, post hoc; old held-out set, all seeds)", "",
         f"Rank correlation across the {len(x)} methods (Spearman): mean trained length vs main gap "
         f"{rho[('mean_tokens', 'main_gap')]:.2f}, vs topic-balanced gap {rho[('mean_tokens', 'cb_gap')]:.2f}; "
         f"number of examples vs main gap {rho[('examples', 'main_gap')]:.2f}, vs topic-balanced gap "
         f"{rho[('examples', 'cb_gap')]:.2f}. Length, count and cluster choice move together, so these are not causal.", "",
         "| Method | Family | Seeds | Mean trained length (tokens) | Examples | Steps | Main gap | Topic-balanced gap |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in t.sort_values("mean_tokens").iterrows():
        L.append(f"| {r.method} | {r.family} | {r.n} | {r.mean_tokens:.1f} | {r.examples:.0f} | {r.steps:.1f} | "
                 f"{r.main_gap:+.4f} | {r.cb_gap:+.4f} |")
    with open(f"{OUT}/length_scatter.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))

    S.setup("paper")
    fig, axes = S.figure(S.FULL_W, 3.0, ncols=2)
    smin, smax = t.examples.min(), t.examples.max()
    for ax, (col, ylab), pan in zip(axes, (("main_gap", "Main-test loss minus RAND (×0.001)\nlower is better"),
                                           ("cb_gap", "Topic-balanced loss minus RAND (×0.001)\nlower is better")), ("main", "cb")):
        for _, r in t.iterrows():
            fu = r.key in F.FOLLOWUP
            c = S.TLEARN if r.key == "t-learn" else (S.GRAY_MID if r.key == "rand" else S.GRAY_DARK)
            area = 10 + 70 * (r.examples - smin) / (smax - smin)
            ax.scatter(r.mean_tokens, r[col] * F.MILLI, s=area, facecolors="white" if fu else c, edgecolors=c,
                       linewidths=0.8, zorder=3)
            dx, dy, ha = OFF.get(r.method, {}).get(pan, (5, 0, "left"))
            ax.annotate(r.method, (r.mean_tokens, r[col] * F.MILLI), xytext=(dx, dy), textcoords="offset points",
                        va="center", ha=ha, fontsize=6.5, color=S.INK)
        ax.set_xlim(395, 520)
        S.rand_line(ax, "h", text="RAND", where="start")
        ax.set_xlabel("Mean trained example length (tokens)")
        ax.set_ylabel(ylab)
        F.milli(ax)
    for sz, lab in ((smin, f"{smin:,.0f} examples"), (smax, f"{smax:,.0f}")):
        axes[0].scatter([], [], s=10 + 70 * (sz - smin) / (smax - smin), facecolors=S.GRAY_DARK, edgecolors=S.GRAY_DARK, label=lab)
    axes[0].legend(loc="upper left", fontsize=S.FONT_PT, handletextpad=0.3, borderaxespad=0.4, title="marker area", title_fontsize=S.FONT_PT)
    os.makedirs("figures/appendix", exist_ok=True)
    for ext in ("pdf", "png"):
        p = f"figures/appendix/followups_length_scatter.{ext}"
        fig.savefig(p, dpi=300, metadata=S.meta(p))
    print("figures/appendix/followups_length_scatter.{pdf,png}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
