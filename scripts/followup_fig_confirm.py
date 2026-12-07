"""DRAFT figure (follow-ups after Exp 3, Dec 6): T-LEARN minus RAND, per seed, main pool.

Top: cluster-balanced loss. Seeds 0-4 on the old held-out set (their scores were already seen when the
rule was set: exploratory); seeds 5-9 on the balanced companion set (the pre-set confirmation: lower on
all 5 -> T-LEARN beats RAND). Bottom: the main loss for the same seeds, on the old set (0-4) and the
fresh natural-mix set (5-9, its primary set). Below zero = T-LEARN's loss is lower. Short horizontal
lines: each group's mean.

To be finalized after item 5 (item 4 was cancelled for scope). Output: figures/appendix/followups_tlearn_confirm_draft.{pdf,png}
and the numbers behind it, results/followups/fig_confirm_data.csv.
Usage: uv run python scripts/followup_fig_confirm.py
"""

import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
import pandas as pd

from curiosity.analysis import style

OUT = "results/followups"


def main():
    style.setup()
    d = pd.read_csv(f"{OUT}/item1_per_seed.csv").set_index(["method", "seed"])
    rows = []
    for s in range(10):
        new = s >= 5
        cb_col, main_col = ("cb_bal", "main_fresh") if new else ("cb_old", "main_old")
        rows.append({"seed": s, "group": "confirmation" if new else "exploratory",
                     "cb_set": "balanced" if new else "old held-out", "main_set": "fresh natural" if new else "old held-out",
                     "cb_gap": d.loc[("t-learn", s), cb_col] - d.loc[("rand", s), cb_col],
                     "main_gap": d.loc[("t-learn", s), main_col] - d.loc[("rand", s), main_col]})
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/fig_confirm_data.csv", index=False)

    c = style.METHOD_STYLE["t-learn"]["color"]
    fig, axes = plt.subplots(2, 1, figsize=(style.COL_W, 3.3), sharex=True)
    panels = [("cb_gap", "Cluster-balanced loss"), ("main_gap", "Main loss")]
    for ax, (col, title) in zip(axes, panels):
        ax.axhline(0, color=style.INK, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.axvline(4.5, color=style.AXIS, lw=0.6, zorder=1)
        for grp, filled in (("exploratory", False), ("confirmation", True)):
            g = t[t.group == grp]
            ax.plot(g.seed, g[col], "o", ms=5, mfc=c if filled else "white", mec=c, mew=1.0, zorder=3, ls="none",
                    label=("seeds 5–9: fresh sets, pre-set confirmation" if filled else "seeds 0–4: old held-out set, exploratory"))
            m = g[col].mean()
            x0, x1 = g.seed.min() - 0.35, g.seed.max() + 0.35
            ax.plot([x0, x1], [m, m], color=c, lw=1.0, zorder=2)
            k = int((g[col] < 0).sum())
            mtxt = "0.0000" if abs(m) < 5e-5 else f"{m:+.4f}".replace("-", "−")
            tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
            ax.text((x0 + x1) / 2, 0.97, f"mean {mtxt}\n{k}/5 seeds lower", transform=tr, ha="center", va="top",
                    fontsize=6.5, color=style.INK2)
        ax.set_title(title, loc="left")
        ax.set_ylabel("T-LEARN − RAND\n(< 0: T-LEARN lower)", fontsize=7)
        lo, hi = t[col].min(), t[col].max()
        r = hi - lo
        ax.set_ylim(min(lo, 0) - 0.15 * r, max(hi, 0) + 0.6 * r)
        ax.set_xlim(-0.6, 9.6)
    axes[1].set_xticks(range(10))
    axes[1].set_xlabel("Seed")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=7, handletextpad=0.3)
    fig.tight_layout(h_pad=0.6)
    print(style.save(fig, "followups_tlearn_confirm_draft", "figures/appendix"))
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
