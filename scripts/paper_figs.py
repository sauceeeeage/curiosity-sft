"""Paper figures and tables for the Part 2 paper (paper/draft.md, typeset in paper/main.tex; Dec 9, 2026).

Every number comes from runs/ and results/ (no hand-typed values). Style: src/curiosity/analysis/style_v2.py,
paper setting (8-9 pt, AAAI column 3.3 in, full width 7 in, vector PDF + PNG). One saturated color, T-LEARN's;
every other method gray; RAND a dashed gray line; filled markers = pre-set results, hollow = exploratory or
post hoc; outlined bars = post hoc methods.

Sets and seeds (as in the draft):
- Table 1, Figure 1 and Figure 2: the original held-out set (2,000 examples, natural mix; every run's own
  end-of-run eval); topic-balanced = the mean of the 32 topics' pooled losses on that set. All seeds of each
  method, each paired with RAND on the same seed (results/tables/table1_v2.csv, scripts/figs_v2.py).
- Figures 3 and 4 and the short-random table: the new test sets (natural mix 2,000; balanced 3,200), seeds 5-9;
  the junk pool's clean held-out test, seeds 0-4.

Main text (draft v3): fig1 (equivalent data against the share of the budget spent measuring), fig2 (what vs
when), fig3 (T-LEARN vs short random), table1.
Appendix: A the equivalent-data bars (old Figure 1) and cost per token; B method definitions; C seeds per method;
G benchmarks (all seeds) and paired with RAND; H length follow-ups (table; where the short-example gain comes
from (old Figure 4); the short random vs T-LEARN table; WC-Count cut to 64 vs 256 tokens; junk share over
training; topic shares T-LEARN vs RAND). Also the small-third share behind Section 4.4's "about 70%".

Outputs: figures/paper_final/*.{pdf,png}, results/tables/paper/*.tex, results/paper_final/*.csv.
Usage: uv run python scripts/paper_figs.py     (then scripts/build_paper.py copies them into paper/ and compiles)
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(__file__))
import figs_v2 as V  # noqa: E402

from curiosity.analysis import style_v2 as S  # noqa: E402
from curiosity.analysis.load import _jsonl  # noqa: E402

FIG = "figures/paper_final"
TAB = "results/tables/paper"
DATA = "results/paper_final"
T1 = "results/tables/table1_v2.csv"
MILLI = 1000.0
POSTHOC = {"wc-once", "pretrain-t", "rand-short", "short-n", "rand-steps"}
NAME = {**V.LABEL, "rand-short": "Short random", "full": "FULL"}
# every method run at the equal-compute budget F (SHORT-N stops early, FULL uses 5F: not in Figure 1)
EQUAL = ["unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "gold-ref", "wc-count", "wc-adam",
         "lp-solve", "gold-solve", "t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled",
         "wc-once", "pretrain-t", "rand-short", "rand-steps"]
# Table 1 groups, in the draft's order
GROUPS = [("Learning progress", ["lp-rel", "lp-abs"]),
          ("Partly known", ["gold-ref"]),
          ("Weight change", ["wc-count", "wc-adam"]),
          ("Correctness", ["lp-solve", "gold-solve"]),
          ("Teachers", ["t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled"]),
          ("Baselines", ["unif", "high-loss", "mid-ppl", "static-e2h"]),
          ("Post hoc", ["wc-once", "pretrain-t", "rand-short", "short-n", "rand-steps"])]


def fig_label(m):
    return NAME[m] + ("†" if m in POSTHOC else "")


def tex_label(m):
    return NAME[m] + ("$^\\dagger$" if m in POSTHOC else "")


def sgn(v, nd=4):
    return f"{v:+.{nd}f}".replace("-", "−")


def tsg(v, nd=4):
    return f"${v:+.{nd}f}$"


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def gap_label(what="Loss minus random"):
    return f"{what} (×0.001)\nlower is better"


# ------------------------------------------------------------------------------------------ Figure 1 and Appendix A bars
def equiv_rows(D):
    """Every equal-compute method: n, mean gap, equivalent data, seed range, measuring share (Table 1's numbers)."""
    t1 = pd.read_csv(T1).set_index("method")
    rows = []
    for m in EQUAL:
        g = D.gaps(m)
        e = D.equiv(g.to_numpy())
        eq = float(D.equiv(g.mean()))
        assert abs(eq - t1.loc[m, "equiv"]) < 1e-9 and len(g) == t1.loc[m, "n"], m  # same numbers as Table 1
        rows.append({"method": m, "n": len(g), "gap": g.mean(), "equiv": eq, "seed_min": e.min(), "seed_max": e.max(),
                     "measuring": 100 * float(t1.loc[m, "overhead"])})
    return pd.DataFrame(rows)


WC_FAMILY = ["wc-count", "t-learn", "wc-once", "pretrain-t"]
# labels placed by hand where there is room: ("off", dx, dy) in points next to the point, or ("at", x, y) in data
# coordinates with a thin leader line; unlabeled methods are the grey points (all named in Table 1)
LABEL_AT = {"wc-count": ("off", 5, -1), "t-learn": ("off", 5, -9), "t-excess": ("off", 6, 0), "t-llm": ("off", 6, 0),
            "mid-ppl": ("off", 6, 0), "lp-solve": ("off", 0, -10), "lp-rel": ("off", -6, 0),
            "rand-short": ("at", 1.6, 1.17), "pretrain-t": ("at", 2.9, 1.125), "wc-once": ("at", 3.9, 1.075),
            "rand-steps": ("at", 1.3, 0.86)}


def fig1(D):
    """Equivalent data against the share of the budget spent measuring, every equal-compute method (original
    held-out set, all seeds); the weight-change family joined by a line; short random open."""
    t = equiv_rows(D)
    # spread points that share (almost) the same measuring share, so markers and seed bars don't overlap
    t["x"] = t["measuring"]
    zero = {"rand-short": -1.0, "mid-ppl": -0.9, "static-e2h": -0.5, "rand-steps": -0.3, "unif": 0.1,
            "t-llm-blind": 0.35, "pretrain-t": 0.5}  # the 0% group, spread by hand (T-LLM-BLIND measures 0.25%)
    for m, dx in zero.items():
        assert t.loc[t.method == m, "measuring"].iloc[0] < 0.5, m
        t.loc[t.method == m, "x"] = dx
    for _, grp in t[~t.method.isin(list(zero))].groupby(t["measuring"].round(0)):
        if len(grp) > 1:
            order = grp.sort_values("equiv").index
            w = 0.9 if len(order) > 4 else 0.36
            offs = np.linspace(-w, w, len(order)) if len(order) > 2 else np.array([-0.25, 0.25])
            t.loc[order, "x"] = grp.loc[order, "measuring"].to_numpy() + offs
    t.to_csv(f"{DATA}/fig1_equiv_vs_measuring.csv", index=False)
    fig, ax = S.figure(S.COL_W, 2.7)
    ax.axhline(1.0, color=S.GRAY_MID, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.annotate("random", (7.6, 1.0), xytext=(0, 2), textcoords="offset points",
                ha="center", va="bottom", color=S.GRAY_MID, fontsize=S.FONT_PT)  # free stretch of the line
    fam = t.set_index("method").loc[WC_FAMILY]
    ax.plot(fam.x, fam.equiv, color=S.GRAY_DARK, lw=1.0, zorder=2)
    for _, r in t.iterrows():
        inf = r.method in WC_FAMILY
        c = S.TLEARN if r.method == "t-learn" else (S.GRAY_DARK if inf or r.method == "rand-short" else S.GRAY_MID)
        ax.plot([r.x, r.x], [r.seed_min, r.seed_max], color=c, lw=0.6, alpha=0.8, zorder=2, solid_capstyle="butt")
        face = "white" if r.method == "rand-short" else c
        ax.plot(r.x, r.equiv, "o", ms=S.MS + (0.6 if inf or r.method == "rand-short" else 0), mfc=face, mec=c,
                mew=0.9, zorder=4)
        if r.method in LABEL_AT:
            kind, a, b = LABEL_AT[r.method]
            txt = fig_label(r.method) + (" (extrapolated)" if r.equiv < 0.5 else "")
            col = S.TLEARN if r.method == "t-learn" else S.INK
            if kind == "off":
                ax.annotate(txt, (r.x, r.equiv), xytext=(a, b), textcoords="offset points",
                            ha="left" if a > 0 else ("right" if a < 0 else "center"),
                            va="center", fontsize=S.FONT_PT, color=col, zorder=5)
            else:
                ax.annotate(txt, (r.x, r.equiv), xytext=(a, b), textcoords="data", ha="left", va="center",
                            fontsize=S.FONT_PT, color=col, zorder=5,
                            arrowprops={"arrowstyle": "-", "color": S.GRAY_MID, "lw": 0.5, "shrinkA": 1, "shrinkB": 3})
    ax.set_xlim(-1.7, 16.8)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_ylim(0.33, 1.2)
    ax.set_xlabel("Share of the budget spent measuring (%)")
    ax.set_ylabel("Equivalent data (× random's)\nhigher is better")
    return S.save_paper(fig, "fig1_equiv_vs_measuring", FIG)


def fig_a_bars(D):
    """The bar chart of every equal-compute method's equivalent data (Appendix A; was Figure 1)."""
    t1 = pd.read_csv(T1).set_index("method")
    rows = []
    for m in EQUAL:
        g = D.gaps(m)
        e = D.equiv(g.to_numpy())
        eq = float(D.equiv(g.mean()))
        assert abs(eq - t1.loc[m, "equiv"]) < 1e-9 and len(g) == t1.loc[m, "n"], m  # same numbers as Table 1
        rows.append({"method": m, "n": len(g), "gap": g.mean(), "equiv": eq, "seed_min": e.min(), "seed_max": e.max()})
    t = pd.DataFrame(rows).sort_values("equiv").reset_index(drop=True)
    t.to_csv(f"{DATA}/appA_equivalent_bars.csv", index=False)
    fig, ax = S.figure(S.COL_W, 3.5)
    n = len(t)
    yf = n + 0.25  # FULL's row
    for i, r in t.iterrows():
        if r.method in POSTHOC:
            ax.barh(i, r.equiv, height=0.62, facecolor="none", edgecolor=S.GRAY_DARK, linewidth=0.8, zorder=2)
        else:
            ax.barh(i, r.equiv, height=0.62, color=S.TLEARN if r.method == "t-learn" else S.GRAY_LIGHT, zorder=2)
        ax.plot([r.seed_min, r.seed_max], [i, i], color=S.INK, lw=0.6, zorder=3, solid_capstyle="butt")
        ax.text(1.0, i, f"{r.equiv:.2f}×", transform=ax.get_yaxis_transform(), va="center", ha="right",
                fontsize=S.FONT_PT, color=S.INK, zorder=4)
        if r.equiv < 0.5:  # below the 0.5F anchor
            ax.text(r.seed_max + 0.02, i, "extrapolated", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_DARK)
    xmax = 1.45
    ax.annotate("", xy=(xmax, yf), xytext=(0.0, yf), xycoords="data",
                arrowprops={"arrowstyle": "-|>", "color": S.GRAY_DARK, "lw": 1.0, "shrinkA": 0, "shrinkB": 0},
                annotation_clip=False)
    ax.set_yticks(list(range(n)) + [yf], [fig_label(m) for m in t.method] + ["FULL (5× compute)"])
    ax.tick_params(axis="y", length=0)
    ax.axvline(1.0, color=S.GRAY_MID, lw=0.9, ls=(0, (5, 3)), zorder=1)
    ax.text(1.0, yf + 0.62, "random", va="bottom", ha="center", fontsize=S.FONT_PT, color=S.GRAY_MID)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, yf + 0.6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Equivalent data (× random's)\nhigher is better")
    ax.spines["left"].set_visible(False)
    return S.save_paper(fig, "appA_equivalent_bars", FIG)


# ------------------------------------------------------------------------------------------ Figure 2
def fig2(D):
    o = V.order_data(D)
    wc, wo = V.wc_once_data(D)
    o.to_csv(f"{DATA}/fig2_order.csv", index=False)
    pd.DataFrame([{"method": m, "seed": s, "gap": v} for m, ser in (("wc-count", wc), ("wc-once", wo))
                  for s, v in ser.items()]).to_csv(f"{DATA}/fig2_wc_once.csv", index=False)
    fig, (a, b) = S.figure(S.COL_W, 2.25, ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.8, 1]})
    pos = {"wc-count": (0, 1), "lp-abs": (2.35, 3.35)}
    for m, (x0, x1) in pos.items():
        g = o[o.method == m]
        for _, r in g.iterrows():
            a.plot([x0, x1], [r.original * MILLI, r.shuffled * MILLI], color=S.GRAY_LIGHT, lw=0.8, zorder=1)
        S.seed_dots(a, x0, g.original * MILLI, S.GRAY_DARK, True, width=0.26)
        S.seed_dots(a, x1, g.shuffled * MILLI, S.GRAY_DARK, True, width=0.26)
        a.text((x0 + x1) / 2, 0.98, V.LABEL[m], transform=a.get_xaxis_transform(), ha="center", va="top",
               fontsize=S.FONT_PT)
    a.set_xticks([0, 1, 2.35, 3.35], ["own order", "shuffled", "own order", "shuffled"], rotation=35, ha="right",
                 rotation_mode="anchor")
    a.set_xlim(-0.5, 3.85)
    S.rand_line(a, "h", text="random")
    a.set_ylabel(gap_label())
    a.set_title("Same data, shuffled", loc="left", fontsize=S.LABEL_PT)
    for x in wc.index.intersection(wo.index):
        b.plot([0, 1], [wc[x] * MILLI, wo[x] * MILLI], color=S.GRAY_LIGHT, lw=0.8, zorder=1)
    S.seed_dots(b, 0, wc * MILLI, S.GRAY_DARK, True, width=0.25)
    S.seed_dots(b, 1, wo * MILLI, S.GRAY_DARK, False, width=0.25)
    b.set_xticks([0, 1], ["every round", "once"], rotation=35, ha="right", rotation_mode="anchor")
    b.set_xlim(-0.55, 1.55)
    S.rand_line(b, "h", label=False)
    b.set_title("Measured", loc="left", fontsize=S.LABEL_PT)
    b.tick_params(axis="y", labelleft=False)
    vals = np.concatenate([o.original, o.shuffled, wc.to_numpy(), wo.to_numpy()]) * MILLI
    top, bot = max(vals.max(), 0), min(vals.min(), 0)
    a.set_ylim(bot - 0.1 * (top - bot), top + 0.22 * (top - bot))
    for ax in (a, b):
        ax.tick_params(axis="x", length=0)
        V.milli(ax)
    return S.save_paper(fig, "fig2_what_vs_when", FIG)


# ------------------------------------------------------------------------------------------ Figure 3
def fig3(D):
    from matplotlib.lines import Line2D

    jr = D.runs("rand", "junk20")
    cols = [("Main test", "seeds 5–9", lambda m: D.gaps(m, "main_fresh", range(5, 10))),
            ("Topic-\nbalanced", "seeds 5–9", lambda m: D.gaps(m, "cb_bal", range(5, 10))),
            ("Junk pool", "seeds 0–4", lambda m: D.gaps(m, "main_old", range(5), pool="junk20", ref=jr))]
    fig, axes = S.figure(S.COL_W, 2.3, ncols=3, sharey=True)
    rows = []
    for k, (ax, (title, seeds, fn)) in enumerate(zip(axes, cols)):
        for x, m, color, filled in ((0, "t-learn", S.TLEARN, True), (1, "rand-short", S.GRAY_DARK, False)):
            g = fn(m)
            assert len(g) == 5, (title, m)
            rows += [{"panel": title.replace("\n", ""), "method": m, "seed": sd, "gap": v} for sd, v in g.items()]
            S.seed_dots(ax, x, g * MILLI, color, filled, width=0.3, jitter=0.15)
        ax.set_xticks([])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(title, fontsize=S.LABEL_PT)
        ax.set_xlabel(seeds, fontsize=S.FONT_PT, color=S.GRAY_DARK)
        S.rand_line(ax, "h", text="random", label=(k == 2))
        V.milli(ax)
        if k:
            ax.tick_params(axis="y", labelleft=False)
    axes[0].set_ylabel(gap_label())
    pd.DataFrame(rows).to_csv(f"{DATA}/fig3_tlearn_vs_short.csv", index=False)
    handles = [Line2D([], [], marker="o", ls="none", ms=S.MS + 0.4, mfc=S.TLEARN, mec=S.TLEARN, label="T-LEARN"),
               Line2D([], [], marker="o", ls="none", ms=S.MS + 0.4, mfc="white", mec=S.GRAY_DARK, mew=0.8,
                      label="Short random (post hoc)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, handletextpad=0.2, columnspacing=1.2)
    return S.save_paper(fig, "fig3_tlearn_vs_short", FIG)


# ------------------------------------------------------------------------------------------ Figure 4
QUARTERS = ["<93", "93-250", "250-514", ">514"]


def fig4(D):
    fig, (a, b) = S.figure(S.COL_W, 2.4, ncols=2, gridspec_kw={"width_ratios": [1, 1.45]})
    rows = []
    for x, m in enumerate(["rand-short", "short-n", "rand-steps"]):
        g = D.gaps(m, "main_fresh", range(5, 10))
        assert len(g) == 5, m
        rows += [{"method": m, "seed": s, "gap": v} for s, v in g.items()]
        S.seed_dots(a, x, g * MILLI, S.GRAY_DARK, False, width=0.28, jitter=0.12)
    pd.DataFrame(rows).to_csv(f"{DATA}/fig4a_short_controls.csv", index=False)
    a.set_xticks([0, 1, 2], ["Short random", "SHORT-N", "RAND-STEPS"], rotation=35, ha="right",
                 rotation_mode="anchor")
    a.set_xlim(-0.55, 2.55)
    S.rand_line(a, "h", label=False)
    a.annotate("random", (0, 0), xycoords=("axes fraction", "data"), xytext=(2, -2), textcoords="offset points",
               ha="left", va="top", color=S.GRAY_MID, fontsize=S.FONT_PT)
    a.set_ylabel(gap_label())
    a.set_title("(a) Main test", loc="left", fontsize=S.LABEL_PT)
    q = pd.read_csv("results/followups/gap_by_test_length.csv")
    q = q[q.method.isin(["T-LEARN", "RAND-short"])]
    q.to_csv(f"{DATA}/fig4b_by_test_length.csv", index=False)
    for off, m, color, in ((-0.17, "T-LEARN", S.TLEARN), (0.17, "RAND-short", S.GRAY_DARK)):
        for xi, qq in enumerate(QUARTERS):
            v = q[(q.method == m) & (q.reply_len_quarter == qq)].gap.to_numpy()
            assert len(v) == 5, (m, qq)
            S.seed_dots(b, xi + off, v * MILLI, color, False, width=0.13)
    b.set_xticks(range(4), ["<93", "93–\n250", "250–\n514", ">514"])
    b.set_xlim(-0.5, 3.5)
    b.set_xlabel("Test reply length (tokens)", fontsize=S.FONT_PT)
    S.rand_line(b, "h", label=False)
    b.set_title("(b) By test reply length", loc="left", fontsize=S.LABEL_PT)
    from matplotlib.lines import Line2D

    b.legend(handles=[Line2D([], [], marker="o", ls="none", ms=S.MS, mfc="white", mec=S.TLEARN, mew=0.8, label="T-LEARN"),
                      Line2D([], [], marker="o", ls="none", ms=S.MS, mfc="white", mec=S.GRAY_DARK, mew=0.8,
                             label="Short random")], loc="lower right", handletextpad=0.1, borderaxespad=0.2)
    for ax in (a, b):
        ax.tick_params(axis="x", length=0)
        V.milli(ax)
    return S.save_paper(fig, "appH_short_gain", FIG)


# ------------------------------------------------------------------------------------------ Table 1
def table1():
    t = pd.read_csv(T1).set_index("method")
    rand_cb = pd.read_csv("results/followups/per_run.csv")
    rand_cb = rand_cb[(rand_cb.exp == "exp1a") & (rand_cb.method == "rand") & (rand_cb.pool == "main")]
    assert len(rand_cb) == t.loc["rand", "n"]
    L = ["% Generated by scripts/paper_figs.py from results/tables/table1_v2.csv; do not edit by hand.",
         "\\fontsize{8}{9.6}\\selectfont",
         "\\begin{tabular}{@{}l@{\\hspace{2pt}}r@{\\hspace{4pt}}r@{\\hspace{5pt}}r@{\\hspace{3pt}}l@{\\hspace{5pt}}"
         "r@{\\hspace{3pt}}l@{\\hspace{6pt}}r@{}}",
         "\\toprule",
         " & & & \\multicolumn{2}{c}{Main test} & \\multicolumn{2}{c}{Topic-bal.} & Equiv. \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Method & $n$ & Meas. & $\\Delta$ & $k/n$ & $\\Delta$ & $k/n$ & data \\\\",
         "\\midrule",
         f"RAND (ref.) & {int(t.loc['rand', 'n'])} & 0\\% & {t.loc['rand', 'loss']:.4f} & & "
         f"{rand_cb.cb_old.mean():.4f} & & 1.00$\\times$ \\\\"]
    for gname, ms in GROUPS:
        L += ["\\midrule", f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{gname}}}}} \\\\"]
        for m in ms:
            r = t.loc[m]
            n = int(r.n)
            eq = f"{r.equiv:.2f}$\\times$" + ("$^\\S$" if m == "short-n" else "")
            L.append(f"{tex_label(m)} & {n} & {r.overhead * 100:.0f}\\% & {tsg(r.gap)} & {int(r.k)}/{n} & "
                     f"{tsg(r.cb_gap)} & {int(r.cb_k)}/{n} & {eq} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    f = t.loc["full"]
    note = (f"\\par\\smallskip\\footnotesize RAND row: its own losses (10 seeds). FULL (whole pool, 5$\\times$ compute, "
            f"seed 0): {tsg(f.gap)} main, {tsg(f.cb_gap)} topic-balanced. $^\\S$SHORT-N stops at RAND's example count, "
            f"below the budget. Meas.\\ = share of the budget spent measuring.")
    L.append(note)
    return write(f"{TAB}/table1.tex", L)


# ------------------------------------------------------------------------------------------ §4.4 comparison table
def short_table(D):
    """Short random vs random and vs T-LEARN on the three tests (the draft's wording; numbers from the runs)."""
    jr, jt = D.runs("rand", "junk20"), D.runs("t-learn", "junk20")
    tl = D.runs("t-learn")
    out = []
    for test, col, seeds, pool in (("Main", "main_fresh", range(5, 10), "main"),
                                   ("Topic-balanced", "cb_bal", range(5, 10), "main"),
                                   ("Junk pool", "main_old", range(5), "junk20")):
        vr = D.gaps("rand-short", col, seeds, pool=pool, ref=jr if pool == "junk20" else None)
        vt = D.gaps("rand-short", col, seeds, pool=pool, ref=jt if pool == "junk20" else tl)
        assert len(vr) == len(vt) == 5
        out.append({"test": test, "vs_rand": vr.mean(), "vs_rand_k": int((vr < 0).sum()),
                    "vs_tlearn": vt.mean(), "vs_tlearn_k": int((vt < 0).sum()), "n": 5})
    d = pd.DataFrame(out)
    d.to_csv(f"{DATA}/short_random_vs.csv", index=False)

    def word(v, k, n):
        if abs(v) < 0.0005 and 0 < k < n:  # v3: "tied (+0.0001; T-LEARN better on 3/5)"
            return f"tied ({tsg(v)}; T-LEARN better on {n - k}/{n})"
        if v < 0:
            return f"better by {abs(v):.4f} ({k}/{n})"
        return f"worse by {v:.4f} ({n - k}/{n})"

    L = ["% Generated by scripts/paper_figs.py (new test sets, seeds 5-9; junk pool: clean held-out test, seeds 0-4).",
         "\\begin{tabular}{@{}l@{\\hspace{4pt}}p{0.95in}@{\\hspace{4pt}}p{0.95in}@{}}", "\\toprule",
         "Test & \\begin{tabular}[b]{@{}l@{}}Short random\\\\vs.\\ random\\end{tabular} & "
         "\\begin{tabular}[b]{@{}l@{}}Short random\\\\vs.\\ T-LEARN\\end{tabular} \\\\", "\\midrule"]
    for _, r in d.iterrows():
        vt = word(r.vs_tlearn, r.vs_tlearn_k, r.n)
        L.append(f"{r.test} & {word(r.vs_rand, r.vs_rand_k, r.n)} & {vt} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return write(f"{TAB}/short_random_vs.tex", L)


# ------------------------------------------------------------------------------------------ Appendix A: cost per token
def table_costs():
    with open("runs/" + sorted(d for d in os.listdir("runs") if "_exp1a_rand_s0" in d)[0] + "/config.yaml") as f:
        n1 = int(yaml.safe_load(f)["resolved"]["matmul_params"])
    oc = pd.read_csv("results/one_time_costs.csv")
    t7 = oc[oc["item"] == "probe_loss_teacher"].iloc[-1]
    j7 = oc[oc["item"] == "cluster_descriptions"].iloc[-1]
    n7, nj = t7.flops / (2 * t7.tokens), j7.flops / (2 * j7.tokens)
    g = lambda x: f"{x / 1e9:.1f}"  # noqa: E731
    rows = [("Training (every method)", "learner", "forward + LoRA backward", f"4N = {g(4 * n1)}", "yes"),
            ("Loss probes (LP, GOLD-ref, HIGH-LOSS, T-EXCESS, T-LLM)", "learner", "forward", f"2N = {g(2 * n1)}", "yes"),
            ("Weight-change probes (WC, T-LEARN, WC-ONCE)", "learner", "forward + backward", f"4N = {g(4 * n1)}", "yes"),
            ("Solve rates (LP-solve, GOLD-solve)", "learner", "generation", f"2N = {g(2 * n1)}", "yes"),
            ("T-LEARN, PRETRAIN-T predictions", "ridge (CPU)", "--", "about 0", "yes"),
            ("T-EXCESS reference losses", "OLMo-2-1124-7B-SFT", "forward, once", f"2N = {g(2 * n7)}", "no (one-time)"),
            ("T-LLM judge calls", "Olmo-3-7B-Instruct", "generation", f"2N = {g(2 * nj)}", "yes"),
            ("Topic descriptions for the judge", "Olmo-3-7B-Instruct", "generation, once", f"2N = {g(2 * nj)}", "no (one-time)")]
    L = ["% Generated by scripts/paper_figs.py: N from the runs' resolved config (learner, LoRA included) and",
         "% results/one_time_costs.csv (7B models: FLOPs / (2 x tokens)). Matmul weights only (input embedding excluded).",
         "\\small", "\\begin{tabular}{@{}p{2.2in}llrl@{}}", "\\toprule",
         "Work & Model & Passes & GFLOPs per token & Charged \\\\", "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}",
          f"\\par\\smallskip\\footnotesize N = parameters used in matrix multiplications per token: learner "
          f"{n1:,} (OLMo-2-0425-1B with LoRA r = 64); 7B models {n7 / 1e9:.2f}B and {nj / 1e9:.2f}B."]
    return write(f"{TAB}/appA_cost_per_token.tex", L)


# ------------------------------------------------------------------------------------------ Appendix B: methods
METHOD_DEF = {  # rule in words; probes per topic; when it measures (PLAN 4-7, the code, decisions 29.8, 41-42)
    "rand": ("Random examples in the pool's natural mix.", "--", "never"),
    "unif": ("Every topic equally often; random examples within it.", "--", "never"),
    "high-loss": ("Topics with the highest probe loss first.", "8", "rounds 1--7"),
    "mid-ppl": ("A fixed subset: examples in the middle band of base-model loss, in random order.", "--", "once, before training (not charged)"),
    "static-e2h": ("Weight slides from the easiest to the hardest topics (base-model probe loss) as training goes.", "--", "never (round-0 losses)"),
    "lp-rel": ("Relative drop in probe loss since the last round.", "8", "rounds 1--7"),
    "lp-abs": ("Size of the change in probe loss since the last round, either direction.", "8", "rounds 1--7"),
    "gold-ref": ("How far the probe loss has moved from the base model's toward AI2-SFT's (0 to 1); highest halfway.", "8", "rounds 1--7"),
    "wc-count": ("Number of LoRA A weights whose Adam step on the probe gradient would exceed 1/256 of the weight.", "4 of the 8", "rounds 1--7"),
    "wc-adam": ("Size of the Adam step on the probe gradient.", "4 of the 8", "rounds 1--7"),
    "lp-solve": ("Change in solve rate since the last round (LP-rel elsewhere).", "16 (9 topics)", "rounds 1--7"),
    "gold-solve": ("s(1 - s) for solve rate s, highest at 50\\% solved (GOLD-ref elsewhere).", "16 (9 topics)", "rounds 1--7"),
    "t-learn": ("Ridge regression predicts each topic's WC-Count; measures every topic in round 1, then 9 of 34 per round (5 top, 4 random).", "4 of the 8", "rounds 1--7 (some topics)"),
    "t-excess": ("Learner's probe loss minus OLMo-2-1124-7B-SFT's, floored at 0.", "8", "rounds 1--7"),
    "t-llm": ("Olmo 3 7B Instruct (4-bit) picks 8 of a 24-topic shortlist from descriptions and the learner's probe losses.", "8", "rounds 1--7 (+ judge)"),
    "t-llm-blind": ("The same judge, a random shortlist, descriptions only.", "--", "judge only"),
    "t-llm-shuffled": ("T-LLM with the shortlist in random order.", "8", "rounds 1--7 (+ judge)"),
    "wc-once": ("WC-Count measured once, in round 1, for every topic; that ranking kept for the rest of the run.", "4 of the 8", "round 1 only"),
    "pretrain-t": ("T-LEARN's ridge regression, fitted beforehand on the WC-Count scores logged in the five Exp~1a WC-Count runs (main pool, seeds 0--4; rounds 1--7, every topic), from inputs that cost nothing: the topic's 32-number embedding summary, budget used and share of examples left. Run on seeds 5--9.", "--", "never"),
    "rand-short": ("Random examples drawn with probability proportional to $e^{-\\lambda\\,\\mathrm{length}}$, $\\lambda$ matched to T-LEARN's mean length.", "--", "never"),
    "short-n": ("Short random, stopped at RAND's example count (below the budget).", "--", "never"),
    "rand-steps": ("RAND with batches of 57--58 examples, so its step count matches short random's.", "--", "never"),
    "full": ("One pass over the whole pool (5$\\times$ the budget).", "--", "never"),
}


def table_methods():
    t = pd.read_csv(T1).set_index("method")
    order = ["rand"] + [m for _, ms in GROUPS for m in ms] + ["full"]
    L = ["% Generated by scripts/paper_figs.py: rules from PLAN 4-7 and the code; measuring cost = mean share of",
         "% the budget F not spent on training (results/tables/table1_v2.csv). Probes per topic are probe examples.",
         "\\small", "\\begin{tabular}{@{}lp{3.3in}p{0.7in}p{0.95in}r@{}}", "\\toprule",
         "Method & Score or rule, in words & Probes per topic & Measured & Cost \\\\", "\\midrule"]
    for m in order:
        rule, probes, when = METHOD_DEF[m]
        L.append(f"{tex_label(m)} & {rule} & {probes} & {when} & {t.loc[m, 'overhead'] * 100:.1f}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return write(f"{TAB}/appB_methods.tex", L)


# ------------------------------------------------------------------------------------------ Appendix C: seeds
def table_seeds(D):
    df = D.df
    keep = {("main", "exp1a"): "Main pool", ("main", "exp1b"): "Main pool", ("main", "exp3"): "Main pool",
            ("main", "fu-main"): "Main pool", ("main", "fu-shortn"): "Main pool", ("main", "fu-steps"): "Main pool",
            ("main", "full"): "Main pool", ("main", "fu-half"): "Main pool", ("junk20", "junk20"): "Junk pool",
            ("junk20", "fu-junk20"): "Junk pool"}
    rows = []
    for (pool, exp, m), g in df.groupby(["pool", "exp", "method"]):
        if (pool, exp) not in keep:
            continue
        s = sorted(g.seed)
        seeds = f"{s[0]}--{s[-1]}" if s == list(range(s[0], s[-1] + 1)) and len(s) > 1 else ", ".join(map(str, s))
        name = "RAND at 0.5F" if m == "rand-half" else tex_label(m)
        fresh = g.main_fresh.notna().sum()
        rows.append((keep[(pool, exp)], name, seeds, f"{fresh}" if fresh else "--"))
    order = {"Main pool": 0, "Junk pool": 1}
    rows.sort(key=lambda r: (order[r[0]], r[1]))
    L = ["% Generated by scripts/paper_figs.py from results/followups/per_run.csv (finished runs only).",
         "\\fontsize{8}{9.6}\\selectfont", "\\begin{tabular}{@{}llll@{}}", "\\toprule",
         "Pool & Method & Seeds & On new sets \\\\", "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}"]
    return write(f"{TAB}/appC_seeds.tex", L)


# ------------------------------------------------------------------------------------------ Appendix G: benchmarks
BENCH = [("gsm8k_test", "GSM8K"), ("genmath", "Gen. math"), ("ifeval", "IFEval"), ("kodcode_heldout", "KodCode")]
FINAL = [("math500", "MATH-500"), ("humanevalplus", "HE+"), ("mbppplus", "MBPP+")]


def bench_runs(D):
    rows = []
    for _, r in D.df[D.df.pool == "main"].iterrows():
        with open(os.path.join(r.dir, "summary.json")) as f:
            ge = json.load(f)["generation_evals"]
        rows.append({"exp": r.exp, "method": r.method, "seed": r.seed, **{k: 100 * float(ge[k]) for k, _ in BENCH}})
    return pd.DataFrame(rows)


def table_bench(D):
    b = bench_runs(D)
    b.to_csv(f"{DATA}/benchmarks_per_run.csv", index=False)
    fin = {}
    for f_ in os.listdir("results/evals"):
        if f_.endswith("__finalists__vllm.json"):
            with open(f"results/evals/{f_}") as fh:
                sc = json.load(fh)["scores"]
            key = f_.replace("__finalists__vllm.json", "")
            fin[key] = {k: 100 * sc[k]["score"] for k, _ in FINAL}
    ref = {}
    for key, nm in (("allenai__OLMo-2-0425-1B", "Base model"), ("allenai__OLMo-2-0425-1B-SFT", "AI2-SFT")):
        with open(f"results/evals/{key}__every_run__vllm.json") as fh:
            sc = json.load(fh)["scores"]
        ref[nm] = {**{k: 100 * float(sc[k]["score"] if isinstance(sc[k], dict) else sc[k]) for k, _ in BENCH}, **fin[key]}

    def runs_of(m):
        if m == "full":
            return b[b.exp == "full"]
        e = "exp1a" if m == "rand" else V.EXP[m]
        return b[(b.exp == e) & (b.method == m)]

    def fin_of(m):
        v = [x for k, x in fin.items() if k.split("_", 2)[-1].rsplit("_s", 1)[0] == m and "_exp1a_" in k]
        return {k: np.mean([x[k] for x in v]) for k, _ in FINAL} if v else None

    order = ["rand", "full"] + [m for _, ms in GROUPS for m in ms]
    L = ["% Generated by scripts/paper_figs.py: every-run benchmarks from each run's summary.json (all seeds);",
         "% finalist benchmarks (MATH-500, HumanEval+, MBPP+) from results/evals/*finalists* (seeds 0-2, Exp 1a finalists).",
         "\\scriptsize", "\\begin{tabular}{@{}lr" + "r" * (len(BENCH) + len(FINAL)) + "@{}}", "\\toprule",
         "Method & $n$ & " + " & ".join(n for _, n in BENCH) + " & " + " & ".join(f"{n}$^\\ddagger$" for _, n in FINAL) + " \\\\",
         "\\midrule"]
    for nm, v in ref.items():
        L.append(f"{nm} & -- & " + " & ".join(f"{v[k]:.1f}" for k, _ in BENCH + FINAL) + " \\\\")
    L.append("\\midrule")
    paired = []
    R = runs_of("rand").set_index("seed")
    for m in order:
        g = runs_of(m)
        cells = [f"{g[k].mean():.1f} $\\pm$ {g[k].std(ddof=1):.1f}" if len(g) > 1 else f"{g[k].mean():.1f}" for k, _ in BENCH]
        fv = fin_of(m)
        cells += [f"{fv[k]:.1f}" if fv else "--" for k, _ in FINAL]
        L.append(f"{tex_label(m)} & {len(g)} & " + " & ".join(cells) + " \\\\")
        if m not in ("rand", "full"):
            gs = g.set_index("seed")
            s = [x for x in gs.index if x in R.index]
            rec = {"method": m, "n": len(s)}
            for k, _ in BENCH:
                d = gs.loc[s, k] - R.loc[s, k]
                rec[k], rec[k + "_k"] = d.mean(), int((d > 0).sum())
                rec[k + "_lower"] = int((d < 0).sum())  # strictly lower (ties count as neither)
            paired.append(rec)
        if m == "full":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    p1 = write(f"{TAB}/appG_bench.tex", L)
    P = pd.DataFrame(paired)
    P.to_csv(f"{DATA}/benchmarks_vs_rand.csv", index=False)
    # differences that held on every seed (strict: higher on all, or lower on all), for the Limitations sentence
    held = [{"method": r.method, "benchmark": k, "diff": r[k], "n": int(r.n),
             "direction": "higher" if r[k + "_k"] == r.n else "lower"}
            for _, r in P.iterrows() for k, _ in BENCH if r[k + "_k"] == r.n or r[k + "_lower"] == r.n]
    H = pd.DataFrame(held)
    H.to_csv(f"{DATA}/benchmarks_every_seed.csv", index=False)
    print("benchmark differences on every seed:", H.direction.value_counts().to_dict(),
          "lower by benchmark:", H[H.direction == "lower"].benchmark.value_counts().to_dict())
    L = ["% Generated by scripts/paper_figs.py: method minus RAND on the same seed, all seeds of each method;",
         "% (k/n) = seeds on which the method scores higher than RAND.",
         "\\small", "\\begin{tabular}{@{}lr" + "r" * len(BENCH) + "@{}}", "\\toprule",
         "Method & $n$ & " + " & ".join(n for _, n in BENCH) + " \\\\", "\\midrule"]
    for _, r in P.iterrows():
        L.append(f"{tex_label(r.method)} & {int(r.n)} & " + " & ".join(
            f"${r[k]:+.1f}$ ({int(r[k + '_k'])}/{int(r.n)})" for k, _ in BENCH) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return [p1, write(f"{TAB}/appG_bench_vs_rand.tex", L)]


# ------------------------------------------------------------------------------------------ Appendix H
def table_length(D):
    rows = []
    for m in ["rand", "rand-short", "short-n", "rand-steps"]:
        r = (D.rand if m == "rand" else D.runs(m)).loc[list(range(5, 10))]
        rec = {"method": m, "tokens": r.mean_tokens.mean(), "examples": r.examples.mean(), "steps": r.steps.mean()}
        for col in ("main_fresh", "cb_bal"):
            if m == "rand":
                rec[col], rec[col + "_k"] = 0.0, None
            else:
                g = D.gaps(m, col, range(5, 10))
                assert len(g) == 5
                rec[col], rec[col + "_k"] = g.mean(), int((g < 0).sum())
        rows.append(rec)
    d = pd.DataFrame(rows)
    d.to_csv(f"{DATA}/appH_length_controls.csv", index=False)
    L = ["% Generated by scripts/paper_figs.py: seeds 5-9; losses on the new test sets, minus RAND on the same seed.",
         "\\small", "\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
         "Method & Tokens per example & Examples & Steps & Main $\\Delta$ ($k/5$) & Topic-bal.\\ $\\Delta$ ($k/5$) \\\\",
         "\\midrule"]
    for _, r in d.iterrows():
        cell = (lambda c: "0 (ref.)" if r.method == "rand" else f"{tsg(r[c])} ({int(r[c + '_k'])}/5)")
        L.append(f"{tex_label(r.method)} & {r.tokens:.1f} & {r.examples:,.0f} & {r.steps:.1f} & {cell('main_fresh')} & "
                 f"{cell('cb_bal')} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    return write(f"{TAB}/appH_length_controls.tex", L)


def fig_e2():
    rows = []
    for seed in (0, 1):
        with open(f"results/followups/e2_wc_length_s{seed}.json") as f:
            d = json.load(f)
        for c in d["clusters"]:
            if c["cluster"] < 32 and c["wc_64"] is not None and c["wc_256"] is not None:
                rows.append({"seed": seed, "cluster": c["cluster"], "wc_64": c["wc_64"], "wc_256": c["wc_256"]})
    d = pd.DataFrame(rows)
    d.to_csv(f"{DATA}/appH_e2_cut.csv", index=False)
    fig, ax = S.figure(S.COL_W, 2.7)
    for seed, mk in ((0, "o"), (1, "s")):
        x = d[d.seed == seed]
        ax.plot(x.wc_256, x.wc_64, mk, ms=S.MS, mfc="white", mec=S.GRAY_DARK, mew=0.8, ls="none",
                label=f"seed {seed}: {int((x.wc_64 > x.wc_256).sum())} of {len(x)} topics above the line")
    lo, hi = min(d.wc_64.min(), d.wc_256.min()), max(d.wc_64.max(), d.wc_256.max())
    pad = 0.04 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=S.GRAY_MID, lw=0.9, ls=(0, (5, 3)), zorder=0)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel("WC-Count, replies cut to 256 tokens")
    ax.set_ylabel("WC-Count, replies cut to 64 tokens")
    ax.legend(loc="lower right", handletextpad=0.2)
    return S.save_paper(fig, "appH_e2_cut", FIG)


def _shares(dirs, nc, bins=None):
    """Share of trained examples per cluster; with bins, per eighth of the charged budget (metrics' progress)."""
    out = []
    for d in dirs:
        prog = {m["step"]: m["progress"] for m in _jsonl(os.path.join(d, "metrics.jsonl")) if "progress" in m}
        cnt = np.zeros((bins or 1, nc))
        for s in _jsonl(os.path.join(d, "selection.jsonl")):
            b = min(int(prog[s["step"]] * bins), bins - 1) if bins else 0
            cnt[b] += np.bincount(s["clusters"], minlength=nc)[:nc]
        out.append(cnt / cnt.sum(axis=1, keepdims=True))
    return np.array(out)


def fig_junk_share(D):
    j = D.df[D.df.pool == "junk20"]
    runs = {"RAND": j[(j.exp == "junk20") & (j.method == "rand") & j.seed.isin(range(5))].dir,
            "T-LEARN": j[(j.exp == "junk20") & (j.method == "t-learn") & j.seed.isin(range(5))].dir,
            "Short random": j[(j.exp == "fu-junk20") & (j.method == "rand-short") & j.seed.isin(range(5))].dir}
    with open("data/pools/junk20/manifest.json") as f:
        kind = json.load(f)["cluster_ids"]["junk_kind"]
    rt = [int(c) for c, k in kind.items() if k == "noise"]
    mm = [int(c) for c, k in kind.items() if k == "mismatch"]
    rows = []
    sh = {}
    for name, dirs in runs.items():
        assert len(dirs) == 5, name
        s = _shares(list(dirs), 37, bins=8)
        sh[name] = (s[:, :, rt].sum(-1), s[:, :, mm].sum(-1))
        for b in range(8):
            rows.append({"method": name, "eighth": b + 1, "random_token": sh[name][0][:, b].mean(),
                         "mismatched": sh[name][1][:, b].mean()})
    pd.DataFrame(rows).to_csv(f"{DATA}/appH_junk_share.csv", index=False)
    fig, axes = S.figure(S.COL_W, 2.2, ncols=2, sharey=True)
    x = np.arange(1, 9)
    style = {"RAND": (S.GRAY_MID, (0, (5, 3))), "Short random": (S.GRAY_DARK, "-"), "T-LEARN": (S.TLEARN, "-")}
    for ax, k, title in ((axes[0], 0, "Random-token replies"), (axes[1], 1, "Mismatched replies")):
        for name in ("RAND", "Short random", "T-LEARN"):
            c, ls = style[name]
            ax.plot(x, 100 * sh[name][k].mean(0), color=c, ls=ls, lw=1.1, label=name, marker="o", ms=2.2)
        ax.set_title(title, loc="left", fontsize=S.LABEL_PT)
        ax.set_xticks([1, 4, 8])
        ax.set_xlabel("Eighth of training")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Share of training (%)")
    axes[1].tick_params(axis="y", labelleft=False)
    axes[0].legend(loc="center right", handlelength=1.6, borderaxespad=0.1)
    return S.save_paper(fig, "appH_junk_share", FIG)


def fig_topic_share(D):
    m = D.main
    r_dirs = m[(m.exp == "exp1a") & (m.method == "rand")].dir
    t_dirs = m[(m.exp == "exp3") & (m.method == "t-learn")].dir
    assert len(r_dirs) == len(t_dirs) == 10
    r, t = _shares(list(r_dirs), 34)[:, 0].mean(0), _shares(list(t_dirs), 34)[:, 0].mean(0)
    d = pd.DataFrame({"cluster": range(34), "rand": r, "t_learn": t, "ratio": t / r})
    d.to_csv(f"{DATA}/appH_topic_share.csv", index=False)
    fig, ax = S.figure(S.COL_W, 2.8)
    real = d[d.cluster < 32]
    ax.plot(100 * real.rand, 100 * real.t_learn, "o", ms=S.MS, mfc=S.TLEARN, mec=S.TLEARN, ls="none")
    pl = d[d.cluster >= 32]
    ax.plot(100 * pl.rand, 100 * pl.t_learn, "o", ms=S.MS, mfc="white", mec=S.TLEARN, mew=0.8, ls="none")
    for _, rr in pl.iterrows():
        noise = rr.cluster == 32
        ax.annotate("NOISE" if noise else "REPEAT", (100 * rr.rand, 100 * rr.t_learn),
                    xytext=(-28, -22) if noise else (14, -26), textcoords="offset points", fontsize=S.FONT_PT,
                    ha="center", va="top", color=S.GRAY_DARK,
                    arrowprops={"arrowstyle": "-", "color": S.GRAY_MID, "lw": 0.6, "shrinkA": 1, "shrinkB": 3})
    for _, rr in d[(d.ratio >= 1.5) & (d.cluster < 32)].iterrows():
        ax.annotate(f"{int(rr.cluster)}", (100 * rr.rand, 100 * rr.t_learn), xytext=(3, 2), textcoords="offset points",
                    fontsize=S.FONT_PT, color=S.GRAY_DARK)
    hi = 100 * max(d.rand.max(), d.t_learn.max()) * 1.08
    ax.plot([0, hi], [0, hi], color=S.GRAY_MID, lw=0.9, ls=(0, (5, 3)), zorder=0)
    ax.text(hi * 0.83, hi * 0.83 - 0.12, "same as random", ha="center", va="top", fontsize=S.FONT_PT,
            color=S.GRAY_MID, rotation=45, rotation_mode="anchor", transform_rotates_text=True)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Share of training under RAND (%)")
    ax.set_ylabel("Share of training under T-LEARN (%)")
    return S.save_paper(fig, "appH_topic_share", FIG)


# ------------------------------------------------------------------------------------------ §4.4: small third
def small_third():
    """T-LEARN's topic-balanced gain from the smallest third of topics (the 11 real topics with the smallest pool
    share; overnight report C), on the new balanced set, seeds 5-9 (the original set, seeds 0-4, gave 71%:
    results/overnight/small_clusters.md). Per-topic gaps / 32 add up to the topic-balanced gap."""
    pool = pd.read_parquet("data/pools/main/pool.parquet", columns=["kind", "cluster"])
    share = pool[pool.kind == "real"].groupby("cluster").size()
    small = list(share.sort_values(kind="stable").index[:11])
    rows = []
    for setname, seeds in (("fresh_balanced", range(5, 10)),):
        tot, sm = [], []
        for sd in seeds:
            with open(f"results/followups/scores/exp3_t-learn_s{sd}.json") as f:
                a = json.load(f)["sets"][setname]["per_cluster"]
            with open(f"results/followups/scores/exp1a_rand_s{sd}.json") as f:
                b = json.load(f)["sets"][setname]["per_cluster"]
            g = np.array([a[str(c)] - b[str(c)] for c in range(32)]) / 32
            tot.append(g.sum())
            sm.append(g[small].sum())
        rows.append({"set": setname, "seeds": f"{min(seeds)}-{max(seeds)}", "gap": np.mean(tot),
                     "from_small_third": np.mean(sm), "share": np.mean(sm) / np.mean(tot)})
    pd.DataFrame(rows).to_csv(f"{DATA}/small_third_share.csv", index=False)
    return f"{DATA}/small_third_share.csv"


# ------------------------------------------------------------------------------------------ Part 1 handoff
def part1_handoff():
    """The Part 1 material removed from the paper, for the teammate who combines the papers (gitignored)."""
    import shutil

    out = "exports/part1_handoff"
    if os.path.isdir(out):
        shutil.rmtree(out)
    files = {"figures/paper/F3_order.pdf": "F3_order.pdf (panel b = Part 1 J1)",
             "figures/paper/F3_order_wide.pdf": "F3_order_wide.pdf (panel b = Part 1 J1)",
             "figures/paper/A8_m8_per_domain.pdf": "A8_m8_per_domain.pdf (M8 J1 per-domain validation loss)",
             "figures/paper_v2/P2_what_vs_when.pdf": "P2_what_vs_when.pdf (panel a = Part 1 J1)",
             "figures/paper_v2/P2_what_vs_when.png": "P2_what_vs_when.png (preview)",
             "results/tables/appendix/A8_m8_gate.tex": "A8_m8_gate.tex (J1(a) replication gate)",
             "results/tables/appendix/A8_m8_j1.tex": "A8_m8_j1.tex (J1: which domains vs which order)",
             "results/tables/appendix/A8_m8_j2_cost.tex": "A8_m8_j2_cost.tex (J2: the noise cost)",
             "results/followups/fig_s2_j1_data.csv": "fig_s2_j1_data.csv (data behind P2(a))"}
    os.makedirs(out)
    for src in files:
        shutil.copy2(src, os.path.join(out, os.path.basename(src)))
    for f_ in os.listdir("results/joint"):
        p = os.path.join("results/joint", f_)
        if os.path.isfile(p):
            os.makedirs(f"{out}/results_joint", exist_ok=True)
            shutil.copy2(p, f"{out}/results_joint/{f_}")
    L = ["# Part 1 material removed from the Part 2 paper (Dec 9)", "",
         "Copied by scripts/paper_figs.py for the teammate who combines the papers. Not committed (exports/ is gitignored).",
         "Sources: figures/paper/, figures/paper_v2/, results/tables/appendix/, results/joint/ (M8 joint experiments,",
         "docs/reports/M8.md). The skeleton's draft captions for these are in git history (paper/main.tex at ce75f8a).", ""]
    L += [f"- {v}" for v in files.values()] + ["- results_joint/: every file in results/joint/ (M8 tables and CSVs)"]
    write(f"{out}/README.md", L)
    return out


def main():
    for d in (FIG, TAB, DATA):
        os.makedirs(d, exist_ok=True)
    D = V.Data()
    S.setup("paper")
    out = []
    for fn in (fig1, fig_a_bars, fig2, fig3, fig4):
        S.setup("paper")
        out += fn(D)
    out += [table1(), short_table(D), table_costs(), table_methods(), table_seeds(D)]
    out += table_bench(D)
    out += [table_length(D)]
    for fn in (fig_e2,):
        S.setup("paper")
        out += fn()
    for fn in (fig_junk_share, fig_topic_share):
        S.setup("paper")
        out += fn(D)
    out.append(small_third())
    out.append(part1_handoff())
    for p in out:
        print(p)


if __name__ == "__main__":
    main()
