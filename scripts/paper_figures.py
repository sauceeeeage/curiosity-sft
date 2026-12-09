"""Final paper figures and Table 1 (M12; STATUS decisions 36.6 and 37; plan docs/proposals/m12_paper.md).

Every figure is saved at its exact AAAI size (full width 7.0 in, column width 3.3 in; no tight
bounding box, so the size on disk is the size on the page) with 8-9 pt text, as vector PDF + PNG,
in figures/paper/ (the numbers behind them in results/paper/). A size check at the end reads each PDF's page box. Method colors and line styles
are the project's fixed ones (curiosity.analysis.style). Reads runs/ and results/ only.

- F1 (full width): Exp 1a, target loss minus RAND over compute, and at the end of the run per seed,
  with FULL (5x the data, one seed) marked as the scale reference.
- F2 (full width): each cluster's share of training over time, NOISE and REPEAT highlighted, for
  RAND, LP-rel, GOLD-ref and WC-Count, plus the difficulty of the chosen data.
- F3 (column width): (a) SFT order: final target loss minus the selector's own order, per seed
  (WC-Count's Exp 2 arms and follow-ups, LP-abs's shuffle), on a split axis with the means printed;
  (b) Part 1 (M8 J1): pg's gap to the natural mix split into which domains and which order.
- F3-wide (full width, decision 38.2): the same two panels side by side, 1.8 in tall.
- F1-alt (column width, decision 38.4): every Part 2 method (Exp 1a, Exp 1b, Exp 3 teachers) minus RAND,
  one dot per seed, grouped; FULL noted as off-scale.
- F4 (column width): Exp 3 teachers minus RAND at equal charged FLOPs, per seed.
- A-F4b (appendix, column width): the same at equal GPU time.
- Table 1: results/tables/table1.tex (booktabs, column width) and results/tables/table1.csv.
- Appendix figures from scripts/make_figures.py, copied under their appendix names (A1, A2, A6, A8, A9);
  run `scripts/make_figures.py --exp <e>` for exp1a, exp1b, exp2, m5 and joint first.

Usage: uv run python scripts/paper_figures.py
"""

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import make_figures as mf  # noqa: E402  (shared helpers: round curves, cluster shares, difficulty)

from curiosity.analysis import style  # noqa: E402
from curiosity.analysis.load import cluster_ids, finished_runs  # noqa: E402
from curiosity.analysis.tables import run_rows  # noqa: E402

OUT = "figures/paper"
DATA = "results/paper"  # the numbers behind each figure
SEEDS = [0, 1, 2]
SIZES = {}  # name -> intended (width, height) in inches, checked against the saved PDFs
EXP1A_ORDER = ["unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "wc-adam", "wc-count", "gold-ref"]


def setup():
    style.setup()
    style.plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                               "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})


def save(fig, name, w, h):
    os.makedirs(OUT, exist_ok=True)
    SIZES[name] = (w, h)
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, metadata=style.meta(p))  # exact figure size: no bbox_inches="tight"
        paths.append(p)
    style.plt.close(fig)
    return paths


def label(m):
    return style.METHOD_STYLE[m]["label"]


def dots(ax, y, vals, color, mean=None, size=10):
    """One dot per seed and a short bar at the mean (the project's per-seed dot plot)."""
    v = np.asarray(vals, dtype=float)
    m = v.mean() if mean is None else mean
    ax.plot([m, m], [y - 0.3, y + 0.3], color=color, lw=2.0, solid_capstyle="round", zorder=2)
    ax.scatter(v, np.full(len(v), y), s=size, color=color, edgecolors="white", linewidths=0.5, zorder=3)


def offscale(ax, y, value, xlim, color, marker_size=22, show_value=True):
    """A value outside the zoomed x axis: a triangle at the axis edge pointing the way it lies, with the
    value printed next to it (decision 39.2)."""
    left = value < xlim[0]
    x = xlim[0] if left else xlim[1]
    ax.scatter([x], [y], marker="<" if left else ">", s=marker_size, color=color, clip_on=False, zorder=4)
    if show_value:
        ax.annotate(f"{value:+.3f}".replace("-", "\u2212"), xy=(x, y), xytext=(6 if left else -6, 0),
                    textcoords="offset points", va="center", ha="left" if left else "right", fontsize=8, color=style.INK)


# ------------------------------------------------------------------------------------------- F1
F1A_HIDE = ["mid-ppl", "static-e2h"]  # dropped from F1(a) only: their curves stretch the y axis (decision 39.1)
F1B_XLIM = (-0.0012, 0.0062)          # F1(b) zoom; FULL and MID-PPL are shown as off-scale arrows (decision 39.2)
def f1():
    plt = style.plt
    runs = [r for r in finished_runs("exp1a") if r["seed"] in SEEDS]
    d = mf.round_curves(runs)
    fin = run_rows(["exp1a", "full"])
    rand = fin[(fin["exp"] == "exp1a") & (fin["method"] == "rand")].set_index("seed")["target_loss"]
    fin = fin[fin["seed"].isin(SEEDS)].copy()
    fin["diff_vs_rand"] = fin["target_loss"] - fin["seed"].map(rand)
    full = fin[fin["method"] == "full"]
    fin = fin[(fin["exp"] == "exp1a") & fin["method"].isin(EXP1A_ORDER)]
    pd.concat([fin, full])[["exp", "method", "seed", "target_loss", "diff_vs_rand"]].to_csv(
        os.path.join(DATA, "f1_final_vs_rand.csv"), index=False)

    W, H = style.FULL_W, 2.45
    fig, axes = plt.subplots(1, 2, figsize=(W, H), layout="constrained", gridspec_kw={"width_ratios": [1.0, 1.15]})
    ax = axes[0]
    for m in [x for x in EXP1A_ORDER if x not in F1A_HIDE]:
        st = style.METHOD_STYLE[m]
        g = d[d["method"] == m].groupby("round").agg(x=("frac_budget", "mean"), dy=("diff_vs_rand", "mean"))
        ax.plot(g["x"], g["dy"], color=st["color"], ls=st["ls"], lw=1.1, marker="o", ms=2.2, label=st["label"])
    ax.axhline(0, color=style.INK, lw=0.9, ls=style.METHOD_STYLE["rand"]["ls"], label="RAND")
    ax.set_xlabel("Compute used (fraction of budget F)")
    ax.set_ylabel("Target loss minus RAND")
    ax.set_xlim(-0.02, 0.9)
    ax.set_title("(a) During training (held-out subset, mean of 3 seeds)", loc="left", pad=3)

    ax = axes[1]
    order = fin.groupby("method")["diff_vs_rand"].mean().sort_values(ascending=False).index.tolist()
    lo, hi = F1B_XLIM
    for i, m in enumerate(order):
        v = fin.loc[fin["method"] == m, "diff_vs_rand"].to_numpy()
        if lo <= v.min() and v.max() <= hi:
            dots(ax, i, v, style.METHOD_STYLE[m]["color"])
        elif v.min() > hi or v.max() < lo:  # the whole method is off the zoomed axis
            offscale(ax, i, float(v.mean()), F1B_XLIM, style.METHOD_STYLE[m]["color"])
        else:
            raise SystemExit(f"F1(b): {m} straddles the zoom edge; widen F1B_XLIM")
    yf = len(order) + 0.4
    fv = float(full["diff_vs_rand"].iloc[0])
    offscale(ax, yf, fv, F1B_XLIM, style.INK, show_value=False)  # its value goes in the row label
    ax.set_xlim(*F1B_XLIM)
    ax.set_xticks([0, 0.002, 0.004, 0.006], ["0", "0.002", "0.004", "0.006"])
    ax.axvline(0, color=style.INK, lw=0.9, ls=style.METHOD_STYLE["rand"]["ls"])
    ax.axhline(len(order) - 0.35, color=style.AXIS, lw=0.6)
    ax.set_yticks(list(range(len(order))) + [yf],
                  [label(m) for m in order] + ["FULL (5\u00d7): " + f"{fv:+.3f}".replace("-", "\u2212")])
    ax.set_ylim(-0.6, yf + 0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Final target loss minus RAND (right = worse)")
    ax.set_title("(b) End of run, full held-out set", loc="left", pad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=8,
               handlelength=1.8, columnspacing=1.2, handletextpad=0.4)
    return save(fig, "F1_exp1a_target_loss", W, H)


# ------------------------------------------------------------------------------------------- F2
def f2(methods=("rand", "lp-rel", "gold-ref", "wc-count")):
    plt = style.plt
    runs = [r for r in finished_runs("exp1a") if r["seed"] in SEEDS]
    ids = cluster_ids(runs[0]["cfg"])
    n_clusters = ids["repeat"] + 1
    shares = mf.shares_by_method([r for r in runs if r["method"] in methods], n_clusters)
    diff = mf.difficulty_by_window([r for r in runs if r["method"] in methods], ids, n_clusters)
    rows = [{"method": m, "window": w, "cluster": c, "share": shares[m][0][w, c]}
            for m in methods for w in range(mf.N_WINDOWS) for c in range(n_clusters)]
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "f2_cluster_share.csv"), index=False)
    diff.to_csv(os.path.join(DATA, "f2_chosen_difficulty.csv"), index=False)

    W, H = style.FULL_W, 2.0
    n = len(methods)
    fig, axes = plt.subplots(1, n + 1, figsize=(W, H), layout="constrained",
                             gridspec_kw={"width_ratios": [1] * n + [1.15]})
    ymax = max(shares[m][0].max() for m in methods) * 1.1
    mf.share_panels(axes[:n], shares, list(methods), ids, ymax)
    for ax in axes[:n]:
        ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    for ax in axes[1:n]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Share of examples")
    axes[0].plot([], [], **style.OTHER_CLUSTER, label="32 real clusters")
    axes[0].plot([], [], color=style.INK2, lw=0.6, ls=":", label="pool share of NOISE / REPEAT (2%)")
    ax = axes[n]
    for m in methods:
        st = style.METHOD_STYLE[m]
        g = diff[diff["method"] == m].groupby("progress_mid")["chosen_difficulty"].mean()
        ax.plot(g.index, g.to_numpy(), color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
    ax.set_title("Difficulty of chosen data", pad=3)
    ax.set_ylabel("Base-model loss")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.5, handlelength=1.6, borderaxespad=0.2)
    fig.supxlabel("Training progress (fraction of budget F)", fontsize=8, color=style.INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    return save(fig, "F2_cluster_share", W, H)


# ------------------------------------------------------------------------------------------- F3
F3_ARMS = [  # (label, exp, method, source method of the original order)
    ("WC-Count, shuffled", "exp2", "order-shuffled", "wc-count"),
    ("WC-Count, reversed", "exp2", "order-reversed", "wc-count"),
    ("LP-abs, shuffled", "exp2-lpabs", "order-shuffled", "lp-abs"),
    ("hard-to-easy (cleaned)", "exp2-followup", "order-hard-to-easy-clean", "wc-count"),
    ("easy-to-hard (cleaned)", "exp2-followup", "order-easy-to-hard-clean", "wc-count"),
    ("easy-to-hard", "exp2", "order-easy-to-hard", "wc-count"),
]


def f3_data():
    df = run_rows(["exp1a", "exp2", "exp2-followup", "exp2-lpabs"])
    df = df[df["seed"].isin(SEEDS)]
    orig = {m: df[(df["exp"] == "exp1a") & (df["method"] == m)].set_index("seed")["target_loss"] for m in ("wc-count", "lp-abs")}
    rows = []
    for lab, e, m, src in F3_ARMS:
        g = df[(df["exp"] == e) & (df["method"] == m)]
        for _, r in g.iterrows():
            rows.append({"arm": lab, "exp": e, "method": m, "seed": r["seed"],
                         "diff_vs_own_order": r["target_loss"] - orig[src][r["seed"]]})
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(DATA, "f3_sft_order.csv"), index=False)
    j1 = pd.read_csv("results/joint/j1.csv")
    b = pd.concat([pd.DataFrame({"part": "which domains (pg's counts, shuffled − natural)", "seed": j1["seed"],
                                 "macro_val_loss_gap": j1["macro_domains_b_minus_natural"]}),
                   pd.DataFrame({"part": "which order (pg's order − shuffled)", "seed": j1["seed"],
                                 "macro_val_loss_gap": j1["macro_order_a_minus_b"]})])
    b.to_csv(os.path.join(DATA, "f3_part1_j1.csv"), index=False)
    return a, b


def f3_panel_a(ax_l, ax_r, a):
    """SFT order on a split x axis: the small differences left, the sorts right; means printed."""
    col = style.METHOD_STYLE["wc-count"]["color"]
    labels = [x[0] for x in F3_ARMS]
    for i, lab in enumerate(labels):
        v = a.loc[a["arm"] == lab, "diff_vs_own_order"].to_numpy()
        c = style.METHOD_STYLE["lp-abs"]["color"] if lab.startswith("LP-abs") else col
        y = len(labels) - 1 - i
        for ax in (ax_l, ax_r):
            dots(ax, y, v, c, size=9)
        ax_txt = ax_l if v.mean() < 0.01 else ax_r
        ax_txt.annotate(f"{v.mean():+.4f}" if v.mean() < 0.01 else f"{v.mean():+.3f}", xy=(v.max(), y),
                        xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=style.INK)
    ax_l.set_xlim(-0.0015, 0.0075)
    ax_r.set_xlim(0.015, 0.095)
    ax_l.set_xticks([0, 0.004], ["0", "0.004"])
    ax_r.set_xticks([0.03, 0.08], ["0.03", "0.08"])
    ax_l.axvline(0, color=style.INK, lw=0.8)
    ax_l.spines["right"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.tick_params(left=False, labelleft=False)
    for ax, x0 in ((ax_l, 1), (ax_r, 0)):  # the axis-break marks
        ax.plot([x0 - 0.03, x0 + 0.03], [-0.03, 0.03], transform=ax.transAxes, color=style.AXIS, clip_on=False, lw=0.8)
    ax_l.set_yticks(range(len(labels)), labels[::-1])
    for ax in (ax_l, ax_r):
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.grid(axis="y", visible=False)


def f3_panel_b(ax, b):
    """Part 1 (M8 J1): pg's gap to the natural mix, split into which domains and which order."""
    parts = list(b["part"].unique())
    for i, p in enumerate(parts):
        v = b.loc[b["part"] == p, "macro_val_loss_gap"].to_numpy()
        y = len(parts) - 1 - i
        dots(ax, y, v, style.METHOD_STYLE["lp-rel"]["color"], size=9)
        ax.annotate(f"{v.mean():+.2f}", xy=(v.max(), y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5)
    ax.axvline(0, color=style.INK, lw=0.8)
    ax.set_yticks(range(len(parts)), [p.split(" (")[0] for p in parts][::-1])
    ax.set_ylim(-0.6, len(parts) - 0.4)
    ax.set_xlim(-0.05, 0.85)
    ax.grid(axis="y", visible=False)


def f3():
    """Column-width F3: (a) above (b)."""
    plt = style.plt
    a, b = f3_data()
    W, H = style.COL_W, 3.0
    fig = plt.figure(figsize=(W, H), layout="constrained")
    sf = fig.subfigures(2, 1, height_ratios=[1.75, 1.0], hspace=0.04)
    ax_l, ax_r = sf[0].subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.04})
    f3_panel_a(ax_l, ax_r, a)
    sf[0].supxlabel("Final target loss minus the selector's own order", fontsize=8, color=style.INK2)
    sf[0].suptitle("(a) Part 2, SFT: order of the selected data (split axis)", x=0.0, ha="left", fontsize=8.5)
    ax = sf[1].subplots()
    f3_panel_b(ax, b)
    ax.set_xlabel("Macro val loss gap (dots: 2 seeds)")
    sf[1].suptitle("(b) Part 1, pretraining: pg's gap to the natural mix", x=0.0, ha="left", fontsize=8.5)
    return save(fig, "F3_order", W, H)


def f3_wide():
    """Full-width F3 (decision 38.2): (a) and (b) side by side, about 1.8 in tall."""
    plt = style.plt
    a, b = f3_data()
    W, H = style.FULL_W, 1.8
    fig = plt.figure(figsize=(W, H), layout="constrained")
    sf = fig.subfigures(1, 2, width_ratios=[1.45, 1.0], wspace=0.03)
    ax_l, ax_r = sf[0].subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.04})
    f3_panel_a(ax_l, ax_r, a)
    sf[0].supxlabel("Final target loss minus the selector's own order", fontsize=8, color=style.INK2)
    sf[0].suptitle("(a) Part 2, SFT: order of the selected data (split axis)", x=0.0, ha="left", fontsize=8.5)
    ax = sf[1].subplots()
    f3_panel_b(ax, b)
    ax.set_xlabel("Macro val loss gap (dots: 2 seeds)")
    sf[1].suptitle("(b) Part 1, pretraining: pg's gap to natural", x=0.0, ha="left", fontsize=8.5)
    return save(fig, "F3_order_wide", W, H)


# --------------------------------------------------------------------------------------- F1-alt
F1ALT_GROUPS = [
    ("Exp 1a", "exp1a", ["unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "wc-adam", "wc-count", "gold-ref"]),
    ("Exp 1b", "exp1b", ["lp-solve", "gold-solve"]),
    ("Exp 3 teachers", "exp3", ["t-learn", "t-excess", "t-llm-blind", "t-llm", "t-llm-shuffled"]),
]


F1ALT_XLIM = (-0.0016, 0.0118)  # zoomed (decision 39.2): MID-PPL is an off-scale arrow; FULL is noted below the axis


def f1_alt():
    """Column-width alternative to F1 (decision 38.4): every Part 2 method's final target loss minus
    RAND (same seed), one dot per seed, grouped by experiment; FULL is noted as off-scale."""
    plt = style.plt
    df = run_rows(["exp1a", "exp1b", "exp3", "full"])
    rand = df[(df["exp"] == "exp1a") & (df["method"] == "rand")].set_index("seed")["target_loss"]
    df = df[df["seed"].isin(SEEDS)].copy()
    df["diff_vs_rand"] = df["target_loss"] - df["seed"].map(rand)
    rows = []
    for grp, e, methods in F1ALT_GROUPS:
        for m in methods:
            g = df[(df["exp"] == e) & (df["method"] == m)]
            rows += [{"group": grp, "exp": e, "method": m, "seed": r["seed"], "diff_vs_rand": r["diff_vs_rand"]}
                     for _, r in g.iterrows()]
    d = pd.DataFrame(rows)
    full = df[df["method"] == "full"]
    pd.concat([d, full.assign(group="FULL")[["group", "exp", "method", "seed", "diff_vs_rand"]]]).to_csv(
        os.path.join(DATA, "f1_alt_final_vs_rand.csv"), index=False)

    W, H = style.COL_W, 3.6
    fig, ax = plt.subplots(figsize=(W, H), layout="constrained")
    y, ticks, labels = 0.0, [], []
    for gi, (grp, e, methods) in enumerate(F1ALT_GROUPS[::-1]):  # drawn bottom-up
        order = (d[d["group"] == grp].groupby("method")["diff_vs_rand"].mean().sort_values().index.tolist())
        for m in order:
            v = d.loc[(d["group"] == grp) & (d["method"] == m), "diff_vs_rand"].to_numpy()
            if F1ALT_XLIM[0] <= v.min() and v.max() <= F1ALT_XLIM[1]:
                dots(ax, y, v, style.METHOD_STYLE[m]["color"], size=8)
            elif v.min() > F1ALT_XLIM[1] or v.max() < F1ALT_XLIM[0]:
                offscale(ax, y, float(v.mean()), F1ALT_XLIM, style.METHOD_STYLE[m]["color"], marker_size=18)
            else:
                raise SystemExit(f"F1-alt: {m} straddles the zoom edge; widen F1ALT_XLIM")
            ticks.append(y)
            labels.append(label(m))
            y += 1
        top = y - 1
        ax.annotate(grp, xy=(0.99, top + 0.6), xycoords=("axes fraction", "data"), ha="right", va="center",
                    fontsize=7.5, color=style.INK2, style="italic")
        if gi < len(F1ALT_GROUPS) - 1:
            ax.axhline(top + 1.05, color=style.AXIS, lw=0.6)
        y = top + 1.6
    ax.axvline(0, color=style.INK, lw=0.9, ls=style.METHOD_STYLE["rand"]["ls"])
    fv = float(full["diff_vs_rand"].iloc[0])
    ax.set_yticks(ticks, labels)
    ax.set_ylim(-0.7, top + 1.0)
    ax.set_xlim(*F1ALT_XLIM)
    ax.set_xticks([0, 0.005, 0.01], ["0", "0.005", "0.010"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Target loss minus RAND (right = worse)\n\u2190 FULL (5\u00d7 data): " + f"{fv:+.3f}".replace("-", "\u2212") + ", off-scale")
    return save(fig, "F1_alt_all_methods", W, H)


# ------------------------------------------------------------------------------------------- F4
F4_ORDER = ["t-learn", "t-excess", "wc-count", "t-llm-blind", "t-llm"]


def f4(view="primary", name="F4_teachers", title=None):
    plt = style.plt
    d = pd.read_csv("results/exp3/f4_vs_rand.csv")
    d = d[d["view"] == view]
    W, H = style.COL_W, 1.75
    fig, ax = plt.subplots(figsize=(W, H), layout="constrained")
    for i, m in enumerate(F4_ORDER):
        v = d.loc[d["method"] == m, "diff_vs_rand"].to_numpy()
        y = len(F4_ORDER) - 1 - i
        dots(ax, y, v, style.METHOD_STYLE[m]["color"], size=9)
    ax.axvline(0, color=style.INK, lw=0.9, ls=style.METHOD_STYLE["rand"]["ls"])
    ax.set_yticks(range(len(F4_ORDER)), ["SELF (WC-Count)" if m == "wc-count" else label(m) for m in F4_ORDER][::-1])
    ax.set_ylim(-0.6, len(F4_ORDER) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xticks([0, 0.005, 0.01], ["0", "0.005", "0.010"])
    ax.set_xlabel("Target loss minus RAND (right = worse)")
    if title:
        ax.set_title(title, loc="left", pad=3)
    return save(fig, name, W, H)


# ---------------------------------------------------------------------------------------- Table 1
T1_ROWS = [("rand", "exp1a"), ("full", "full"), ("unif", "exp1a"), ("high-loss", "exp1a"), ("mid-ppl", "exp1a"),
           ("static-e2h", "exp1a"), ("lp-rel", "exp1a"), ("lp-abs", "exp1a"), ("wc-adam", "exp1a"),
           ("wc-count", "exp1a"), ("gold-ref", "exp1a"), ("lp-solve", "exp1b"), ("gold-solve", "exp1b")]
BENCH = [("gsm8k", "GSM8K"), ("genmath", "Math"), ("ifeval", "IFEval"), ("kodcode", "Code")]


def table1():
    df = run_rows(["exp1a", "exp1b", "full"])
    rand = df[(df["exp"] == "exp1a") & (df["method"] == "rand") & df["seed"].isin(SEEDS)].set_index("seed")
    ref = pd.read_csv("results/exp1a/reference_models.csv").set_index("method")
    rows = []
    for m, e in T1_ROWS:
        g = df[(df["exp"] == e) & (df["method"] == m) & df["seed"].isin(SEEDS)].set_index("seed")
        dl = g["target_loss"] - rand["target_loss"].reindex(g.index)
        rows.append({"method": m, "exp": e, "seeds": " ".join(map(str, g.index)), "target_loss": g["target_loss"].mean(),
                     "diff_vs_rand": dl.mean(), "seeds_better": int((dl < 0).sum()), "n_seeds": len(g),
                     **{b: g[b].mean() for b, _ in BENCH}, "overhead_share": g["overhead_share"].mean()})
    t = pd.DataFrame(rows)
    for m in ("base", "ai2-sft"):
        t = pd.concat([t, pd.DataFrame([{"method": m, **{b: ref.loc[m, b] for b, _ in BENCH}}])])
    t.to_csv("results/tables/table1.csv", index=False)

    names = {"base": "Base model", "ai2-sft": "AI2-SFT", "full": "FULL (5×)$^\\dagger$", **{m: label(m) for m, _ in T1_ROWS if m != "full"}}
    names["full"] = "FULL (5$\\times$)$^\\dagger$"
    L = ["% Generated by scripts/paper_figures.py (M12). Seeds 0-2 (FULL: seed 0 only).",
         "\\begin{tabular}{@{}l@{\\hspace{4pt}}r" + "@{\\hspace{4.5pt}}r" * 5 + "@{}}", "\\toprule",
         "Method & $\\Delta$ loss (k/3) & " + " & ".join(n for _, n in BENCH) + " & Probe \\\\", "\\midrule"]

    def bench(r):
        return " & ".join(f"{r[b]:.1f}" for b, _ in BENCH)

    for _, r in t[t["method"].isin(["base", "ai2-sft"])].iterrows():
        L.append(f"{names[r['method']]} & -- & {bench(r)} & -- \\\\")
    L.append("\\midrule")
    groups = [["rand", "full"], ["unif", "high-loss", "mid-ppl", "static-e2h"],
              ["lp-rel", "lp-abs", "wc-adam", "wc-count", "gold-ref"], ["lp-solve", "gold-solve"]]
    tt = t.set_index("method")
    for gi, grp in enumerate(groups):
        for m in grp:
            r = tt.loc[m]
            if m == "rand":
                dl = f"{r['target_loss']:.4f}"
            elif m == "full":
                dl = f"${r['diff_vs_rand']:+.4f}$".replace("-", "-")
            else:
                dl = f"${r['diff_vs_rand']:+.4f}$ ({int(r['seeds_better'])})"
            L.append(f"{names[m]} & {dl} & {bench(r)} & {100 * r['overhead_share']:.0f}\\% \\\\")
        if gi < len(groups) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(L).replace("+", "+").replace("$-", "$-")
    with open("results/tables/table1.tex", "w") as f:
        f.write(tex + "\n")
    return ["results/tables/table1.tex", "results/tables/table1.csv"]


# ------------------------------------------------------------------------------------- appendix
# Appendix figures made by scripts/make_figures.py (per experiment; regenerate those first), copied
# here under their appendix names. Their size comes from a tight bounding box, so only the width
# limit (full width, 7.0 in) is checked.
APPENDIX = {
    "A1_exp1b_loss_vs_correctness": "exp1b_a1_loss_vs_correctness",
    "A2_full_ft_vs_lora": "m5_a2_full_vs_lora",
    "A6_exp2_order_by_round": "exp2_f3_order",
    "A8_m8_per_domain": "m8_j1_per_domain",
    "A9_exp1a_cluster_share_all": "exp1a_a_cluster_share_all",
    "A9_exp1a_planted_share": "exp1a_a_planted_share",
}


def appendix():
    import shutil
    paths = []
    for new, old in APPENDIX.items():
        for ext in ("pdf", "png"):
            shutil.copyfile(os.path.join("figures", f"{old}.{ext}"), os.path.join(OUT, f"{new}.{ext}"))
            paths.append(os.path.join(OUT, f"{new}.{ext}"))
        SIZES[new] = None
    return paths


# -------------------------------------------------------------------------------------- checks
def check_sizes():
    bad = []
    for name, size in SIZES.items():
        with open(os.path.join(OUT, f"{name}.pdf"), "rb") as f:
            head = f.read(200000).decode("latin1")
        box = [float(x) for x in re.search(r"MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", head).groups()]
        pw, ph = box[2] / 72, box[3] / 72
        ok = pw <= style.FULL_W + 0.01 and (size is None or (abs(pw - size[0]) < 0.01 and abs(ph - size[1]) < 0.01))
        print(f"  {name}: {pw:.2f} x {ph:.2f} in {'OK' if ok else 'WRONG SIZE'}")
        if not ok:
            bad.append(name)
    if bad:
        raise SystemExit(f"size check failed: {bad}")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    setup()
    paths = f1() + f1_alt() + f2() + f3() + f3_wide() + f4() + f4("wallclock", "A3_teachers_equal_time", "Equal GPU time")
    paths += table1() + appendix()
    print("\n".join(paths))
    check_sizes()


if __name__ == "__main__":
    main()
