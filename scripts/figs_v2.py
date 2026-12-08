"""Slide figures (figures/slides/) and paper figures v2 (figures/paper_v2/), plus Table 1 v2 (Dec 6, 2026).
Style: src/curiosity/analysis/style_v2.py. Every number comes from runs/ and results/ (no hand-typed
values); rerun after tonight's runs (WC-ONCE, RAND-short, item 1R) to fill in what depends on them.

Data and definitions:
- Main test = the old held-out set (2,000 examples, every run's own end-of-run eval), the set of the
  paper's main table, unless a figure says "fresh". Gaps = method minus RAND, same seed.
- Equivalent data: the 3-anchor conversion (RAND at 0.5F, RAND at F, FULL at 5F; old held-out set,
  results/followups/equiv_data_anchors.csv): D = 2^(-gap / b), with b = the change per doubling from 0.5F
  to F for gaps above RAND and from F to 5F for gaps below.
- Seeds ("one number per method everywhere"): every method uses all its available seeds, each paired
  with RAND on the same seed (RAND has seeds 0-9). The equivalent-data anchors use all seeds too
  (scripts/followup_equiv_data.py).
- Filled markers = pre-set results; hollow = exploratory (cluster-balanced loss on seeds 0-4; the
  follow-ups that were added post hoc or are scored off their primary set).

S1 equivalent data per method (8 methods); S2 what vs when (Part 1 J1; Part 2 order replays);
S3 T-LEARN minus RAND per seed (main and topic-balanced test).
P1 every Part 2 method's per-seed main-test gap by family, FULL off-scale, second axis in equivalent data;
P2 what vs when: (a) J1, (b) order replays, (c) WC-ONCE vs WC-Count; P3 T-LEARN: (a) as S3, (b) junk pool.
Table 1 v2: results/tables/table1_v2.{tex,csv}: Table 1's rows, recomputed from the runs with all seeds,
plus n (seeds), the cluster-balanced gap and equivalent data.
Fonts: slides 12 pt (nothing smaller); paper figures 8-9 pt (CLAUDE.md).
At the end the review bundle is rebuilt: exports/review_bundle/ and exports/review_bundle.zip (gitignored).

Usage: uv run python scripts/figs_v2.py
"""

import os
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(__file__))
from followup_results import load_all  # noqa: E402

from curiosity.analysis import style_v2 as S  # noqa: E402

LABEL = {"rand": "RAND", "unif": "UNIF", "high-loss": "HIGH-LOSS", "mid-ppl": "MID-PPL", "static-e2h": "STATIC-E2H",
         "lp-rel": "LP-rel", "lp-abs": "LP-abs", "gold-ref": "GOLD-ref", "wc-count": "WC-Count", "wc-adam": "WC-Adam",
         "lp-solve": "LP-solve", "gold-solve": "GOLD-solve", "t-learn": "T-LEARN", "t-excess": "T-EXCESS",
         "t-llm": "T-LLM", "t-llm-blind": "T-LLM-BLIND", "t-llm-shuffled": "T-LLM-SHUFFLED", "full": "FULL",
         "pretrain-t": "PRETRAIN-T", "rand-short": "RAND-short", "wc-once": "WC-ONCE", "short-n": "SHORT-N",
         "rand-steps": "RAND-STEPS"}
EXP = {m: "exp1a" for m in ("unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "gold-ref", "wc-count", "wc-adam")}
EXP.update({m: "exp1b" for m in ("lp-solve", "gold-solve")})
EXP.update({m: "exp3" for m in ("t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled")})
EXP.update({"pretrain-t": "fu-main", "rand-short": "fu-main", "wc-once": "fu-main", "short-n": "fu-shortn",
            "rand-steps": "fu-steps"})
FAMILIES = [("Baselines", ["unif", "high-loss", "mid-ppl", "static-e2h"]),
            ("Learning\nprogress", ["lp-rel", "lp-abs"]),
            ("Partly\nknown", ["gold-ref"]),
            ("Weight\nchange", ["wc-count", "wc-adam"]),
            ("Solve\nrate", ["lp-solve", "gold-solve"]),
            ("Teachers", ["t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled"]),
            ("Follow-ups\n(post hoc)", ["pretrain-t", "rand-short", "wc-once", "short-n", "rand-steps"])]
FOLLOWUP = {"pretrain-t", "rand-short", "wc-once", "short-n", "rand-steps"}  # drawn hollow: post hoc, or scored off their primary set
S1_METHODS = ["t-learn", "t-excess", "unif", "wc-count", "gold-ref", "lp-rel", "t-llm", "mid-ppl"]
S1_LABEL = {"t-excess": "Big-model teacher", "t-learn": "Cheap learned teacher", "unif": "Equal per topic",
            "wc-count": "Weight change", "gold-ref": "Partly known", "lp-rel": "Learning progress", "t-llm": "LLM judge",
            "mid-ppl": "Mid difficulty"}
SLIDE = {"S1": (5.6, 3.25), "S2": (5.6, 3.25), "S3": (3.55, 3.3), "S4": (3.55, 3.3)}
MILLI = 1000.0


# ------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self):
        self.df = load_all()
        main = self.df[self.df["pool"] == "main"]
        self.main = main
        self.rand = main[(main.exp == "exp1a") & (main.method == "rand")].set_index("seed")
        a = pd.read_csv("results/followups/equiv_data_anchors.csv")
        a = a[(a["set"] == "old held-out") & (a["loss"] == "loss")].iloc[0]
        self.b_low, self.b_high, self.full_gap = a["b_low"], a["b_high"], a["full_5F"] - a["rand_F"]

    def runs(self, method, pool="main"):
        d = self.df[(self.df["pool"] == pool) & (self.df["method"] == method)]
        if pool == "main":
            d = d[d.exp == EXP.get(method, d.exp.iloc[0] if len(d) else "")]
        return d.set_index("seed")

    def gaps(self, method, col="main_old", seeds=None, pool="main", ref=None):
        """Method minus RAND on the same seed; seeds=None: every seed both have."""
        a = self.runs(method, pool)
        r = self.rand if ref is None else ref
        seeds = sorted(a.index) if seeds is None else seeds
        s = [x for x in seeds if x in a.index and x in r.index and not np.isnan(a.loc[x, col]) and not np.isnan(r.loc[x, col])]
        return pd.Series([a.loc[x, col] - r.loc[x, col] for x in s], index=s, dtype=float)

    def equiv(self, g):
        g = np.asarray(g, dtype=float)
        return np.where(g > 0, 2 ** (-g / self.b_low), 2 ** (-g / self.b_high))

    def gap_of_equiv(self, d):
        d = np.asarray(d, dtype=float)
        return np.where(d < 1, -self.b_low * np.log2(d), -self.b_high * np.log2(d))


def gap_axis_label(what="Loss minus RAND"):
    return f"{what} (×0.001)\nlower is better"


def milli(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


# ------------------------------------------------------------------------------------------ S1
def s1(D):
    rows = []
    for m in S1_METHODS:
        g = D.gaps(m)
        rows.append({"method": m, "n": len(g), "gap": g.mean(), "equiv": float(D.equiv(g.mean())),
                     "seed_equiv": D.equiv(g.to_numpy()).tolist()})
    t = pd.DataFrame(rows).sort_values("equiv").reset_index(drop=True)
    g = D.gaps("rand-short")  # post hoc control, drawn as an outlined bar above the curiosity rows
    short = {"method": "rand-short", "n": len(g), "gap": g.mean(), "equiv": float(D.equiv(g.mean())),
             "seed_equiv": D.equiv(g.to_numpy()).tolist()}
    pd.concat([t, pd.DataFrame([short])], ignore_index=True).to_csv("results/followups/fig_s1_data.csv", index=False)
    fig, ax = S.figure(*SLIDE["S1"])
    n = len(t)
    ys, yf = n, n + 1.1  # RAND-short's row, then FULL's
    ax.barh(ys, short["equiv"], height=0.64, facecolor="none", edgecolor=S.GRAY_DARK, linewidth=1.4, zorder=2)
    ax.text(short["equiv"] + 0.02, ys, f"{short['equiv']:.2f}×", va="center", ha="left", fontsize=S.FONT_PT,
            color=S.INK, zorder=4)  # right of the outlined bar, clear of its edges
    for i, r in t.iterrows():
        tl = r.method == "t-learn"
        ax.barh(i, r.equiv, height=0.64, color=S.TLEARN if tl else S.GRAY_LIGHT, zorder=2)
        ax.text(0.02, i, f"{r.equiv:.2f}×", va="center", ha="left", fontsize=S.FONT_PT, color="white" if tl else S.INK, zorder=4)
        if r.equiv < 0.5:
            ax.text(r.equiv + 0.03, i, "extrapolated", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_DARK)
    # FULL: its own row, an arrow off the right edge
    xmax = 1.35
    ax.annotate("", xy=(xmax, yf), xytext=(0.0, yf), xycoords="data",
                arrowprops={"arrowstyle": "-|>", "color": S.GRAY_DARK, "lw": 2.0, "shrinkA": 0, "shrinkB": 0},
                annotation_clip=False)
    ax.set_yticks(list(range(n)) + [ys, yf], [S1_LABEL[m] for m in t.method]
                  + ["Short random (post hoc)", "5× more data"])
    ax.tick_params(axis="y", length=0)
    ax.axvline(1.0, color=S.GRAY_MID, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(1.02, 1.5, "random\n= 1.0×", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_MID)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, yf + 0.6)
    ax.set_xlabel("Equivalent training data (× random's; higher is better)", loc="right")
    ax.spines["left"].set_visible(False)
    return S.save_slide(fig, "S1_equivalent_data", SLIDE["S1"])


# ------------------------------------------------------------------------------------------ S2 / P2 panels
def j1_data():
    j = pd.read_csv("results/joint/j1.csv")
    return j[["seed", "macro_natural", "macro_b", "macro_a"]].rename(
        columns={"macro_natural": "natural", "macro_b": "shuffled", "macro_a": "pg"})


def panel_j1(ax, j, header):
    xs = [0, 1, 2]
    for _, r in j.iterrows():
        ax.plot(xs, [r.natural, r.shuffled, r.pg], color=S.GRAY_LIGHT, lw=1.0, zorder=1)
    for x, c in zip(xs, ["natural", "shuffled", "pg"]):
        S.seed_dots(ax, x, j[c], S.GRAY_DARK, True, width=0.22)
    ax.set_xticks(xs, ["Natural", "pg mix,\nshuffled", "pg"])
    ax.set_xlim(-0.42, 2.42)
    ax.set_ylabel("Validation loss\nlower is better")
    ax.set_title(header, loc="left", fontsize=S.LABEL_PT)
    ax.tick_params(axis="x", length=0)


def order_data(D):
    rows = []
    for m, rexp in (("wc-count", "exp2"), ("lp-abs", "exp2-lpabs")):
        src = D.main[(D.main.exp == "exp1a") & (D.main.method == m)].set_index("seed")
        shuf = D.main[(D.main.exp == rexp) & (D.main.method == "order-shuffled")].set_index("seed")
        for s in sorted(set(src.index) & set(shuf.index)):
            rows.append({"method": m, "seed": s, "original": src.loc[s, "main_old"] - D.rand.loc[s, "main_old"],
                         "shuffled": shuf.loc[s, "main_old"] - D.rand.loc[s, "main_old"]})
    return pd.DataFrame(rows)


def panel_order(ax, o, header, ylabel=True, rand_text="RAND", ylabel_text=None):
    """Original order (the source run) vs the same examples shuffled, per method, paired by seed."""
    pos = {"wc-count": (0, 1), "lp-abs": (2.6, 3.6)}
    for m, (x0, x1) in pos.items():
        g = o[o.method == m]
        for _, r in g.iterrows():
            ax.plot([x0, x1], [r.original * MILLI, r.shuffled * MILLI], color=S.GRAY_LIGHT, lw=1.0, zorder=1)
        S.seed_dots(ax, x0, g.original * MILLI, S.GRAY_DARK, True, width=0.3)
        S.seed_dots(ax, x1, g.shuffled * MILLI, S.GRAY_DARK, True, width=0.3)
        ax.text((x0 + x1) / 2, 0.97, LABEL[m], transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=S.FONT_PT)
    ax.set_xticks([0, 1, 2.6, 3.6], ["orig.", "shuf.", "orig.", "shuf."])
    ax.set_xlim(-0.6, 4.2)
    vals = np.concatenate([o.original.to_numpy(), o.shuffled.to_numpy()]) * MILLI
    top = max(vals.max(), 0)
    ax.set_ylim(min(vals.min(), 0) - 0.08 * top, top * 1.28)
    S.rand_line(ax, "h", text=rand_text)
    if ylabel:
        ax.set_ylabel(ylabel_text or gap_axis_label())
    milli(ax)
    ax.set_title(header, loc="left", fontsize=S.LABEL_PT)
    ax.tick_params(axis="x", length=0)


def s2(D):
    """Part 2 only (the teammate presents Part 1): same data in shuffled order | WC-Count measured every round
    vs once (WC-ONCE, post hoc, hollow); one shared y-axis."""
    j, o = j1_data(), order_data(D)
    j.to_csv("results/followups/fig_s2_j1_data.csv", index=False)  # still behind P2(a)
    o.to_csv("results/followups/fig_s2_order_data.csv", index=False)
    wc, wo = wc_once_data(D)
    fig, (a, b) = S.figure(*SLIDE["S2"], ncols=2, sharey=True, gridspec_kw={"width_ratios": [1.45, 1]})
    panel_order(a, o, "Same data,\nshuffled order", rand_text="random",
                ylabel_text="Loss minus random (×0.001)\nlower is better")
    panel_wc_once(b, wc, wo, "Curiosity measured\nevery round vs once", rand_label=False)
    b.tick_params(axis="y", labelleft=False)
    vals = np.concatenate([o.original, o.shuffled, wc.to_numpy(), wo.to_numpy()]) * MILLI
    top, bot = max(vals.max(), 0), min(vals.min(), 0)
    a.set_ylim(bot - 0.08 * (top - bot), top + 0.28 * (top - bot))  # shared: every seed shows
    return S.save_slide(fig, "S2_what_vs_when", SLIDE["S2"])


# ------------------------------------------------------------------------------------------ S3 / P3a
def tlearn_confirm(D):
    out = {}
    for name, old, fresh in (("Main test", "main_old", "main_fresh"), ("Topic-balanced test", "cb_old", "cb_bal")):
        out[name] = (D.gaps("t-learn", old, range(5)), D.gaps("t-learn", fresh, range(5, 10)))
    rows = [{"panel": k, "seeds": grp, "seed": s, "gap": v} for k, (a, b) in out.items()
            for grp, ser in (("0-4 old set (exploratory)", a), ("5-9 fresh sets (pre-set)", b)) for s, v in ser.items()]
    pd.DataFrame(rows).to_csv("results/followups/fig_s3_data.csv", index=False)
    return out


def panels_s3(axes, conf, show_ylabel=True):
    """Two columns, "first look" (seeds 0-4, old set, hollow) and "confirmation" (seeds 5-9, fresh sets,
    filled); in each, the main test and the topic-balanced test."""
    groups = [("first look\nseeds 0–4", 0, False), ("confirmation\nseeds 5–9", 1, True)]
    for ax, (title, gi, filled) in zip(axes, groups):
        for xi, (name, pair) in enumerate(conf.items()):
            S.seed_dots(ax, xi, pair[gi] * MILLI, S.TLEARN, filled, width=0.28, jitter=0.16)
        ax.set_xticks([0, 1], ["main", "topic-\nbalanced"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(title, loc="center", fontsize=S.LABEL_PT)
        S.rand_line(ax, "h", text="RAND", label=filled)
        ax.tick_params(axis="x", length=0)
        milli(ax)
    if show_ylabel:
        axes[0].set_ylabel(gap_axis_label("T-LEARN − RAND"))
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)


def s3(D):
    conf = tlearn_confirm(D)
    fig, axes = S.figure(*SLIDE["S3"], ncols=2, sharey=True)
    panels_s3(axes, conf)
    return S.save_slide(fig, "S3_tlearn_per_seed", SLIDE["S3"])


# ------------------------------------------------------------------------------------------ S4
def s4(D):
    """T-LEARN (blue, filled: pre-set results) and RAND-short (gray, hollow: post hoc) minus RAND, per seed:
    main and topic-balanced test on the fresh sets (seeds 5-9), and the junk pool's clean test (seeds 0-4)."""
    jr = D.runs("rand", "junk20")
    cols = [("main\ntest", "seeds 5–9", lambda m: D.gaps(m, "main_fresh", range(5, 10))),
            ("topic-\nbalanced", "seeds 5–9", lambda m: D.gaps(m, "cb_bal", range(5, 10))),
            ("junk\npool", "seeds 0–4", lambda m: D.gaps(m, "main_old", range(5), pool="junk20", ref=jr))]
    fig, axes = S.figure(*SLIDE["S4"], ncols=3, sharey=True)
    rows = []
    for k, (ax, (title, seeds, fn)) in enumerate(zip(axes, cols)):
        for x, m, color, filled in ((0, "t-learn", S.TLEARN, True), (1, "rand-short", S.GRAY_DARK, False)):
            g = fn(m)
            rows += [{"panel": title.replace("\n", " "), "method": m, "seed": sd, "gap": v} for sd, v in g.items()]
            S.seed_dots(ax, x, g * MILLI, color, filled, width=0.3, jitter=0.15, ms=5.5)
        ax.set_xticks([])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(title, fontsize=S.LABEL_PT)
        ax.set_xlabel(seeds, fontsize=S.FONT_PT, color=S.GRAY_DARK)
        S.rand_line(ax, "h", text="RAND", label=(k == 1))
        milli(ax)
        if k:
            ax.tick_params(axis="y", labelleft=False)
    axes[0].set_ylabel(gap_axis_label())
    pd.DataFrame(rows).to_csv("results/followups/fig_s4_data.csv", index=False)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", ls="none", ms=7, mfc=S.TLEARN, mec=S.TLEARN, label="T-LEARN"),
               Line2D([], [], marker="o", ls="none", ms=7, mfc="white", mec=S.GRAY_DARK, mew=1.3,
                      label="short random (post hoc)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=1, fontsize=S.FONT_PT, handletextpad=0.2)
    return S.save_slide(fig, "S4_tlearn_vs_short", SLIDE["S4"])


# ------------------------------------------------------------------------------------------ P1
def p1(D):
    S.setup("paper")
    rows, items, y = [], [], 0.0
    for fam, ms in FAMILIES:
        y0 = y
        for m in ms:
            fu = m in FOLLOWUP
            g = D.gaps(m, "main_old")
            items.append((y, m, g, fu))
            rows += [{"family": fam.replace("\n", " "), "method": m, "seed": s_, "gap": v} for s_, v in g.items()]
            y += 1
        items.append(("fam", fam.replace("\n", " "), y0, y - 1))
        y += 0.35
    yf = y  # FULL's row
    pd.DataFrame(rows).to_csv("results/followups/fig_p1_data.csv", index=False)
    fig, ax = S.figure(S.FULL_W, 3.9)
    lo, hi = -3.0, 13.0
    for it in items:
        if it[0] == "fam":
            _, fam, a_, b_ = it
            ax.text(-0.21, (a_ + b_) / 2, fam, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=S.FONT_PT, color=S.GRAY_DARK)
            ax.axhline(b_ + 0.675, color=S.GRAY_LIGHT, lw=0.6, zorder=0)
            continue
        yy, m, g, fu = it
        c = S.TLEARN if m == "t-learn" else S.GRAY_DARK
        if len(g) == 0:
            ax.text(0.3, yy, "running tonight", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_MID)
            continue
        v = g.to_numpy() * MILLI
        if v.min() > hi:  # off-scale to the right: an arrow with the mean
            ax.annotate(f"{v.mean():+.1f}  ", xy=(hi, yy), xytext=(hi - 1.6, yy), ha="right", va="center",
                        fontsize=S.FONT_PT, color=c, arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.0})
            continue
        S.seed_dots(ax, yy, v, c, not fu, orient="h", width=0.34)
    full = D.gaps("full", "main_old", [0]).iloc[0] * MILLI
    ax.annotate("", xy=(lo, yf), xytext=(-0.4, yf), arrowprops={"arrowstyle": "-|>", "color": S.INK, "lw": 1.0})
    ax.text(0.35, yf, f"5× data: {full:+.1f} (off scale)".replace("-", "−"), va="center", ha="left", fontsize=S.FONT_PT)
    labels = [(yy, LABEL[m]) for yy, m, *_ in [i for i in items if i[0] != "fam"]] + [(yf, "FULL")]
    ax.set_yticks([p for p, _ in labels], [t for _, t in labels])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(yf + 0.7, -1.6)
    ax.set_xlim(lo, hi)
    ax.axvline(0, color=S.GRAY_MID, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(0.15, -0.55, "RAND", va="bottom", ha="left", fontsize=S.FONT_PT, color=S.GRAY_MID)
    ax.set_xlabel("Main-test loss minus RAND (×0.001); lower is better")
    milli(ax, "x")
    ax.spines["left"].set_visible(False)
    sec = ax.secondary_xaxis("top", functions=(lambda x: D.equiv(np.asarray(x) / MILLI),
                                               lambda d: D.gap_of_equiv(np.clip(d, 1e-3, None)) * MILLI))
    ticks = [1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    sec.set_ticks(ticks)
    sec.set_xticklabels([f"{t:g}×" for t in ticks])
    sec.set_xlabel("Equivalent training data (× RAND's)")
    return S.save_paper(fig, "P1_all_methods_main_test")


# ------------------------------------------------------------------------------------------ P2
def wc_once_data(D):
    wc, wo = D.gaps("wc-count", "main_old"), D.gaps("wc-once", "main_old")
    rows = [{"method": m, "seed": s, "gap": v} for m, ser in (("wc-count", wc), ("wc-once", wo)) for s, v in ser.items()]
    pd.DataFrame(rows).to_csv("results/followups/fig_p2c_data.csv", index=False)
    return wc, wo


def panel_wc_once(ax, wc, wo, header, rand_text="RAND", rand_label=True):
    common = [x for x in wc.index if x in wo.index]
    for x in common:
        ax.plot([0, 1], [wc[x] * MILLI, wo[x] * MILLI], color=S.GRAY_LIGHT, lw=1.0, zorder=1)
    S.seed_dots(ax, 0, wc * MILLI, S.GRAY_DARK, True, width=0.25)
    if len(wo):
        S.seed_dots(ax, 1, wo * MILLI, S.GRAY_DARK, False, width=0.25)
    else:
        ax.text(1, 0.5, "running\ntonight", transform=ax.get_xaxis_transform(), ha="center", va="center",
                fontsize=S.FONT_PT, color=S.GRAY_MID)
    ax.set_xticks([0, 1], ["every\nround", "once"])
    ax.set_xlim(-0.6, 1.6)
    S.rand_line(ax, "h", text=rand_text, label=rand_label)
    milli(ax)
    ax.set_title(header, loc="left", fontsize=S.LABEL_PT)
    ax.tick_params(axis="x", length=0)


def p2(D):
    S.setup("paper")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(S.FULL_W, 2.4), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.25, 0.8])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    c = fig.add_subplot(gs[2], sharey=b)
    panel_j1(a, j1_data(), "(a) Part 1: J1")
    panel_order(b, order_data(D), "(b) Part 2: order")
    wc, wo = wc_once_data(D)
    panel_wc_once(c, wc, wo, "(c) WC-ONCE")
    o = order_data(D)
    vals = np.concatenate([o.original, o.shuffled, wc.to_numpy(), wo.to_numpy()]) * MILLI
    top, bot = max(vals.max(), 0), min(vals.min(), 0)
    b.set_ylim(bot - 0.08 * (top - bot), top + 0.28 * (top - bot))  # shared with (c): every seed shows
    c.tick_params(axis="y", labelleft=False)
    return S.save_paper(fig, "P2_what_vs_when")


# ------------------------------------------------------------------------------------------ P3
def p3(D):
    S.setup("paper")
    conf = tlearn_confirm(D)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(S.FULL_W, 2.4), layout="constrained")
    sf = fig.subfigures(1, 2, width_ratios=[1.1, 1])
    axes = sf[0].subplots(1, 2, sharey=True)
    panels_s3(axes, conf)
    sf[0].suptitle("(a) T-LEARN − RAND, per seed", x=0.02, ha="left", fontsize=S.LABEL_PT)
    ax = sf[1].subplots()
    jr = D.runs("rand", "junk20")
    rows = []
    for k, m in enumerate(["t-learn", "unif", "wc-count"]):
        g = D.gaps(m, "main_old", pool="junk20", ref=jr)
        rows += [{"method": m, "seed": s, "gap": v} for s, v in g.items()]
        S.seed_dots(ax, k, g * MILLI, S.TLEARN if m == "t-learn" else S.GRAY_DARK, True, width=0.28, jitter=0.15)
    pd.DataFrame(rows).to_csv("results/followups/fig_p3b_data.csv", index=False)
    ax.set_xticks(range(3), [LABEL[m] for m in ("t-learn", "unif", "wc-count")])
    ax.set_xlim(-0.6, 2.6)
    ax.tick_params(axis="x", length=0)
    S.rand_line(ax, "h", where="start")
    ax.set_ylabel(gap_axis_label())
    milli(ax)
    sf[1].suptitle("(b) Junk pool, clean test", x=0.02, ha="left", fontsize=S.LABEL_PT)
    return S.save_paper(fig, "P3_tlearn")


# ------------------------------------------------------------------------------------------ Table 1 v2
TABLE_ROWS = ["rand", "full", "unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "wc-adam", "wc-count",
              "gold-ref", "lp-solve", "gold-solve", "t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled",
              "pretrain-t", "rand-short", "wc-once", "short-n", "rand-steps"]
BLOCK_START = {"t-learn": "Teachers", "pretrain-t": "Follow-ups (post hoc)"}
BLOCK_END = {"static-e2h", "gold-ref"}
BENCH = {"gsm8k": "gsm8k_test", "genmath": "genmath", "ifeval": "ifeval", "kodcode": "kodcode_heldout"}


def bench(dirs):
    """Mean benchmark scores (%) over the given runs, from each run's own summary.json."""
    import json

    vals = {k: [] for k in BENCH}
    for d in dirs:
        with open(os.path.join(d, "summary.json")) as f:
            ge = json.load(f)["generation_evals"]
        for k, key in BENCH.items():
            vals[k].append(100 * float(ge[key]))
    return {k: float(np.mean(v)) for k, v in vals.items()}


def table1_v2(D):
    old = pd.read_csv("results/tables/table1.csv").set_index("method")
    rows = []
    for m in TABLE_ROWS:
        r = D.rand if m == "rand" else (D.main[D.main.exp == "full"].set_index("seed") if m == "full" else D.runs(m))
        if r.empty:  # a follow-up still running: no row yet
            continue
        rec = {"method": m, "n": len(r), "seeds": " ".join(map(str, sorted(r.index))), **bench(r["dir"]),
               "overhead": float(r["overhead"].mean())}
        if m == "rand":
            rec.update(loss=float(r["main_old"].mean()), gap=0.0, k=np.nan, cb_gap=0.0, cb_k=np.nan, equiv=1.0)
        else:
            g, cb = D.gaps(m, "main_old", ref=D.rand), D.gaps(m, "cb_old", ref=D.rand)
            rec.update(loss=float(r["main_old"].mean()), gap=g.mean(), k=int((g < 0).sum()), cb_gap=cb.mean(),
                       cb_k=int((cb < 0).sum()), equiv=5.0 if m == "full" else float(D.equiv(g.mean())))
        rows.append(rec)
    # check: the benchmark means reproduce the old Table 1 on its own seeds (0-2) for RAND
    chk = bench(D.rand.loc[[0, 1, 2], "dir"])
    assert all(abs(chk[k] - old.loc["rand", k]) < 1e-6 for k in BENCH), (chk, old.loc["rand"])
    t = pd.DataFrame(rows)
    ref = pd.DataFrame([{"method": m, **{k: old.loc[m, k] for k in BENCH}} for m in ("base", "ai2-sft")])
    t = pd.concat([ref, t], ignore_index=True)
    t.to_csv("results/tables/table1_v2.csv", index=False)
    name = {**LABEL, "full": "FULL (5$\\times$)$^\\dagger$", "base": "Base model", "ai2-sft": "AI2-SFT"}

    def sg(v):
        return f"${v:+.4f}$"

    def b4(r):
        return f"{r.gsm8k:.1f} & {r.genmath:.1f} & {r.ifeval:.1f} & {r.kodcode:.1f}"

    L = ["% Generated by scripts/figs_v2.py (Dec 6): Table 1 recomputed from the runs with every method's seeds,",
         "% each paired with RAND on the same seed (RAND: seeds 0-9; its row is the mean of all 10). n = seeds.",
         "% Cluster-bal. = mean of the 32 real clusters' losses on the old held-out set, minus RAND (exploratory:",
         "% chosen after these runs were seen). Equiv. data = the main-loss gap as a multiple of RAND's data,",
         "% 3-anchor conversion (RAND at 0.5F and F, FULL at 5F; scripts/followup_equiv_data.py).",
         "% Follow-ups (post hoc): their own seeds (PRETRAIN-T, RAND-short, SHORT-N, RAND-STEPS: 5-9; WC-ONCE: 0-4), each",
         "% paired with RAND on the same seed. SHORT-N stops at RAND's example count, so it uses less compute than F.",
         "\\begin{tabular}{@{}l@{\\hspace{4pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}"
         "r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{}}",
         "\\toprule",
         "Method & n & $\\Delta$ loss (k) & Cluster-bal. $\\Delta^\\ddagger$ (k) & Equiv. data & GSM8K & Math & IFEval & Code & Probe \\\\",
         "\\midrule"]
    for _, r in t.iterrows():
        m = r["method"]
        if m in ("base", "ai2-sft"):
            L.append(f"{name[m]} & -- & -- & -- & -- & {b4(r)} & -- \\\\")
            if m == "ai2-sft":
                L.append("\\midrule")
        elif m == "rand":
            L.append(f"RAND & {int(r.n)} & {r.loss:.4f} & 0 & 1.00$\\times$ & {b4(r)} & 0\\% \\\\")
        elif m == "full":
            L.append(f"{name[m]} & {int(r.n)} & {sg(r.gap)} & {sg(r.cb_gap)} & 5$\\times$ (anchor) & {b4(r)} & 0\\% \\\\")
            L.append("\\midrule")
        else:
            if m in BLOCK_START:
                L.append("\\midrule")
                L.append(f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{BLOCK_START[m]}}}}} \\\\")
            L.append(f"{name[m]} & {int(r.n)} & {sg(r.gap)} ({int(r.k)}) & {sg(r.cb_gap)} ({int(r.cb_k)}) & {r.equiv:.2f}$\\times$ & "
                     f"{b4(r)} & {r.overhead * 100:.0f}\\% \\\\")
            if m in BLOCK_END:
                L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open("results/tables/table1_v2.tex", "w") as f:
        f.write("\n".join(L) + "\n")
    return ["results/tables/table1_v2.tex", "results/tables/table1_v2.csv"]


# ------------------------------------------------------------------------------------------ review bundle
BUNDLE = "exports/review_bundle"


def status(D):
    """What tonight's runs have delivered: WC-ONCE and RAND-short (5 runs each), item 1R (20 rebuild scores)."""
    n_once = len(D.gaps("wc-once", "main_old"))
    n_short = len(D.gaps("rand-short", "main_old"))
    n_1r = len([f for f in os.listdir("results/followups/scores_rebuild")]) if os.path.isdir("results/followups/scores_rebuild") else 0
    return {"WC-ONCE": n_once >= 5, "RAND-short": n_short >= 5, "1R": n_1r >= 20}, (n_once, n_short, n_1r)


def build_bundle(D, data_files):
    import shutil

    from PIL import Image

    st, counts = status(D)
    if os.path.isdir(BUNDLE):
        shutil.rmtree(BUNDLE)
    for sub in ("slides", "paper", "tables", "data"):
        os.makedirs(os.path.join(BUNDLE, sub))
    waits = {"P1_all_methods_main_test.png": [k for k in ("WC-ONCE", "RAND-short") if not st[k]],
             "P2_what_vs_when.png": [k for k in ("WC-ONCE",) if not st[k]],
             "fig_p1_data.csv": [k for k in ("WC-ONCE", "RAND-short") if not st[k]],
             "fig_p2c_data.csv": [k for k in ("WC-ONCE",) if not st[k]]}
    what = {
        "S1_equivalent_data.png": "Slide S1 (5.6 x 3.25 in, 300 dpi): equivalent training data on the main test, one bar per method (8, plain-word labels), plus 'Short random (post hoc)' as an outlined bar, random = 1.0x, '5x more data' (FULL) as an arrow.",
        "S4_tlearn_vs_short.png": "Slide S4 (3.55 x 3.3 in, for the T-LEARN slide): T-LEARN (blue, filled) and RAND-short (gray, hollow, post hoc) minus RAND per seed: main and topic-balanced test (fresh sets, seeds 5-9) and junk pool (clean test, seeds 0-4).",
        "fig_s4_data.csv": "Data behind S4: per panel, method and seed, loss minus RAND.",
        "S2_what_vs_when.png": "Slide S2 (5.6 x 3.25 in), Part 2 only: 'Same data, shuffled order' (WC-Count and LP-abs, original vs shuffled) | 'Curiosity measured every round vs once' (WC-Count vs WC-ONCE); loss minus random per seed, shared y-axis.",
        "S3_tlearn_per_seed.png": "Slide S3 (3.55 x 3.3 in): T-LEARN minus RAND per seed; columns 'first look' (seeds 0-4, old set, hollow) and 'confirmation' (seeds 5-9, fresh sets, pre-set, filled); main and topic-balanced test in each.",
        "P1_all_methods_main_test.png": "Paper P1 preview (150 dpi; vector PDF in figures/paper_v2): every Part 2 method's per-seed main-test gap by family, FULL and MID-PPL off scale, top axis in equivalent data.",
        "P2_what_vs_when.png": "Paper P2 preview (150 dpi): (a) Part 1 J1, (b) Part 2 order replays, (c) WC-ONCE vs WC-Count.",
        "P3_tlearn.png": "Paper P3 preview (150 dpi): (a) T-LEARN minus RAND per seed (as S3), (b) junk pool: T-LEARN, UNIF, WC-Count minus RAND.",
        "table1_v2.tex": "Table 1 v2 (LaTeX): all seeds per method paired with RAND, n column, cluster-balanced gap (exploratory), equivalent data.",
        "table1_v2.csv": "Table 1 v2 numbers (CSV), the same as the .tex.",
        "fig_s1_data.csv": "Data behind S1: per method n, mean gap, equivalent data, per-seed equivalent data.",
        "fig_s2_j1_data.csv": "Data behind P2(a): J1 macro validation loss per seed (natural, pg mix shuffled, pg).",
        "fig_s2_order_data.csv": "Data behind S2 left and P2(b): original vs shuffled order, loss minus RAND per seed.",
        "fig_s3_data.csv": "Data behind S3 and P3(a): T-LEARN minus RAND per seed, main and topic-balanced test.",
        "fig_p1_data.csv": "Data behind P1: per method and seed, main-test loss minus RAND.",
        "fig_p2c_data.csv": "Data behind S2 right and P2(c): WC-Count and WC-ONCE minus RAND per seed (main test).",
        "fig_p3b_data.csv": "Data behind P3(b): junk pool, T-LEARN / UNIF / WC-Count minus RAND per seed (clean test).",
    }
    for f in ("S1_equivalent_data", "S2_what_vs_when", "S3_tlearn_per_seed", "S4_tlearn_vs_short"):
        shutil.copy2(f"figures/slides/{f}.png", f"{BUNDLE}/slides/{f}.png")
    for f in ("P1_all_methods_main_test", "P2_what_vs_when", "P3_tlearn"):
        im = Image.open(f"figures/paper_v2/{f}.png")
        im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(f"{BUNDLE}/paper/{f}.png", dpi=(150, 150))
    for f in ("table1_v2.tex", "table1_v2.csv"):
        shutil.copy2(f"results/tables/{f}", f"{BUNDLE}/tables/{f}")
    for f in data_files:
        shutil.copy2(f, f"{BUNDLE}/data/{os.path.basename(f)}")
    L = ["# Review bundle (generated by scripts/figs_v2.py; rebuilt on every run)", "",
         f"Status of tonight's runs: WC-ONCE {counts[0]}/5 runs, RAND-short {counts[1]}/5 runs, item 1R {counts[2]}/20 adapters scored.",
         "No file here depends on item 1R (the robustness check on the rebuilt fresh sets is reported in the report, not drawn).", ""]
    for sub in ("slides", "paper", "tables", "data"):
        for f in sorted(os.listdir(f"{BUNDLE}/{sub}")):
            w = waits.get(f, [])
            tail = f" WAITS ON: {', '.join(w)}." if w else ""
            L.append(f"- {sub}/{f}: {what[f]}{tail}")
    with open(f"{BUNDLE}/INDEX.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    z = shutil.make_archive(BUNDLE, "zip", root_dir="exports", base_dir="review_bundle")
    return os.path.abspath(z)


def main():
    D = Data()
    out = []
    S.setup("slide")
    out += [s1(D)]
    S.setup("slide")
    out += [s2(D)]
    S.setup("slide")
    out += [s3(D)]
    S.setup("slide")
    out += [s4(D)]
    out += p1(D) + p2(D) + p3(D) + table1_v2(D)
    for p in out:
        print(p)
    data = [f"results/followups/{f}" for f in ("fig_s1_data.csv", "fig_s2_j1_data.csv", "fig_s2_order_data.csv",
                                                 "fig_s3_data.csv", "fig_s4_data.csv", "fig_p1_data.csv", "fig_p2c_data.csv", "fig_p3b_data.csv")]
    print("review bundle:", build_bundle(D, data))


if __name__ == "__main__":
    main()
