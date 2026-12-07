"""Slide figures (figures/slides/) and paper figures v2 (figures/paper_v2/), plus Table 1 v2 (Dec 6, 2026).
Style: src/curiosity/analysis/style_v2.py. Every number comes from runs/ and results/ (no hand-typed
values); rerun after tonight's runs (WC-ONCE, RAND-short, item 1R) to fill in what depends on them.

Data and definitions:
- Main test = the old held-out set (2,000 examples, every run's own end-of-run eval), the set of the
  paper's main table, unless a figure says "fresh". Gaps = method minus RAND, same seed.
- Equivalent data: the 3-anchor conversion (RAND at 0.5F, RAND at F, FULL at 5F; old held-out set,
  results/followups/equiv_data_anchors.csv): D = 2^(-gap / b), with b = the change per doubling from 0.5F
  to F for gaps above RAND and from F to 5F for gaps below.
- Seeds: each method's seeds 0-4 (the original experiments), paired with RAND's.
- Filled markers = pre-set results; hollow = exploratory (cluster-balanced loss on seeds 0-4; the
  follow-ups that were added post hoc or are scored off their primary set).

S1 equivalent data per method (8 methods); S2 what vs when (Part 1 J1; Part 2 order replays);
S3 T-LEARN minus RAND per seed (main and topic-balanced test).
P1 every Part 2 method's per-seed main-test gap by family, FULL off-scale, second axis in equivalent data;
P2 what vs when: (a) J1, (b) order replays, (c) WC-ONCE vs WC-Count; P3 T-LEARN: (a) as S3, (b) junk pool.
Table 1 v2: results/tables/table1_v2.{tex,csv}: Table 1 plus the cluster-balanced gap and equivalent data.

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
         "pretrain-t": "PRETRAIN-T", "rand-short": "RAND-short", "wc-once": "WC-ONCE"}
EXP = {m: "exp1a" for m in ("unif", "high-loss", "mid-ppl", "static-e2h", "lp-rel", "lp-abs", "gold-ref", "wc-count", "wc-adam")}
EXP.update({m: "exp1b" for m in ("lp-solve", "gold-solve")})
EXP.update({m: "exp3" for m in ("t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled")})
EXP.update({"pretrain-t": "fu-main", "rand-short": "fu-main", "wc-once": "fu-main"})
FAMILIES = [("Baselines", ["unif", "high-loss", "mid-ppl", "static-e2h"]),
            ("Learning\nprogress", ["lp-rel", "lp-abs"]),
            ("Partly\nknown", ["gold-ref"]),
            ("Weight\nchange", ["wc-count", "wc-adam"]),
            ("Solve\nrate", ["lp-solve", "gold-solve"]),
            ("Teachers", ["t-learn", "t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled"]),
            ("Follow-ups\n(post hoc)", ["pretrain-t", "rand-short", "wc-once"])]
FOLLOWUP_SEEDS = {"pretrain-t": range(5, 10), "rand-short": range(5, 10), "wc-once": range(5)}
S1_METHODS = ["t-learn", "t-excess", "unif", "wc-count", "gold-ref", "lp-rel", "t-llm", "mid-ppl"]
SLIDE = {"S1": (5.6, 3.25), "S2": (5.6, 3.25), "S3": (3.55, 3.3)}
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

    def gaps(self, method, col="main_old", seeds=range(5), pool="main", ref=None):
        a = self.runs(method, pool)
        r = self.rand if ref is None else ref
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
    t.to_csv("results/followups/fig_s1_data.csv", index=False)
    fig, ax = S.figure(*SLIDE["S1"])
    n = len(t)
    for i, r in t.iterrows():
        tl = r.method == "t-learn"
        ax.barh(i, r.equiv, height=0.64, color=S.TLEARN if tl else S.GRAY_LIGHT, zorder=2)
        ax.plot(r.seed_equiv, [i] * len(r.seed_equiv), "o", ms=4.5, mfc="white" if tl else S.INK,
                mec=S.TLEARN if tl else S.INK, mew=1.0, ls="none", zorder=3)
        ax.text(0.02, i, f"{r.equiv:.2f}×", va="center", ha="left", fontsize=S.FONT_PT, color="white" if tl else S.INK, zorder=4)
        if r.equiv < 0.5:
            ax.text(max(r.seed_equiv) + 0.04, i, "extrapolated", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_DARK)
    # FULL: its own row, an arrow off the right edge
    xmax = 1.35
    ax.annotate("", xy=(xmax, n), xytext=(0.0, n), xycoords="data",
                arrowprops={"arrowstyle": "-|>", "color": S.GRAY_DARK, "lw": 2.0, "shrinkA": 0, "shrinkB": 0},
                annotation_clip=False)
    ax.text(0.02, n + 0.18, "5× data", va="bottom", ha="left", fontsize=S.FONT_PT, color=S.INK)
    ax.set_yticks(list(range(n)) + [n], [LABEL[m] for m in t.method] + ["FULL"])
    ax.tick_params(axis="y", length=0)
    ax.axvline(1.0, color=S.GRAY_MID, lw=1.2, ls=(0, (5, 3)), zorder=1)
    ax.text(1.01, -0.05, "RAND = 1.0×", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_MID)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, n + 0.6)
    ax.set_xlabel("Equivalent training data (× RAND's; higher is better)")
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
    ax.set_title(header, loc="left", fontsize=S.FONT_PT)
    ax.tick_params(axis="x", length=0)


def order_data(D):
    rows = []
    for m, rexp in (("wc-count", "exp2"), ("lp-abs", "exp2-lpabs")):
        src = D.main[(D.main.exp == "exp1a") & (D.main.method == m)].set_index("seed")
        shuf = D.main[(D.main.exp == rexp) & (D.main.method == "order-shuffled")].set_index("seed")
        for s in sorted(set(src.index) & set(shuf.index) & set(range(3))):
            rows.append({"method": m, "seed": s, "original": src.loc[s, "main_old"] - D.rand.loc[s, "main_old"],
                         "shuffled": shuf.loc[s, "main_old"] - D.rand.loc[s, "main_old"]})
    return pd.DataFrame(rows)


def panel_order(ax, o, header, ylabel=True):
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
    S.rand_line(ax, "h")
    if ylabel:
        ax.set_ylabel(gap_axis_label())
    milli(ax)
    ax.set_title(header, loc="left", fontsize=S.FONT_PT)
    ax.tick_params(axis="x", length=0)


def s2(D):
    fig, (a, b) = S.figure(*SLIDE["S2"], ncols=2, gridspec_kw={"width_ratios": [1.05, 1]})
    panel_j1(a, j1_data(), "Part 1: pretraining")
    panel_order(b, order_data(D), "Part 2: fine-tuning")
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
    for ax, (name, (a, b)) in zip(axes, conf.items()):
        S.seed_dots(ax, 0, a * MILLI, S.TLEARN, False, width=0.28, jitter=0.16)
        S.seed_dots(ax, 1, b * MILLI, S.TLEARN, True, width=0.28, jitter=0.16)
        ax.set_xticks([0, 1], ["0–4\nold", "5–9\nfresh"])
        ax.set_xlim(-0.55, 1.55)
        ax.set_title(name.replace(" test", "\ntest"), loc="center", fontsize=S.FONT_PT)
        S.rand_line(ax, "h", text="RAND", label=name.startswith("Topic"))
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
    fig.supxlabel("Seeds", fontsize=S.FONT_PT)
    return S.save_slide(fig, "S3_tlearn_per_seed", SLIDE["S3"])


# ------------------------------------------------------------------------------------------ P1
def p1(D):
    S.setup("paper")
    rows, items, y = [], [], 0.0
    for fam, ms in FAMILIES:
        y0 = y
        for m in ms:
            fu = m in FOLLOWUP_SEEDS
            g = D.gaps(m, "main_old", FOLLOWUP_SEEDS.get(m, range(5)))
            items.append((y, m, g, fu))
            rows += [{"family": fam.replace("\n", " "), "method": m, "seed": s_, "gap": v} for s_, v in g.items()]
            y += 1
        items.append(("fam", fam.replace("\n", " "), y0, y - 1))
        y += 0.5
    yf = y  # FULL's row
    pd.DataFrame(rows).to_csv("results/followups/fig_p1_data.csv", index=False)
    fig, ax = S.figure(S.FULL_W, 6.0)
    lo, hi = -3.0, 13.0
    for it in items:
        if it[0] == "fam":
            _, fam, a_, b_ = it
            ax.text(-0.34, (a_ + b_) / 2, fam, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=S.FONT_PT, color=S.GRAY_DARK)
            ax.axhline(b_ + 0.75, color=S.GRAY_LIGHT, lw=0.8, zorder=0)
            continue
        yy, m, g, fu = it
        c = S.TLEARN if m == "t-learn" else S.GRAY_DARK
        if len(g) == 0:
            ax.text(0.3, yy, "running tonight", va="center", ha="left", fontsize=S.FONT_PT, color=S.GRAY_MID)
            continue
        v = g.to_numpy() * MILLI
        if v.min() > hi:  # off-scale to the right: an arrow with the mean
            ax.annotate(f"{v.mean():+.1f}  ", xy=(hi, yy), xytext=(hi - 2.2, yy), ha="right", va="center",
                        fontsize=S.FONT_PT, color=c, arrowprops={"arrowstyle": "-|>", "color": c, "lw": 1.4})
            continue
        S.seed_dots(ax, yy, v, c, not fu, orient="h", width=0.32, ms=5.5)
    full = D.gaps("full", "main_old", [0]).iloc[0] * MILLI
    ax.annotate("", xy=(lo, yf), xytext=(-0.4, yf), arrowprops={"arrowstyle": "-|>", "color": S.INK, "lw": 1.6})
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
    wc, wo = D.gaps("wc-count", "main_old", range(5)), D.gaps("wc-once", "main_old", range(5))
    rows = [{"method": m, "seed": s, "gap": v} for m, ser in (("wc-count", wc), ("wc-once", wo)) for s, v in ser.items()]
    pd.DataFrame(rows).to_csv("results/followups/fig_p2c_data.csv", index=False)
    return wc, wo


def panel_wc_once(ax, wc, wo, header):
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
    S.rand_line(ax, "h")
    milli(ax)
    ax.set_title(header, loc="left", fontsize=S.FONT_PT)
    ax.tick_params(axis="x", length=0)


def p2(D):
    S.setup("paper")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(S.FULL_W, 3.5), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.2, 0.72])
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    c = fig.add_subplot(gs[2], sharey=b)
    panel_j1(a, j1_data(), "(a) Part 1: J1")
    panel_order(b, order_data(D), "(b) Part 2: order")
    wc, wo = wc_once_data(D)
    panel_wc_once(c, wc, wo, "(c) WC-ONCE")
    c.tick_params(axis="y", labelleft=False)
    return S.save_paper(fig, "P2_what_vs_when")


# ------------------------------------------------------------------------------------------ P3
def p3(D):
    S.setup("paper")
    conf = tlearn_confirm(D)
    fig = S.figure(S.FULL_W, 3.3)[0]
    import matplotlib.pyplot as plt

    plt.close(fig)
    fig = plt.figure(figsize=(S.FULL_W, 3.3), layout="constrained")
    sf = fig.subfigures(1, 2, width_ratios=[1.1, 1])
    axes = sf[0].subplots(1, 2, sharey=True)
    panels_s3(axes, conf)
    sf[0].suptitle("(a) T-LEARN − RAND, per seed", x=0.02, ha="left", fontsize=S.FONT_PT)
    ax = sf[1].subplots()
    jr = D.runs("rand", "junk20")
    rows = []
    for k, m in enumerate(["t-learn", "unif", "wc-count"]):
        g = D.gaps(m, "main_old", range(5), pool="junk20", ref=jr)
        rows += [{"method": m, "seed": s, "gap": v} for s, v in g.items()]
        S.seed_dots(ax, k, g * MILLI, S.TLEARN if m == "t-learn" else S.GRAY_DARK, True, width=0.28, jitter=0.15)
    pd.DataFrame(rows).to_csv("results/followups/fig_p3b_data.csv", index=False)
    ax.set_xticks(range(3), [LABEL[m] for m in ("t-learn", "unif", "wc-count")])
    ax.set_xlim(-0.6, 2.6)
    ax.tick_params(axis="x", length=0)
    S.rand_line(ax, "h", where="start")
    ax.set_ylabel(gap_axis_label())
    milli(ax)
    sf[1].suptitle("(b) Junk pool, clean test", x=0.02, ha="left", fontsize=S.FONT_PT)
    return S.save_paper(fig, "P3_tlearn")


# ------------------------------------------------------------------------------------------ Table 1 v2
def table1_v2(D):
    t1 = pd.read_csv("results/tables/table1.csv")
    rows = []
    for _, r in t1.iterrows():
        m = r["method"]
        rec = r.to_dict()
        if m in ("base", "ai2-sft"):
            rec.update(cb_gap=np.nan, cb_k=np.nan, equiv=np.nan)
        elif m == "rand":
            rec.update(cb_gap=0.0, cb_k=np.nan, equiv=1.0)
        elif m == "full":
            g = D.gaps("full", "cb_old", [0]) if False else None
            fr = D.main[(D.main.exp == "full")].set_index("seed")
            rec.update(cb_gap=fr.loc[0, "cb_old"] - D.rand.loc[0, "cb_old"], cb_k=np.nan, equiv=5.0)
        else:
            g = D.gaps(m, "cb_old", range(3))
            rec.update(cb_gap=g.mean(), cb_k=int((g < 0).sum()), equiv=float(D.equiv(r["diff_vs_rand"])))
        rows.append(rec)
    t = pd.DataFrame(rows)
    ref = t[t.method.isin(["base", "ai2-sft"])]
    t = pd.concat([ref, t[~t.method.isin(["base", "ai2-sft"])]], ignore_index=True)  # reference rows first, as in Table 1
    t.to_csv("results/tables/table1_v2.csv", index=False)
    name = {**LABEL, "full": "FULL (5$\\times$)$^\\dagger$", "base": "Base model", "ai2-sft": "AI2-SFT"}

    def sgn(v):
        return f"${v:+.4f}$".replace("+", "+").replace("-", "-")

    L = ["% Generated by scripts/figs_v2.py (Dec 6): Table 1 (scripts/paper_figures.py, M12) plus two columns.",
         "% Seeds 0-2 (FULL: seed 0). Cluster-bal. = mean of the 32 real clusters' losses on the old held-out set,",
         "% minus RAND (exploratory: chosen after these seeds were seen; the pre-set test is on seeds 5-9, Sec. X).",
         "% Equiv. data = the main-loss gap as RAND's data multiple, 3-anchor conversion (RAND 0.5F, F; FULL 5F).",
         "\\begin{tabular}{@{}l@{\\hspace{4pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{\\hspace{4.5pt}}r@{}}",
         "\\toprule",
         "Method & $\\Delta$ loss (k/3) & Cluster-bal. $\\Delta^\\ddagger$ (k/3) & Equiv. data & GSM8K & Math & IFEval & Code & Probe \\\\",
         "\\midrule"]
    for _, r in t.iterrows():
        m = r["method"]
        if m in ("base", "ai2-sft"):
            L.append(f"{name[m]} & -- & -- & -- & {r.gsm8k:.1f} & {r.genmath:.1f} & {r.ifeval:.1f} & {r.kodcode:.1f} & -- \\\\")
            if m == "ai2-sft":
                L.append("\\midrule")
            continue
        if m == "rand":
            L.append(f"RAND & {r.target_loss:.4f} & 0 & 1.00$\\times$ & {r.gsm8k:.1f} & {r.genmath:.1f} & {r.ifeval:.1f} & {r.kodcode:.1f} & 0\\% \\\\")
            continue
        if m == "full":
            L.append(f"{name[m]} & {sgn(r.diff_vs_rand)} & {sgn(r.cb_gap)} & 5$\\times$ (anchor) & {r.gsm8k:.1f} & {r.genmath:.1f} & "
                     f"{r.ifeval:.1f} & {r.kodcode:.1f} & 0\\% \\\\")
            L.append("\\midrule")
            continue
        L.append(f"{name[m]} & {sgn(r.diff_vs_rand)} ({int(r.seeds_better)}) & {sgn(r.cb_gap)} ({int(r.cb_k)}) & "
                 f"{r.equiv:.2f}$\\times$ & {r.gsm8k:.1f} & {r.genmath:.1f} & {r.ifeval:.1f} & {r.kodcode:.1f} & "
                 f"{r.overhead_share * 100:.0f}\\% \\\\")
        if m in ("static-e2h", "gold-ref"):
            L.append("\\midrule")
    if L[-1] == "\\midrule":
        L.pop()
    L += ["\\bottomrule", "\\end{tabular}"]
    with open("results/tables/table1_v2.tex", "w") as f:
        f.write("\n".join(L) + "\n")
    return ["results/tables/table1_v2.tex", "results/tables/table1_v2.csv"]


def main():
    D = Data()
    out = []
    S.setup("slide")
    out += [s1(D)]
    S.setup("slide")
    out += [s2(D)]
    S.setup("slide")
    out += [s3(D)]
    out += p1(D) + p2(D) + p3(D) + table1_v2(D)
    for p in out:
        print(p)


if __name__ == "__main__":
    main()
