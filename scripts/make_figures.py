"""Make figures for an experiment from runs/ alone.

MVP (M1) figures:
- F1: target loss vs compute used (fraction of budget F), one line per method (mean over
  seeds; each seed thin), at every scoring round and the end.
- F2: each cluster's share of training examples over training progress, one panel per
  method (mean over seeds). Real clusters in light gray; NOISE and REPEAT highlighted.
- NOISE share by method over training progress (acceptance check 5).
Also writes the numbers behind each figure to results/<exp>/.

Usage: uv run python scripts/make_figures.py --exp mvp
"""

import argparse
import os

import numpy as np
import pandas as pd

from curiosity.analysis import style
from curiosity.analysis.load import (
    cluster_ids,
    finished_runs,
    probe_losses,
    selection,
    target_loss_curve,
    window_shares,
)

N_WINDOWS = 8  # one window per stretch between scoring rounds (rounds at r/8 of F)


def method_order(runs):
    order = list(style.METHOD_STYLE)
    present = sorted({r["method"] for r in runs}, key=lambda m: order.index(m) if m in order else 99)
    return present


def fig_target_loss(runs, exp, out_csv):
    plt = style.plt
    rows = []
    for r in runs:
        df = target_loss_curve(r)
        df["method"], df["seed"] = r["method"], r["seed"]
        rows.append(df)
    data = pd.concat(rows)
    data.to_csv(out_csv, index=False)
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.3))
    ends = []
    for m in method_order(runs):
        st = style.METHOD_STYLE[m]
        d = data[data["method"] == m]
        for _, g in d.groupby("seed"):
            ax.plot(g["frac_budget"], g["target_loss"], color=st["color"], ls=st["ls"], lw=0.6,
                    alpha=0.35)
        mean = d.groupby("round").agg(x=("frac_budget", "mean"), y=("target_loss", "mean"))
        ax.plot(mean["x"], mean["y"], color=st["color"], ls=st["ls"], lw=1.3, marker="o", ms=2.5,
                label=st["label"])
        ends.append((mean["x"].iloc[-1], mean["y"].iloc[-1], st["label"], st["color"]))
    lo, hi = data["target_loss"].min(), data["target_loss"].max()
    style.direct_labels(ax, ends, min_gap=(hi - lo) * 0.07)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("Compute used (fraction of budget F)")
    ax.set_ylabel("Target loss (held-out)")
    ax.legend(loc="upper right", handlelength=2.2)
    return style.save(fig, f"{exp}_f1_target_loss")


def shares_by_method(runs, n_clusters):
    out = {}
    for m in method_order(runs):
        mats = [window_shares(selection(r), N_WINDOWS, n_clusters) for r in runs if r["method"] == m]
        out[m] = (np.mean(mats, axis=0), mats)
    return out


def fig_cluster_share(runs, exp, shares, ids, out_csv):
    plt = style.plt
    methods = list(shares)
    x = (np.arange(N_WINDOWS) + 0.5) / N_WINDOWS
    n_clusters = shares[methods[0]][0].shape[1]
    rows = []
    for m, (mean, _) in shares.items():
        for w in range(N_WINDOWS):
            for c in range(n_clusters):
                rows.append({"method": m, "window": w, "progress_mid": x[w], "cluster": c,
                             "share": mean[w, c]})
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    ymax = max(mean.max() for mean, _ in shares.values()) * 1.12
    fig, axes = plt.subplots(1, len(methods), figsize=(style.FULL_W, 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        mean = shares[m][0]
        for c in range(n_clusters):
            if c in (ids["noise"], ids["repeat"]):
                continue
            ax.plot(x, mean[:, c], **style.OTHER_CLUSTER)
        ends = []
        for key in ("noise", "repeat"):
            st = style.PLANTED_STYLE[key]
            ax.plot(x, mean[:, ids[key]], color=st["color"], ls=st["ls"], lw=st["lw"],
                    label=st["label"])
            ends.append((x[-1], mean[-1, ids[key]], st["label"], st["color"]))
        style.direct_labels(ax, ends, min_gap=ymax * 0.09)
        ax.axhline(ids["pool_share_planted"], color=style.INK2, lw=0.6, ls=":")
        ax.set_title(style.METHOD_STYLE[m]["label"], pad=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Training progress (fraction of F)")
    axes[0].set_ylabel("Share of examples in window")
    axes[0].plot([], [], **style.OTHER_CLUSTER, label="real clusters")
    axes[0].plot([], [], color=style.INK2, lw=0.6, ls=":", label="pool share of NOISE/REPEAT")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 1.0))
    return style.save(fig, f"{exp}_f2_cluster_share")


def fig_noise_share(runs, exp, shares, ids, out_csv):
    plt = style.plt
    x = (np.arange(N_WINDOWS) + 0.5) / N_WINDOWS
    rows = []
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.0))
    ends = []
    for m, (mean, mats) in shares.items():
        st = style.METHOD_STYLE[m]
        for s_i, mat in enumerate(mats):
            ax.plot(x, mat[:, ids["noise"]], color=st["color"], ls=st["ls"], lw=0.6, alpha=0.35)
            for w in range(N_WINDOWS):
                rows.append({"method": m, "seed_idx": s_i, "window": w, "noise_share": mat[w, ids["noise"]]})
        ax.plot(x, mean[:, ids["noise"]], color=st["color"], ls=st["ls"], lw=1.3, marker="o",
                ms=2.5, label=st["label"])
        ends.append((x[-1], mean[-1, ids["noise"]], st["label"], st["color"]))
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    n_clusters = next(iter(shares.values()))[0].shape[1]
    for yref, txt in [(ids["pool_share_planted"], "pool share"),
                      (1.0 / n_clusters, f"uniform over clusters (1/{n_clusters})")]:
        ax.axhline(yref, color=style.INK2, lw=0.6, ls=":")
        ax.annotate(txt, xy=(0.01, yref), xytext=(0, 2), textcoords="offset points",
                    fontsize=6, color=style.INK2, va="bottom")
    ymax = max(m[0][:, ids["noise"]].max() for m in shares.values())
    style.direct_labels(ax, ends, min_gap=ymax * 0.08)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, None)
    ax.set_xlabel("Training progress (fraction of F)")
    ax.set_ylabel("NOISE share of examples")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=2.2)
    return style.save(fig, f"{exp}_noise_share")


# ---------------------------------------------------------------- Exp 1a (M3) figures
# Only seeds 0-2 (the pre-set seeds, the same for every method) are drawn; seeds 3-4 of
# four methods are reported in results/exp1a/five_seeds.csv.

def round_curves(runs):
    """Target loss at rounds 0-7 (fixed 500-example subset) per run, plus the difference to
    RAND's same seed at the same round. Rounds fall at r/8 of F for every method."""
    rows = []
    for r in runs:
        df = target_loss_curve(r)
        df = df[~df["final"]]
        df["method"], df["seed"] = r["method"], r["seed"]
        rows.append(df)
    d = pd.concat(rows)
    ref = d[d["method"] == "rand"].set_index(["seed", "round"])["target_loss"]
    d["diff_vs_rand"] = d["target_loss"].to_numpy() - ref.reindex(
        list(zip(d["seed"], d["round"]))).to_numpy()
    return d


def fig_exp1a_f1(runs, exp, out_dir):
    """F1: (a) target loss vs compute, (b) the same minus RAND (same seed), (c) final
    full-held-out target loss minus RAND, per seed."""
    plt = style.plt
    d = round_curves(runs)
    d.to_csv(os.path.join(out_dir, "f1_round_curves.csv"), index=False)
    fin = pd.DataFrame([{"method": r["method"], "seed": r["seed"],
                         "target_loss": r["summary"]["final_target_loss"]} for r in runs])
    ref = fin[fin["method"] == "rand"].set_index("seed")["target_loss"]
    fin["diff_vs_rand"] = fin["target_loss"] - fin["seed"].map(ref)
    fin.to_csv(os.path.join(out_dir, "f1_final_vs_rand.csv"), index=False)
    methods = method_order(runs)
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.25),
                             gridspec_kw={"width_ratios": [1, 1, 1.0], "wspace": 0.62})
    for m in methods:
        st = style.METHOD_STYLE[m]
        g = d[d["method"] == m].groupby("round").agg(x=("frac_budget", "mean"),
                                                     y=("target_loss", "mean"),
                                                     dy=("diff_vs_rand", "mean"))
        axes[0].plot(g["x"], g["y"], color=st["color"], ls=st["ls"], lw=1.0, label=st["label"])
        if m != "rand":
            axes[1].plot(g["x"], g["dy"], color=st["color"], ls=st["ls"], lw=1.1, marker="o", ms=2)
    axes[1].axhline(0, color=style.INK, lw=0.8, ls=style.METHOD_STYLE["rand"]["ls"])
    axes[0].set_ylabel("Target loss (held-out subset)")
    axes[1].set_ylabel("Target loss minus RAND")
    for ax in axes[:2]:
        ax.set_xlabel("Compute used (fraction of F)")
        ax.set_xlim(-0.02, 0.9)
    axes[0].set_title("(a) Target loss", loc="left", pad=3)
    axes[1].set_title("(b) Minus RAND (same seed)", loc="left", pad=3)
    # (c) final full-set loss minus RAND: one dot per seed, a bar for the mean
    ax = axes[2]
    order = (fin[fin["method"] != "rand"].groupby("method")["diff_vs_rand"].mean()
             .sort_values(ascending=False).index.tolist())
    for i, m in enumerate(order):
        st = style.METHOD_STYLE[m]
        v = fin.loc[fin["method"] == m, "diff_vs_rand"].to_numpy()
        ax.plot([v.mean(), v.mean()], [i - 0.32, i + 0.32], color=st["color"], lw=2.0,
                solid_capstyle="round")
        ax.scatter(v, np.full(len(v), i), s=9, color=st["color"], edgecolors="white",
                   linewidths=0.5, zorder=3)
    ax.axvline(0, color=style.INK, lw=0.8, ls=style.METHOD_STYLE["rand"]["ls"])
    ax.set_yticks(range(len(order)), [style.METHOD_STYLE[m]["label"] for m in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Final loss minus RAND (right = worse)")
    ax.set_title("(c) End of run, full held-out set", loc="left", pad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=10,
               bbox_to_anchor=(0.5, 0.98), handlelength=2.0, columnspacing=1.0)
    return style.save(fig, f"{exp}_f1_target_loss")


def difficulty_by_window(runs, ids, n_clusters):
    """Human-likeness inset: share-weighted round-0 (base-model) probe loss of the real
    clusters trained on in each progress window, i.e. how hard the chosen data was."""
    rows = []
    for r in runs:
        sc = probe_losses(r)
        base = sc[(sc["round"] == 0)].set_index("cluster")["probe_loss"]
        sh = window_shares(selection(r), N_WINDOWS, n_clusters)[:, ids["real"]]
        sh = sh / sh.sum(axis=1, keepdims=True)
        diff = sh @ base.reindex(ids["real"]).to_numpy()
        for w in range(N_WINDOWS):
            rows.append({"method": r["method"], "seed": r["seed"], "window": w,
                         "progress_mid": (w + 0.5) / N_WINDOWS, "chosen_difficulty": diff[w]})
    return pd.DataFrame(rows)


def share_panels(axes, shares, methods, ids, ymax, label_planted=True):
    x = (np.arange(N_WINDOWS) + 0.5) / N_WINDOWS
    n_clusters = shares[methods[0]][0].shape[1]
    for ax, m in zip(axes, methods):
        mean = shares[m][0]
        for c in range(n_clusters):
            if c not in (ids["noise"], ids["repeat"]):
                ax.plot(x, mean[:, c], **style.OTHER_CLUSTER)
        ends = []
        for key in ("noise", "repeat"):
            st = style.PLANTED_STYLE[key]
            ax.plot(x, mean[:, ids[key]], color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
            ends.append((x[-1], mean[-1, ids[key]], st["label"], st["color"]))
        if label_planted:
            style.direct_labels(ax, ends, min_gap=ymax * 0.09)
        ax.axhline(ids["pool_share_planted"], color=style.INK2, lw=0.6, ls=":")
        ax.set_title(style.METHOD_STYLE[m]["label"], pad=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, ymax)


def fig_exp1a_f2(runs, exp, shares, ids, best, out_dir):
    """F2: cluster shares over training for RAND, HIGH-LOSS and the best measure, NOISE and
    REPEAT highlighted, plus the human-likeness inset (difficulty of the chosen data)."""
    plt = style.plt
    methods = ["rand", "high-loss", best]
    n_clusters = shares[methods[0]][0].shape[1]
    diff = difficulty_by_window([r for r in runs], ids, n_clusters)
    diff.to_csv(os.path.join(out_dir, "f2_chosen_difficulty.csv"), index=False)
    ymax = max(shares[m][0].max() for m in methods) * 1.12
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL_W, 2.0),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.05], "wspace": 0.3})
    share_panels(axes[:3], shares, methods, ids, ymax)
    for ax in axes[1:3]:
        ax.tick_params(labelleft=False)
    axes[0].set_ylabel("Share of examples in window")
    fig.supxlabel("Training progress (fraction of budget F)", fontsize=8, color=style.INK2, y=-0.06)
    pos = axes[3].get_position()  # extra room for the inset panel's own y axis
    axes[3].set_position([pos.x0 + 0.075, pos.y0, pos.width - 0.075, pos.height])
    axes[0].plot([], [], **style.OTHER_CLUSTER, label="32 real clusters")
    axes[0].plot([], [], color=style.INK2, lw=0.6, ls=":", label="pool share of NOISE / REPEAT (2%)")
    # inset panel: difficulty of the chosen data (all methods in f2_chosen_difficulty.csv)
    ax = axes[3]
    for m in methods:
        st = style.METHOD_STYLE[m]
        g = diff[diff["method"] == m].groupby("progress_mid")["chosen_difficulty"].mean()
        ax.plot(g.index, g.to_numpy(), color=st["color"], ls=st["ls"], lw=1.3, label=st["label"])
    ax.set_title("Difficulty of chosen data", pad=3)
    ax.set_ylabel("Base-model loss")
    ax.set_xlim(0, 1)
    shown = diff.loc[diff["method"].isin(methods)].groupby(["method", "progress_mid"])["chosen_difficulty"].mean()
    lo, hi = shown.min(), shown.max()
    ax.set_ylim(lo - 0.75 * (hi - lo), hi + 0.08 * (hi - lo))  # room for the legend below the lines
    ax.set_xticks([0, 0.5, 1.0])
    ax.legend(loc="lower right", fontsize=6.5, handlelength=1.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.42, 0.99))
    return style.save(fig, f"{exp}_f2_cluster_share")


def fig_exp1a_all_shares(runs, exp, shares, ids):
    """Appendix: cluster shares over training for every Exp 1a method."""
    plt = style.plt
    methods = method_order(runs)
    ymax = max(shares[m][0].max() for m in methods) * 1.08
    fig, axes = plt.subplots(2, 5, figsize=(style.FULL_W, 3.4), sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0.35, "wspace": 0.12})
    share_panels(axes.ravel(), shares, methods, ids, ymax, label_planted=False)
    for ax in axes[1]:
        ax.set_xlabel("Progress (fraction of F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share in window")
    axes[0, 0].plot([], [], **style.OTHER_CLUSTER, label="real clusters")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.97))
    return style.save(fig, f"{exp}_a_cluster_share_all")


def fig_exp1a_planted(runs, exp, shares, ids, out_csv):
    """Appendix: NOISE and REPEAT shares over training for every Exp 1a method."""
    plt = style.plt
    x = (np.arange(N_WINDOWS) + 0.5) / N_WINDOWS
    n_clusters = next(iter(shares.values()))[0].shape[1]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.1), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, key in zip(axes, ("noise", "repeat")):
        for m, (mean, mats) in shares.items():
            st = style.METHOD_STYLE[m]
            ax.plot(x, mean[:, ids[key]], color=st["color"], ls=st["ls"], lw=1.1, marker="o",
                    ms=2, label=st["label"])
            for s_i, mat in enumerate(mats):
                for w in range(N_WINDOWS):
                    rows.append({"cluster": key, "method": m, "seed_idx": s_i, "window": w,
                                 "share": mat[w, ids[key]]})
        for yref, txt in [(ids["pool_share_planted"], "pool share (2%)"),
                          (1.0 / n_clusters, f"uniform over clusters (1/{n_clusters})")]:
            ax.axhline(yref, color=style.INK2, lw=0.6, ls=":")
            ax.annotate(txt, xy=(0.01, yref), xytext=(0, 2), textcoords="offset points",
                        fontsize=6, color=style.INK2, va="bottom")
        ax.set_title(style.PLANTED_STYLE[key]["label"], pad=3)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Training progress (fraction of F)")
    axes[0].set_ylabel("Share of examples in window")
    axes[0].set_ylim(0, None)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.97), handlelength=2.0, columnspacing=1.0)
    return style.save(fig, f"{exp}_a_planted_share")


def exp1a_figures(exp, out):
    import json

    runs = [r for r in finished_runs(exp) if r["seed"] in (0, 1, 2)]
    ids = cluster_ids(runs[0]["cfg"])
    n_clusters = ids["repeat"] + 1
    shares = shares_by_method(runs, n_clusters)
    best = json.load(open(os.path.join(out, "best_measure.json")))["best"]
    paths = fig_exp1a_f1(runs, exp, out)
    paths += fig_exp1a_f2(runs, exp, shares, ids, best, out)
    paths += fig_exp1a_all_shares(runs, exp, shares, ids)
    paths += fig_exp1a_planted(runs, exp, shares, ids, os.path.join(out, "planted_share.csv"))
    rows = [{"method": m, "window": w, "cluster": c, "share": mean[w, c]}
            for m, (mean, _) in shares.items() for w in range(N_WINDOWS) for c in range(n_clusters)]
    pd.DataFrame(rows).to_csv(os.path.join(out, "f2_cluster_share.csv"), index=False)
    print(f"{len(runs)} runs (seeds 0-2)")
    print("\n".join(paths))


def exp1b_figures(out):
    """A1 (PLAN §13): Exp 1b, loss vs correctness. (a) target loss minus RAND vs compute for
    the solve-rate measures and their loss-based parents; (b) share of training on the 9
    verifiable clusters over training; (c) solve rate on the verifiable probes by round.
    Reads results/exp1b/*.csv written by scripts/m4_results.py for (b) and (c)."""
    plt = style.plt
    runs = [r for exp, ms in [("exp1a", ["rand", "lp-rel", "gold-ref"]), ("exp1b", ["lp-solve", "gold-solve"])]
            for r in finished_runs(exp) if r["method"] in ms and r["seed"] in (0, 1, 2)]
    d = round_curves(runs)
    d.to_csv(os.path.join(out, "a1_round_curves.csv"), index=False)
    vsh = pd.read_csv(os.path.join(out, "verifiable_share.csv"))
    vsh = vsh[vsh["window"] != "whole_run"].astype({"window": int})
    solve = pd.read_csv(os.path.join(out, "solve_rates.csv"))
    methods = [m for m in ["rand", "lp-rel", "lp-solve", "gold-ref", "gold-solve"] if m in {r["method"] for r in runs}]
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.1), gridspec_kw={"wspace": 0.55})
    for m in methods:
        st = style.METHOD_STYLE[m]
        kw = {"color": st["color"], "ls": st["ls"], "lw": 1.1}
        g = d[d["method"] == m].groupby("round").agg(x=("frac_budget", "mean"), dy=("diff_vs_rand", "mean"))
        if m != "rand":
            axes[0].plot(g["x"], g["dy"], marker="o", ms=2, label=st["label"], **kw)
        v = vsh[vsh["method"] == m].groupby("window")["share"].mean()
        axes[1].plot((v.index + 0.5) / N_WINDOWS, 100 * v.to_numpy(), label=st["label"], **kw)
        sv = solve[(solve["method"] == m) & ~solve["final"]].groupby("round")["solve_all"].mean()
        if len(sv):
            fin = solve[(solve["method"] == m) & solve["final"]]["solve_all"].mean()
            axes[2].plot(list(sv.index) + [len(sv)], 100 * np.r_[sv.to_numpy(), fin], marker="o", ms=2, **kw)
    axes[0].axhline(0, color=style.INK, lw=0.8, ls=style.METHOD_STYLE["rand"]["ls"])
    axes[0].set_xlabel("Compute used (fraction of F)")
    axes[0].set_ylabel("Target loss minus RAND")
    axes[0].set_title("(a) Target loss vs RAND", loc="left", pad=3)
    axes[1].set_xlabel("Training progress (fraction of F)")
    axes[1].set_ylabel("Verifiable clusters (% of examples)")
    axes[1].set_title("(b) Verifiable clusters", loc="left", pad=3)
    n_r = int(solve.loc[~solve["final"], "round"].max()) if len(solve) else 7
    axes[2].set_xticks(range(n_r + 2), [str(i) for i in range(n_r + 1)] + ["end"])
    axes[2].set_xlabel("Scoring round")
    axes[2].set_ylabel("Solve rate, 144 solve probes (%)")
    axes[2].set_title("(c) Solve rate", loc="left", pad=3)
    h, lab = axes[1].get_legend_handles_labels()  # every method draws in (b)
    fig.legend(h, lab, loc="lower center", ncol=len(lab), bbox_to_anchor=(0.5, 0.98),
               handlelength=2.6, columnspacing=1.2)
    paths = style.save(fig, "exp1b_a1_loss_vs_correctness")
    print("\n".join(paths))


def exp2_figures(out):
    """F3 (PLAN §13): Exp 2 order replay of WC-Count's data. (a) mean base-model loss of
    the examples trained in each eighth of training, per order (what each order does);
    (b) target loss minus the original replay over training (same seed); (c) final
    full-held-out loss minus the original replay, one dot per seed, incl. the constant-LR
    arm. Reads results/exp2/*.csv written by scripts/m6_results.py for (a)."""
    plt = style.plt
    orders = ["order-original", "order-shuffled", "order-reversed", "order-easy-to-hard"]
    runs = [r for r in finished_runs("exp2") if r["method"] in orders]
    crun = finished_runs("exp2-constlr")
    diff = pd.read_csv(os.path.join(out, "difficulty.csv"))
    rows = []
    for r in runs:
        df = target_loss_curve(r)
        df = df[~df["final"]].assign(method=r["method"], seed=r["seed"])
        # replays charge training only, so this is the fraction of training done
        df["progress"] = df["charged_flops"] / r["summary"]["charged_flops"]
        rows.append(df)
    d = pd.concat(rows)
    ref = d[d["method"] == "order-original"].set_index(["seed", "round"])["target_loss"]
    d["diff"] = d["target_loss"].to_numpy() - ref.reindex(list(zip(d["seed"], d["round"]))).to_numpy()
    d.to_csv(os.path.join(out, "f3_round_curves.csv"), index=False)
    fin = pd.DataFrame([{"arm": r["method"] + ("+const-lr" if r in crun else ""), "seed": r["seed"],
                         "loss": r["summary"]["final_target_loss"]} for r in runs + crun])
    base = fin[fin["arm"] == "order-original"].set_index("seed")["loss"]
    fin["diff"] = fin["loss"] - fin["seed"].map(base)
    fin.to_csv(os.path.join(out, "f3_final_vs_original.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.25),
                             gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1, 1.05]})
    handles = []
    for m in orders:
        st = style.METHOD_STYLE[m]
        kw = {"color": st["color"], "ls": st["ls"], "lw": 1.1}
        g = diff[diff["arm"] == m].groupby("window")["base_loss"].mean()
        if g.empty:
            continue
        x = (g.index + 0.5) / N_WINDOWS
        handles += axes[0].plot(x, g.to_numpy(), label=st["label"], **kw)
        if m != "order-original":
            c = d[d["method"] == m].groupby("round")[["progress", "diff"]].mean()
            axes[1].plot(c["progress"], c["diff"], marker="o", ms=2, **kw)
    # legend above the panels (the three near-identical orders overlap, so no direct labels)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=2.6, columnspacing=1.6)
    axes[1].axhline(0, color=style.INK, lw=0.8)
    axes[0].set_xlabel("Training progress")
    axes[0].set_ylabel("Base-model loss")
    axes[0].set_title("(a) Difficulty of trained data", loc="left", pad=3)
    axes[1].set_xlabel("Training progress")
    axes[1].set_ylabel("Main-test loss minus original")
    axes[1].set_title("(b) Minus original, per round", loc="left", pad=3)
    ax = axes[2]
    arms = [a for a in orders[1:] + ["order-original+const-lr", "order-shuffled+const-lr"] if a in set(fin["arm"])]
    names = {"order-shuffled": "shuffled", "order-reversed": "reversed", "order-easy-to-hard": "easy-to-hard",
             "order-original+const-lr": "original,\nconst. LR", "order-shuffled+const-lr": "shuffled,\nconst. LR"}
    for i, a in enumerate(arms):
        v = fin.loc[fin["arm"] == a, "diff"].to_numpy()
        col = style.METHOD_STYLE[a.replace("+const-lr", "")]["color"] if "const" not in a else style.INK2
        ax.plot([v.mean(), v.mean()], [i - 0.32, i + 0.32], color=col, lw=2.0, solid_capstyle="round")
        ax.scatter(v, np.full(len(v), i), s=9, color=col, edgecolors="white", linewidths=0.5, zorder=3)
    ax.axvline(0, color=style.INK, lw=0.8)
    ax.set_yticks(range(len(arms)), [names[a] for a in arms])
    ax.set_ylim(-0.6, len(arms) - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Final loss minus original (right = worse)")
    ax.set_title("(c) End of run, full held-out set", loc="left", pad=3)
    for a_ in axes[:2]:
        a_.set_xlim(-0.02, 1.02)
    paths = style.save(fig, "exp2_f3_order")
    print("\n".join(paths))


def exp3_figures(out):
    """F4 (PLAN §13): Exp 3 teachers. Target loss minus RAND (same seed), one dot per seed
    and a bar for the mean: (a) primary view, equal charged FLOPs (full held-out set);
    (b) wall-clock-matched view, at RAND's total charged GPU time (read off each run's
    curve; rule in scripts/m7_results.py). Reads results/exp3/views.csv."""
    plt = style.plt
    v = pd.read_csv(os.path.join(out, "views.csv"))
    rows = []
    for view in ("primary", "wallclock"):
        base = v[v["method"] == "rand"].set_index("seed")[view]
        for _, r in v[v["method"] != "rand"].iterrows():
            rows.append({"view": view, "method": r["method"], "seed": r["seed"],
                         "diff_vs_rand": r[view] - base[r["seed"]]})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out, "f4_vs_rand.csv"), index=False)
    order = ["t-llm", "t-llm-blind", "wc-count", "t-excess", "t-learn"]
    labels = {m: ("SELF (WC-Count)" if m == "wc-count" else style.METHOD_STYLE[m]["label"]) for m in order}
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 1.75), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    lo, hi = d["diff_vs_rand"].min(), d["diff_vs_rand"].max()
    pad = 0.06 * (hi - lo)
    for ax, view, title in zip(axes, ("primary", "wallclock"),
                               ("(a) Equal compute (charged FLOPs)", "(b) Equal time (RAND's charged GPU time)")):
        for i, m in enumerate(order):
            st = style.METHOD_STYLE[m]
            g = d[(d["view"] == view) & (d["method"] == m)].sort_values("seed")
            x = g["diff_vs_rand"].to_numpy()
            ax.plot([x.mean(), x.mean()], [i - 0.32, i + 0.32], color=st["color"], lw=2.0,
                    solid_capstyle="round")
            # seeds 0, 1, 2 slightly below, on and above the row, so equal values stay visible
            ax.scatter(x, i + 0.16 * (g["seed"].to_numpy() - 1), s=9, color=st["color"],
                       edgecolors="white", linewidths=0.5, zorder=3)
        ax.axvline(0, color=style.INK, lw=0.8, ls=style.METHOD_STYLE["rand"]["ls"])
        ax.set_xlim(lo - pad, hi + pad)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Target loss minus RAND (right = worse)")
        ax.set_title(title, loc="left", pad=3)
    axes[0].set_yticks(range(len(order)), [labels[m] for m in order])
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    paths = style.save(fig, "exp3_f4_teachers")
    print("\n".join(paths))


def m5_figures(out):
    """A2 (PLAN §13): full FT vs LoRA. (a) LoRA and (b) full FT: target loss on the 500-example
    subset vs compute (mean over seeds 0-1); (c) final full-set target loss minus RAND (same
    seed and mode), one dot per seed (open = LoRA, filled = full FT) and a bar for the mean.
    Reads results/m5/a2_round_curves.csv and per_run.csv (scripts/m5_results.py)."""
    plt = style.plt
    d = pd.read_csv(os.path.join(out, "a2_round_curves.csv"))
    pr = pd.read_csv(os.path.join(out, "per_run.csv"))
    methods = [m for m in ("rand", "lp-rel", "wc-count") if m in set(d["method"])]
    # (a) and (b) share the y-axis and sit close; (c) gets a wide gap for its row labels.
    fig = plt.figure(figsize=(style.FULL_W, 2.1))
    outer = fig.add_gridspec(1, 2, width_ratios=[2, 1.0], wspace=0.62)
    inner = outer[0].subgridspec(1, 2, wspace=0.10)
    a0 = fig.add_subplot(inner[0])
    axes = [a0, fig.add_subplot(inner[1], sharey=a0), fig.add_subplot(outer[1])]
    for ax, mode, title in ((axes[0], "lora", "(a) LoRA"), (axes[1], "full", "(b) Full fine-tuning")):
        for m in methods:
            st = style.METHOD_STYLE[m]
            g = d[(d["mode"] == mode) & (d["method"] == m)].groupby("round").agg(
                x=("frac_budget", "mean"), y=("target_loss", "mean"))
            if len(g):
                ax.plot(g["x"], g["y"], color=st["color"], ls=st["ls"], lw=1.1, label=st["label"])
        ax.set_xlim(-0.02, 0.9)
        ax.set_title(title, loc="left", pad=3)
    axes[0].set_xlabel("Compute used (fraction of F)")  # one label, centered under (a) and (b)
    axes[0].xaxis.set_label_coords(1.05, -0.15)  # axes fraction; matches (c)'s label height
    axes[0].set_ylabel("Main-test loss (held-out subset)")
    plt.setp(axes[1].get_yticklabels(), visible=False)
    ax = axes[2]
    ref = pr[pr["method"] == "rand"].set_index(["mode", "seed"])["target_loss"]
    rows = [(m, mode) for m in methods if m != "rand" for mode in ("lora", "full")]
    ticks = []
    for i, (m, mode) in enumerate(rows):
        st = style.METHOD_STYLE[m]
        g = pr[(pr["method"] == m) & (pr["mode"] == mode)]
        v = np.array([t - ref.get((mode, s), np.nan) for t, s in zip(g["target_loss"], g["seed"])])
        v = v[~np.isnan(v)]
        ticks.append(f"{st['label']}, {'LoRA' if mode == 'lora' else 'full FT'}")
        if not len(v):
            continue
        ax.plot([v.mean(), v.mean()], [i - 0.3, i + 0.3], color=st["color"], lw=2.0, solid_capstyle="round")
        ax.scatter(v, np.full(len(v), i), s=12, zorder=3, linewidths=0.9,
                   facecolors="white" if mode == "lora" else st["color"], edgecolors=st["color"])
    ax.axvline(0, color=style.INK, lw=0.8, ls=style.METHOD_STYLE["rand"]["ls"])
    ax.set_yticks(range(len(rows)), ticks)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Final loss minus RAND (right = worse)")
    ax.set_title("(c) End of run, same mode", loc="left", pad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.37, 0.98), handlelength=2.0, columnspacing=1.2)
    paths = style.save(fig, "m5_a2_full_vs_lora")
    print("\n".join(paths))


def joint_figures(out):
    """M8 J1 (decision 35.4, descriptive): val loss over training, macro and per domain, for pg's
    domain sequence (a), the same counts shuffled (b) and the natural mix without noise (the J2
    control), one line per seed. pg is a learning-progress (prediction-gain) signal, so it takes the
    LP-rel hue; the shuffled order is the same hue dashed (Exp 2's convention for the same data in
    another order); natural is the natural-mix baseline, drawn like RAND. Steps 0-100 are left out
    (loss 10.9 at step 0 would flatten the rest). Reads results/joint/curves.csv (scripts/m8_results.py)."""
    plt = style.plt
    c = pd.read_csv(os.path.join(out, "curves.csv"))
    c = c[c["step"] >= 200]
    lp = style.METHOD_STYLE["lp-rel"]["color"]
    arms = [("j1a", "(a) pg's order", lp, "-"), ("j1b", "(b) pg's counts, shuffled", lp, (0, (4, 1.5))),
            ("natural", "natural mix (no noise)", style.INK, style.METHOD_STYLE["rand"]["ls"])]
    panels = [("val_real_macro", "Macro (7 domains)")] + [(f"val_{d}", d) for d in
                                                          ["commoncrawl", "c4", "github", "books", "arxiv", "wikipedia", "stackexchange"]]
    seed_marker = {"1337": None, "1338": "o"}  # seed 1338 gets open circles at each evaluation
    fig, axes = plt.subplots(2, 4, figsize=(style.FULL_W, 3.3), sharex=True)
    for ax, (col, title) in zip(axes.flat, panels):
        for prefix, label, color, ls in arms:
            for k, (run, g) in enumerate(c[c["run"].str.match(rf"^{prefix}_s\d+$")].groupby("run")):
                ax.plot(g["step"], g[col], color=color, ls=ls, lw=0.9, marker=seed_marker[run.rsplit("_s", 1)[1]],
                        ms=2.6, mfc="white", mew=0.7, label=label if k == 0 else None)
        ax.set_title(title, loc="left", pad=2)
        ax.set_xticks([500, 1000, 1500])
    for ax in axes[1]:
        ax.set_xlabel("Step")
    axes[0, 0].set_ylabel("Val loss")
    axes[1, 0].set_ylabel("Val loss")
    h, lab = axes[0, 0].get_legend_handles_labels()
    for s, m in seed_marker.items():
        h.append(plt.Line2D([], [], color=style.INK, lw=0.9, marker=m, ms=2.6, mfc="white", mew=0.7))
        lab.append(f"seed {s}")
    fig.legend(h, lab, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, 0.98),
               handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    paths = style.save(fig, "m8_j1_per_domain")
    print("\n".join(paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    args = ap.parse_args()
    style.setup()
    out = os.path.join("results", args.exp)
    os.makedirs(out, exist_ok=True)
    if args.exp == "exp1a":
        return exp1a_figures(args.exp, out)
    if args.exp == "exp1b":
        return exp1b_figures(out)
    if args.exp == "exp2":
        return exp2_figures(out)
    if args.exp == "exp3":
        return exp3_figures(out)
    if args.exp == "m5":
        return m5_figures(out)
    if args.exp == "joint":
        return joint_figures(out)
    runs = finished_runs(args.exp)
    if not runs:
        raise SystemExit(f"no finished runs for {args.exp}")
    ids = cluster_ids(runs[0]["cfg"])
    n_clusters = ids["repeat"] + 1
    shares = shares_by_method(runs, n_clusters)
    paths = fig_target_loss(runs, args.exp, os.path.join(out, "f1_target_loss.csv"))
    paths += fig_cluster_share(runs, args.exp, shares, ids, os.path.join(out, "f2_cluster_share.csv"))
    paths += fig_noise_share(runs, args.exp, shares, ids, os.path.join(out, "noise_share.csv"))
    print(f"{len(runs)} runs: {[(r['method'], r['seed']) for r in runs]}")
    print("\n".join(paths))


if __name__ == "__main__":
    main()
