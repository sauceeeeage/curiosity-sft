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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    args = ap.parse_args()
    style.setup()
    runs = finished_runs(args.exp)
    if not runs:
        raise SystemExit(f"no finished runs for {args.exp}")
    out = os.path.join("results", args.exp)
    os.makedirs(out, exist_ok=True)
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
