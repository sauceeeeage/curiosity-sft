"""Overnight Dec 6, analysis C (follow-ups after Exp 3; exploratory, CPU only, logged numbers only):
small clusters.

For each of the 32 real clusters (main pool): its share of the pool, its number of held-out test
examples, the share of training examples each method gave it (selection.jsonl, mean over seeds),
and each method's per-cluster final loss gap to RAND (full held-out set, same seed, mean over seeds).

Defined before looking at any gap: "small clusters" = the third of the real clusters with the
smallest pool share (the 11 smallest of 32; ties by cluster id); "large clusters" = the 11 largest.
Methods: T-LEARN, WC-Count, T-EXCESS, UNIF (vs RAND); main-pool seeds that existed before tonight
(0-4; T-EXCESS 0-2).

Questions: (1) how much of each method's cluster-balanced gain comes from the small clusters
(their summed per-cluster gap / 32, against the whole cluster-balanced gap); (2) is T-LEARN's gain
on the small clusters bigger than UNIF's for a similar amount of extra training on them (extra
training = log2 of examples on the cluster vs RAND's); (3) did T-LEARN lose anything on the large
clusters it gave fewer examples to than RAND did?

Outputs: results/overnight/small_clusters.csv (per cluster), small_clusters_summary.csv,
small_clusters.md; figures/appendix/overnight_small_clusters.{pdf,png}.
Usage: uv run python scripts/overnight_small_clusters.py
"""

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis import style
from curiosity.analysis.load import _jsonl, finished_runs

OUT = "results/overnight"
METHODS = ["t-learn", "wc-count", "t-excess", "unif"]
POOL = "data/pools/main"


def per_run(r: dict, real: list[int], n: int) -> dict:
    ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("task") == "target_loss" and e["final"]][0]
    cl = np.array([c for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")) for c in s["clusters"]])
    cnt = np.bincount(cl, minlength=n)
    return {"loss": np.array([ev["per_cluster"][str(c)] for c in real]),
            "examples": cnt[real].astype(float), "share": cnt[real] / len(cl)}


def main():
    os.makedirs(OUT, exist_ok=True)
    man = json.load(open(os.path.join(POOL, "manifest.json")))
    real = man["cluster_ids"]["real"]
    pool = pd.read_parquet(os.path.join(POOL, "pool.parquet"), columns=["cluster"])["cluster"].to_numpy()
    n = int(pool.max()) + 1
    pshare = np.bincount(pool, minlength=n)[real] / len(pool)
    ev = pd.read_parquet(os.path.join(POOL, "eval.parquet"), columns=["cluster"])["cluster"]
    n_test = ev.value_counts().reindex(real).to_numpy()
    k = round(len(real) / 3)
    order = sorted(range(len(real)), key=lambda i: (pshare[i], real[i]))
    small = np.zeros(len(real), bool)
    small[order[:k]] = True
    large = np.zeros(len(real), bool)
    large[order[-k:]] = True

    runs = {}
    for exp in ("exp1a", "exp3"):
        for r in finished_runs(exp):
            if r["seed"] <= 4 and r["method"] in METHODS + ["rand"]:
                runs[(r["method"], r["seed"])] = per_run(r, real, n)
    tab = pd.DataFrame({"cluster": real, "pool_share": pshare, "test_examples": n_test,
                        "small": small, "large": large})
    rand_seeds = sorted(s for m, s in runs if m == "rand")
    tab["share_rand"] = np.mean([runs[("rand", s)]["share"] for s in rand_seeds], axis=0)
    summ = []
    for m in METHODS:
        seeds = sorted(s for mm, s in runs if mm == m and ("rand", s) in runs)
        gap = np.array([runs[(m, s)]["loss"] - runs[("rand", s)]["loss"] for s in seeds])  # [seed, cluster]
        lr_ex = np.array([np.log2(runs[(m, s)]["examples"] / runs[("rand", s)]["examples"]) for s in seeds])
        tab[f"share_{m}"] = np.mean([runs[(m, s)]["share"] for s in seeds], axis=0)
        tab[f"gap_{m}"] = gap.mean(0)
        tab[f"log2_examples_vs_rand_{m}"] = lr_ex.mean(0)
        macro = gap.mean(1)  # per seed: cluster-balanced gap
        from_small = gap[:, small].sum(1) / len(real)
        fewer_large = large & (lr_ex.mean(0) < 0)
        summ.append({
            "method": m, "seeds": len(seeds),
            "macro_gap": macro.mean(), "macro_k_below": int((macro < 0).sum()),
            "from_small": from_small.mean(), "from_rest": (macro - from_small).mean(),
            "share_from_small": from_small.mean() / macro.mean() if macro.mean() != 0 else np.nan,
            "from_small_k_below": int((from_small < 0).sum()),
            "small_mean_gap": gap[:, small].mean(), "small_gap_seed_min": gap[:, small].mean(1).min(),
            "small_gap_seed_max": gap[:, small].mean(1).max(),
            "small_log2_examples": lr_ex[:, small].mean(),
            "small_examples_ratio": float(2 ** lr_ex[:, small].mean()),
            "small_share": tab.loc[small, f"share_{m}"].sum(), "small_share_rand": tab.loc[small, "share_rand"].sum(),
            "gain_per_doubling_small": -gap[:, small].mean() / lr_ex[:, small].mean() if lr_ex[:, small].mean() > 0 else np.nan,
            "large_fewer_n": int(fewer_large.sum()),
            "large_fewer_mean_gap": gap[:, fewer_large].mean() if fewer_large.any() else np.nan,
            "large_fewer_k_above": int((gap[:, fewer_large].mean(1) > 0).sum()) if fewer_large.any() else 0,
            "large_fewer_log2_examples": lr_ex[:, fewer_large].mean() if fewer_large.any() else np.nan,
            "large_mean_gap": gap[:, large].mean(), "rest_mean_gap": gap[:, ~small].mean(),
            # dose-response: OLS slope of per-cluster gap on log2(examples vs RAND), seed means
            "slope_all": -np.polyfit(lr_ex.mean(0), gap.mean(0), 1)[0],
            "slope_small": -np.polyfit(lr_ex.mean(0)[small], gap.mean(0)[small], 1)[0],
        })
    tab.to_csv(f"{OUT}/small_clusters.csv", index=False)
    sm = pd.DataFrame(summ)
    sm.to_csv(f"{OUT}/small_clusters_summary.csv", index=False)
    figure(tab)

    lab = {m: style.METHOD_STYLE[m]["label"] for m in METHODS}
    f = lambda v, nd=4: f"{v:+.{nd}f}".replace("-", "−")  # noqa: E731
    L = ["## C. Small clusters", "",
         f"Small clusters (fixed before looking at the gaps) = the {k} real clusters with the smallest pool share "
         f"({100 * pshare[small].min():.2f}–{100 * pshare[small].max():.2f}% of the pool each, "
         f"{100 * pshare[small].sum():.1f}% together; {n_test[small].min()}–{n_test[small].max()} held-out test "
         f"examples each). Large clusters = the {k} largest ({100 * pshare[large].min():.2f}–{100 * pshare[large].max():.2f}% each). "
         "Per-cluster gaps are the final full-set per-cluster losses minus RAND's (same seed); the "
         "cluster-balanced gap is their mean over the 32 real clusters.", "",
         "### (1) How much of the cluster-balanced gain comes from small clusters", "",
         "| Method | Seeds | Cluster-balanced gap (k/n below RAND) | From the small third | From the other two thirds | Small third's part |",
         "|---|---|---|---|---|---|"]
    for _, r in sm.iterrows():
        L.append(f"| {lab[r['method']]} | {r['seeds']} | {f(r['macro_gap'])} ({r['macro_k_below']}/{r['seeds']}) | "
                 f"{f(r['from_small'])} ({r['from_small_k_below']}/{r['seeds']} below) | {f(r['from_rest'])} | "
                 f"{100 * r['share_from_small']:.0f}% |")
    L += ["", "### (2) Gain on small clusters vs extra training on them", "",
          "| Method | Training share on the small third (RAND) | Examples vs RAND on a small cluster (mean of log2, as a ratio) | Mean gap on small clusters (seed range) | Gain per doubling (mean gap ÷ mean log2) | Per-cluster slope, small third | Per-cluster slope, all 32 |",
          "|---|---|---|---|---|---|---|"]
    for _, r in sm.iterrows():
        L.append(f"| {lab[r['method']]} | {100 * r['small_share']:.1f}% ({100 * r['small_share_rand']:.1f}%) | "
                 f"{r['small_examples_ratio']:.2f}× | {f(r['small_mean_gap'])} ({f(r['small_gap_seed_min'])} to "
                 f"{f(r['small_gap_seed_max'])}) | {r['gain_per_doubling_small']:.4f} | {r['slope_small']:.4f} | {r['slope_all']:.4f} |")
    L += ["", "### (3) Large clusters given fewer examples than RAND", "",
          "| Method | Large clusters with fewer examples | Examples vs RAND there | Mean gap there (k/n seeds above RAND) | Mean gap on all large clusters |",
          "|---|---|---|---|---|"]
    for _, r in sm.iterrows():
        L.append(f"| {lab[r['method']]} | {r['large_fewer_n']} of {k} | {2 ** r['large_fewer_log2_examples']:.2f}× | "
                 f"{f(r['large_fewer_mean_gap'])} ({r['large_fewer_k_above']}/{r['seeds']}) | {f(r['large_mean_gap'])} |")
    L += ["", "### Per cluster (sorted by pool share; gap = method − RAND, mean over seeds)", "",
          "| Cluster | Pool share | Test ex. | RAND share | " + " | ".join(f"{lab[m]} share" for m in METHODS) + " | "
          + " | ".join(f"{lab[m]} gap" for m in METHODS) + " |",
          "|---" * (4 + 2 * len(METHODS)) + "|"]
    for i in order:
        r = tab.iloc[i]
        L.append(f"| {int(r['cluster'])}{' (small)' if r['small'] else ' (large)' if r['large'] else ''} | "
                 f"{100 * r['pool_share']:.2f}% | {int(r['test_examples'])} | {100 * r['share_rand']:.2f}% | "
                 + " | ".join(f"{100 * r[f'share_{m}']:.2f}%" for m in METHODS) + " | "
                 + " | ".join(f(r[f'gap_{m}']) for m in METHODS) + " |")
    L += ["", "Figure: `figures/appendix/overnight_small_clusters.pdf` (per-cluster gap vs examples relative to RAND)."]
    with open(f"{OUT}/small_clusters.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:30]))


def figure(tab: pd.DataFrame):
    import matplotlib.pyplot as plt

    style.setup()
    fig, axes = plt.subplots(1, 4, figsize=(style.FULL_W, 1.95), sharex=True, sharey=True, constrained_layout=True)
    for ax, m in zip(axes, METHODS):
        st = style.METHOD_STYLE[m]
        x, y, s = tab[f"log2_examples_vs_rand_{m}"], tab[f"gap_{m}"], tab["small"]
        ax.axhline(0, color=style.INK, lw=0.7, ls=(0, (4, 2)))
        ax.axvline(0, color=style.AXIS, lw=0.6)
        ax.scatter(x[s], y[s], s=14, color=st["color"], edgecolor="white", linewidth=0.4, label="small third", zorder=3)
        ax.scatter(x[~s], y[~s], s=14, facecolor="white", edgecolor=st["color"], linewidth=0.8, label="other clusters", zorder=3)
        ax.set_title(st["label"], loc="left")
        ax.set_xlabel("log2(examples / RAND's)")
    axes[0].set_ylabel("Final loss gap to RAND")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, color=style.INK2, mec="white"),
         Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=style.INK2)]
    fig.legend(h, ["small third (by pool share)", "other clusters"], loc="outside lower center", ncol=2)
    return style.save(fig, "overnight_small_clusters", "figures/appendix")


if __name__ == "__main__":
    main()
