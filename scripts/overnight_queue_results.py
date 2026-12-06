"""Overnight Dec 6 (follow-ups after Exp 3; exploratory): results of the night's GPU queue.

Part 1, junk20 with T-LEARN. Pre-set rule (fixed before the runs): T-LEARN beats RAND if its clean
held-out loss (final target loss) is lower on all 5 seeds (0-4); the same rule against UNIF. If
fewer than 5 paired seeds finished, report k/n and declare nothing. Also compared with WC-Count
(seeds 0-2, plus 3-4 if part 3 ran), and the share of training spent on junk over the budget
(eighths of the charged budget), split by junk type (random-token vs mismatched replies).

Part 2, main pool, RAND and T-LEARN seeds 5-9 (pairs). The primary score (cluster-balanced loss on
a fresh test set) comes later; tonight only the old held-out scores are listed, labeled secondary,
with no conclusion. Every final adapter is kept (listed).

Only runs with a summary.json in runs/ count (incomplete runs were moved to runs/_failed/).
Outputs: results/overnight/junk20_tlearn*.csv, confirm_s5_9_secondary.csv, queue_results.md;
figures/appendix/overnight_junk_share.{pdf,png}.
Usage: uv run python scripts/overnight_queue_results.py
"""

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis import style
from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs, selection, window_shares

OUT = "results/overnight"
N_WIN = 8
JUNK_METHODS = ["rand", "unif", "wc-count", "t-learn", "gold-ref", "lp-rel", "high-loss"]


def macro(r):
    ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("task") == "target_loss" and e["final"]][0]
    return float(np.mean([ev["per_cluster"][str(c)] for c in cluster_ids(r["cfg"])["real"]]))


def overhead(r):
    s = r["summary"]
    return 1 - s["compute"]["flops"]["train"] / s["charged_flops"]


def paired(df, m, ref, col, seeds):
    a = df[(df["method"] == m)].set_index("seed")[col]
    b = df[(df["method"] == ref)].set_index("seed")[col]
    s = [x for x in seeds if x in a.index and x in b.index]
    d = (a.loc[s] - b.loc[s]) if s else pd.Series(dtype=float)
    return s, d


def f(v, nd=4):
    return f"{v:+.{nd}f}".replace("-", "−")


def main():
    os.makedirs(OUT, exist_ok=True)
    man = json.load(open("data/pools/junk20/manifest.json"))
    kind = {int(c): k for c, k in man["cluster_ids"]["junk_kind"].items()}
    n_clusters = max(kind) + 1
    runs = [r for r in finished_runs("junk20") if r["method"] in JUNK_METHODS]
    rows, wrows = [], []
    for r in runs:
        sel = selection(r)
        cl = sel["cluster"].to_numpy()
        rows.append({"method": r["method"], "seed": r["seed"], "dir": r["dir"],
                     "target_loss": r["summary"]["final_target_loss"], "macro": macro(r),
                     "overhead": overhead(r), "examples": r["summary"]["examples_trained"],
                     "junk_share": float(np.isin(cl, list(kind)).mean()),
                     "noise_share": float(np.isin(cl, [c for c, k in kind.items() if k == "noise"]).mean()),
                     "mismatch_share": float(np.isin(cl, [c for c, k in kind.items() if k == "mismatch"]).mean())})
        sh = window_shares(sel, N_WIN, n_clusters)
        for w in range(N_WIN):
            wrows.append({"method": r["method"], "seed": r["seed"], "window": w,
                          **{k: float(sh[w, [c for c, v in kind.items() if v == k]].sum()) for k in ("noise", "mismatch")}})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/junk20_per_run.csv", index=False)
    win = pd.DataFrame(wrows)
    win.to_csv(f"{OUT}/junk20_share_windows.csv", index=False)
    lab = lambda m: style.METHOD_STYLE[m]["label"]  # noqa: E731

    L = ["## Part 1. T-LEARN on the junk20 pool", "",
         "Pre-set rule: T-LEARN beats RAND if its clean held-out loss is lower on all 5 seeds (0–4); the same "
         "rule against UNIF; with fewer than 5 paired seeds, report k/n and declare nothing.", "",
         "| Comparison | Paired seeds | T-LEARN lower on | Mean difference (T-LEARN − ref) | Per seed | Reading |",
         "|---|---|---|---|---|---|"]
    verdicts = {}
    for ref in ("rand", "unif", "wc-count"):
        s, d = paired(df, "t-learn", ref, "target_loss", range(5))
        k = int((d < 0).sum())
        if ref == "wc-count":
            reading = "comparison only (no pre-set rule)"
        elif len(s) < 5:
            reading = f"only {len(s)}/5 seeds: nothing declared"
        else:
            reading = "**T-LEARN beats " + lab(ref) + "**" if k == 5 else f"does not beat {lab(ref)} (lower on {k}/5)"
        verdicts[ref] = reading
        L.append(f"| T-LEARN vs {lab(ref)} | {','.join(map(str, s)) or '–'} | {k}/{len(s)} | "
                 f"{f(d.mean()) if len(d) else '–'} | {', '.join(f(v) for v in d)} | {reading} |")
    L += ["", "Cluster-balanced loss (exploratory, no rule):", "",
          "| Comparison | Paired seeds | T-LEARN lower on | Mean difference |", "|---|---|---|---|"]
    for ref in ("rand", "unif", "wc-count"):
        s, d = paired(df, "t-learn", ref, "macro", range(5))
        L.append(f"| T-LEARN vs {lab(ref)} | {len(s)} | {int((d < 0).sum())}/{len(s)} | {f(d.mean()) if len(d) else '–'} |")
    t = df.groupby("method").agg(n=("seed", "size"), seeds=("seed", lambda x: ",".join(map(str, sorted(x)))),
                                 loss=("target_loss", "mean"), loss_sd=("target_loss", "std"), macro=("macro", "mean"),
                                 junk=("junk_share", "mean"), noise=("noise_share", "mean"),
                                 mismatch=("mismatch_share", "mean"), overhead=("overhead", "mean"))
    t = t.reindex([m for m in JUNK_METHODS if m in t.index])
    t.to_csv(f"{OUT}/junk20_table.csv")
    L += ["", "All junk20 methods (mean over the seeds listed; seeds 3–4 exist only for RAND, UNIF, T-LEARN and, if "
          "part 3 ran, WC-Count, so compare paired rows above rather than these means):", "",
          "| Method | Seeds | Clean held-out loss (sd) | Cluster-bal. | Junk share of training | random-token | mismatched | Overhead |",
          "|---|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        L.append(f"| {lab(m)} | {r['seeds']} | {r['loss']:.4f} ({r['loss_sd']:.4f}) | {r['macro']:.4f} | "
                 f"{100 * r['junk']:.1f}% | {100 * r['noise']:.1f}% | {100 * r['mismatch']:.1f}% | {100 * r['overhead']:.1f}% |")
    wm = win.groupby(["method", "window"])[["noise", "mismatch"]].mean().reset_index()
    L += ["", "Share of training on junk by eighth of the charged budget (mean over seeds; random-token / mismatched; "
          "the pool has 10% / 10%):", "",
          "| Method | " + " | ".join(f"{w + 1}/8" for w in range(N_WIN)) + " |", "|---" * (N_WIN + 1) + "|"]
    for m in t.index:
        x = wm[wm["method"] == m].set_index("window")
        L.append(f"| {lab(m)} | " + " | ".join(f"{100 * x.loc[w, 'noise']:.1f} / {100 * x.loc[w, 'mismatch']:.1f}"
                                                for w in range(N_WIN)) + " |")
    figure(wm, [m for m in ("rand", "unif", "wc-count", "t-learn", "gold-ref", "lp-rel") if m in t.index])
    L += mismatch_ranks(runs, kind)
    L += ["", "Figure: `figures/appendix/overnight_junk_share.pdf`."]

    # Part 2
    conf = []
    for exp, m in (("exp1a", "rand"), ("exp3", "t-learn")):
        for r in finished_runs(exp):
            if r["method"] == m and 5 <= r["seed"] <= 9:
                conf.append({"method": m, "seed": r["seed"], "dir": r["dir"],
                             "adapter": os.path.join(r["dir"], "final"),
                             "adapter_kept": os.path.exists(os.path.join(r["dir"], "final", "adapter_model.safetensors")),
                             "target_loss": r["summary"]["final_target_loss"], "macro": macro(r)})
    cf = pd.DataFrame(conf)
    cf.to_csv(f"{OUT}/confirm_s5_9_secondary.csv", index=False)
    L += ["", "## Part 2. Main pool, RAND and T-LEARN seeds 5–9 (secondary scores only)", "",
          "Pre-set rule (for tomorrow's fresh test set): T-LEARN beats RAND on the cluster-balanced loss if lower on "
          "all 5 new seeds; the main loss is reported too. **The numbers below are on the old held-out set, are "
          "secondary, and no conclusion is drawn from them.**", ""]
    if len(cf):
        L += ["| Seed | RAND main loss | T-LEARN main loss | RAND cluster-bal. | T-LEARN cluster-bal. | Adapters kept |",
              "|---|---|---|---|---|---|"]
        for s in sorted(set(cf["seed"])):
            x = cf[cf["seed"] == s].set_index("method")
            get = lambda m, c: f"{x.loc[m, c]:.4f}" if m in x.index else "–"  # noqa: E731
            kept = " / ".join(("yes" if x.loc[m, "adapter_kept"] else "NO") if m in x.index else "–" for m in ("rand", "t-learn"))
            L.append(f"| {s} | {get('rand', 'target_loss')} | {get('t-learn', 'target_loss')} | {get('rand', 'macro')} | "
                     f"{get('t-learn', 'macro')} | {kept} |")
        pairs = sorted(s for s in set(cf["seed"]) if set(cf[cf["seed"] == s]["method"]) == {"rand", "t-learn"})
        L += ["", f"Complete pairs: {len(pairs)} ({', '.join(map(str, pairs))}). Adapters: `runs/<dir>/final/` (listed in "
              "`results/overnight/confirm_s5_9_secondary.csv`)."]
    else:
        L.append("No pair finished.")
    L = queue_outcome() + [""] + L
    with open(f"{OUT}/queue_results.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return verdicts


def queue_outcome():
    """The night's queue as it ran, from logs/overnight/status.json (written by the queue)."""
    path = "logs/overnight/status.json"
    if not os.path.exists(path):
        return []
    st = json.load(open(path))
    L = ["## Queue outcome (from `logs/overnight/status.json`)", "",
         "| # | Run | Attempt | Start | End | Wall time (min) | Outcome | Run directory |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(st, 1):
        name = f"{'junk20' if r['exp'] == 'junk20' else 'main'} {style.METHOD_STYLE[r['method']]['label']} s{r['seed']}"
        L.append(f"| {i} | {name} | {r.get('attempt', '–')} | {r.get('start', '–')[11:16] if r.get('start') else '–'} | "
                 f"{r.get('end', '–')[11:16] if r.get('end') else '–'} | "
                 f"{r['wall_s'] / 60:.1f} | {r['outcome']} | `{r.get('run_dir', r.get('moved', '–'))}` |"
                 if "wall_s" in r else f"| {i} | {name} | – | – | – | – | {r['outcome']} | – |")
    ok = [r for r in st if r.get("outcome") == "ok"]
    gpu_h = sum(r["wall_s"] for r in st if "wall_s" in r) / 3600
    L += ["", f"{len(ok)} of {len(st)} runs finished; GPU time used by the queue ≈ {gpu_h:.2f} h."]
    return L


def mismatch_ranks(runs, kind):
    """Post-hoc diagnostic: where each run's selection scores put the mismatched-reply clusters each
    round (rank among the active clusters, 0 = lowest, 1 = highest; from scores.jsonl), and for
    T-LEARN whether the cluster was measured that round or predicted (teacher.jsonl)."""
    from scipy.stats import rankdata

    mm = [c for c, k in kind.items() if k == "mismatch"]
    rows = []
    for r in runs:
        if r["method"] not in ("wc-count", "t-learn"):
            continue
        sc = pd.DataFrame(_jsonl(os.path.join(r["dir"], "scores.jsonl")))
        teach = {t["round"]: t for t in _jsonl(os.path.join(r["dir"], "teacher.jsonl"))}
        for rd in range(1, 8):
            x = sc[(sc["round"] == rd) & (~sc["final"])].set_index("cluster").sort_index()
            act = x["active"].astype(bool).to_numpy()
            rk = np.full(len(x), np.nan)
            rk[act] = (rankdata(x["raw_score"].to_numpy()[act]) - 1) / (act.sum() - 1)
            for c in mm:
                measured = True if r["method"] == "wc-count" else str(c) in teach[rd]["observed"]
                rows.append({"method": r["method"], "seed": r["seed"], "round": rd, "cluster": c,
                             "rank": rk[c], "measured": measured, "p": x.loc[c, "p"]})
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/junk20_mismatch_ranks.csv", index=False)
    if d.empty:
        return []
    out = ["", "**Diagnostic (post hoc): how the mismatched-reply clusters were scored.** Rank among the active "
           "clusters (0 = lowest score, 1 = highest), mean over seeds and the two clusters:", "",
           "| Method | Round 1 | Rounds 2–7: measured | Rounds 2–7: predicted (T-LEARN) | Re-measured in rounds 2–7 |",
           "|---|---|---|---|---|"]
    for m in ("wc-count", "t-learn"):
        x = d[d["method"] == m]
        if x.empty:
            continue
        late = x[x["round"] >= 2]
        meas, pred = late[late["measured"]], late[~late["measured"]]
        out.append(f"| {style.METHOD_STYLE[m]['label']} ({x['seed'].nunique()} seeds) | {x[x['round'] == 1]['rank'].mean():.2f} | "
                   f"{meas['rank'].mean():.2f} (range {meas['rank'].min():.2f}–{meas['rank'].max():.2f}) | "
                   + (f"{pred['rank'].mean():.2f} (range {pred['rank'].min():.2f}–{pred['rank'].max():.2f})" if len(pred) else "–")
                   + f" | {len(meas)} of {len(late)} cluster-rounds |")
    return out


def figure(wm, methods):
    import matplotlib.pyplot as plt

    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.0), sharey=True, constrained_layout=True)
    x = (np.arange(N_WIN) + 0.5) / N_WIN
    top = 100 * wm[wm["method"].isin(methods)][["noise", "mismatch"]].to_numpy().max() * 1.08
    for ax, k, title in [(axes[0], "noise", "(a) Random-token junk"), (axes[1], "mismatch", "(b) Mismatched-reply junk")]:
        ax.axhline(10, color=style.AXIS, lw=1.6, label="pool share (10%)", zorder=1)
        for m in methods:
            st = style.METHOD_STYLE[m]
            y = wm[wm["method"] == m].sort_values("window")[k] * 100
            ax.plot(x, y, color=st["color"], ls=st["ls"], marker="o", ms=2.5, label=st["label"])
        ax.set_title(title, loc="left")
        ax.set_xlabel("Fraction of the charged budget F")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top)
    axes[0].set_ylabel("Share of training (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=len(methods) + 1, columnspacing=1.0, handlelength=2.0)
    return style.save(fig, "overnight_junk_share", "figures/appendix")


if __name__ == "__main__":
    main()
