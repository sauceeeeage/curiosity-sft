"""Overnight Dec 6, analysis A (follow-ups after Exp 3; exploratory, CPU only, logged numbers only):
mid-run gaps to RAND.

What the logged evals measure: at rounds 0-7 every run measures the target loss on a fixed
500-example subset of the 2,000-example held-out set (stratified by cluster in proportion to the
pool, 9-25 examples per real cluster); at the end (round 8) the full 2,000. eval.jsonl keeps each
measurement's per-cluster losses, so the cluster-balanced loss (mean over the 32 real clusters) can
be computed at every point, but mid-run it rests on 9-25 examples per cluster.

Lining up by charged budget: a method's round-r eval comes after its round-r probing, so it sits at
a slightly larger fraction of F than RAND's (up to +0.03). The gap at a point = the method's loss
minus RAND's (same seed) at the method's own charged fraction, with RAND's subset curve
interpolated linearly between its eval points (and, for the main loss of seeds 0-2, its measured
end-of-run loss on the same 500 examples, results/exp3/end_subset_loss.csv). Where RAND has no
point beyond (round 7 of the cluster-balanced loss and of junk20), the same-round value is used and
counted. The final point compares full-set losses directly. A same-round gap (no interpolation) is
reported too.

Pre-set reading (fixed before looking): a method's gap is "clearly bigger mid-run than at the end"
if at some mid-run point all its seeds are on the same side of RAND and the mean gap's magnitude is
at least twice the final gap's and at least 0.001 larger.

Main pool: the runs that existed before tonight (seeds 0-4; tonight's seeds 5-9 are the
confirmation pairs and stay out of exploratory analyses). Exp 2 replays are left out (their charged
budget excludes the source's selection cost). junk20: every finished run.
Outputs: results/overnight/midrun_gaps.csv, midrun_gaps.md; figures/appendix/overnight_midrun_gaps.{pdf,png}.
Usage: uv run python scripts/overnight_midrun_gaps.py
"""

import os

import numpy as np
import pandas as pd

from curiosity.analysis import style
from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs

OUT = "results/overnight"
FIG_METHODS = ["unif", "t-learn", "wc-count", "gold-ref", "lp-rel", "t-excess"]


def curves(run: dict) -> pd.DataFrame:
    ev = [e for e in _jsonl(os.path.join(run["dir"], "eval.jsonl")) if e.get("task") == "target_loss"]
    met = [m for m in _jsonl(os.path.join(run["dir"], "metrics.jsonl")) if "loss" in m]
    real = cluster_ids(run["cfg"])["real"]
    rows = []
    for e in ev:
        before = [m for m in met if m["frac_budget"] <= e["frac_budget"] + 1e-12]
        rows.append({"round": e["round"], "final": e["final"], "frac": e["frac_budget"],
                     "loss": e["target_loss"],
                     "macro": float(np.mean([e["per_cluster"][str(c)] for c in real])),
                     "lr": before[-1]["lr"] if before else 0.0})
    return pd.DataFrame(rows).sort_values("round").reset_index(drop=True)


def rand_at(rc: pd.DataFrame, f: float, col: str, end_subset: float | None):
    """RAND's subset curve at charged fraction f; None if f lies beyond its last subset point."""
    sub = rc[~rc["final"]]
    x, y = list(sub["frac"]), list(sub[col])
    if col == "loss" and end_subset is not None:
        x.append(rc[rc["final"]]["frac"].iloc[0])
        y.append(end_subset)
    if f > x[-1] + 1e-9:
        return None
    return float(np.interp(f, x, y))


def gaps(runs: list[dict], pool: str, end_sub: dict) -> pd.DataFrame:
    rand = {r["seed"]: curves(r) for r in runs if r["method"] == "rand"}
    rows = []
    for r in runs:
        if r["method"] == "rand" or r["seed"] not in rand:
            continue
        mc, rc = curves(r), rand[r["seed"]]
        for _, p in mc.iterrows():
            if p["round"] == 0:
                continue
            rr = rc[rc["round"] == p["round"]].iloc[0]
            row = {"pool": pool, "exp": r["cfg"]["exp"], "method": r["method"], "seed": r["seed"],
                   "round": int(p["round"]), "final": bool(p["final"]), "frac": p["frac"], "lr": p["lr"],
                   "gap_same_round": p["loss"] - rr["loss"], "macro_gap_same_round": p["macro"] - rr["macro"]}
            for col in ("loss", "macro"):
                key = "gap" if col == "loss" else "macro_gap"
                if p["final"]:
                    row[key], row[f"{key}_fallback"] = p[col] - rr[col], False
                    continue
                v = rand_at(rc, p["frac"], col, end_sub.get(r["seed"]) if pool == "main" else None)
                row[key] = p[col] - (rr[col] if v is None else v)
                row[f"{key}_fallback"] = v is None
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(g: pd.DataFrame) -> pd.DataFrame:
    def agg(x):
        return pd.Series({
            "n": len(x), "frac": x["frac"].mean(), "lr": x["lr"].mean(),
            "gap": x["gap"].mean(), "gap_min": x["gap"].min(), "gap_max": x["gap"].max(),
            "k_below": int((x["gap"] < 0).sum()),
            "macro_gap": x["macro_gap"].mean(), "macro_min": x["macro_gap"].min(),
            "macro_max": x["macro_gap"].max(), "k_macro_below": int((x["macro_gap"] < 0).sum()),
            "gap_same_round": x["gap_same_round"].mean(),
            "fallback": int(x["gap_fallback"].sum() + x["macro_gap_fallback"].sum())})
    return g.groupby(["pool", "exp", "method", "round"]).apply(agg, include_groups=False).reset_index()


def reading(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pool, method), x in s.groupby(["pool", "method"]):
        fin = x[x["round"] == x["round"].max()].iloc[0]
        mid = x[x["round"] < x["round"].max()]
        same_side = mid[(mid["k_below"] == mid["n"]) | (mid["k_below"] == 0)]
        big = same_side[(same_side["gap"].abs() >= 2 * abs(fin["gap"]))
                        & (same_side["gap"].abs() >= abs(fin["gap"]) + 0.001)]
        peak = mid.loc[mid["gap"].abs().idxmax()]
        rows.append({"pool": pool, "method": method, "n": int(fin["n"]), "final_gap": fin["gap"],
                     "final_k_below": int(fin["k_below"]), "peak_round": int(peak["round"]),
                     "peak_frac": peak["frac"], "peak_gap": peak["gap"], "peak_k_below": int(peak["k_below"]),
                     "clearly_bigger_mid_run": bool(len(big)),
                     "rounds_clearly_bigger": ",".join(str(int(v)) for v in big["round"]),
                     "gap_r4": x.loc[x["round"] == 4, "gap"].iloc[0], "gap_r7": x.loc[x["round"] == 7, "gap"].iloc[0]})
    return pd.DataFrame(rows)


def figure(s: pd.DataFrame, path_name: str):
    import matplotlib.pyplot as plt

    style.setup()
    m = s[(s["pool"] == "main") & (s["method"].isin(FIG_METHODS))]
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 0.55]})
    for ax, col, lo, hi, title in [(axes[0], "gap", "gap_min", "gap_max", "(a) Main loss − RAND"),
                                   (axes[1], "macro_gap", "macro_min", "macro_max", "(b) Cluster-balanced loss − RAND")]:
        ax.axhline(0, color=style.INK, lw=0.8, ls=(0, (4, 2)))
        for k, meth in enumerate(FIG_METHODS):
            x = m[m["method"] == meth].sort_values("round")
            st = style.METHOD_STYLE[meth]
            off = (k - 2.5) * 0.006
            ax.plot(x["frac"] + off, x[col], color=st["color"], ls=st["ls"], marker="o", ms=2.5,
                    label=f"{st['label']} (n={int(x['n'].iloc[0])})")
            ax.vlines(x["frac"] + off, x[lo], x[hi], color=st["color"], lw=0.6, alpha=0.6)
        ax.set_xlabel("Fraction of the charged budget F")
        ax.set_title(title, loc="left")
        ax.set_xlim(0.08, 1.04)
    axes[0].set_ylabel("Gap to RAND (same seed)")
    r = m[m["method"] == "unif"].sort_values("round")
    axes[2].plot(r["frac"], r["lr"] * 1e4, color=style.INK2, marker="o", ms=2.5)
    axes[2].set_title("(c) Learning rate", loc="left")
    axes[2].set_xlabel("Fraction of F")
    axes[2].set_ylabel("LR (×10⁻⁴)")
    axes[2].set_ylim(0, None)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=6, handlelength=2.2, columnspacing=1.0)
    return style.save(fig, path_name, "figures/appendix")


def fmt(v, nd=4):
    return f"{v:+.{nd}f}".replace("-", "−")


def main():
    os.makedirs(OUT, exist_ok=True)
    es = pd.read_csv("results/exp3/end_subset_loss.csv")
    end_sub = {int(r["seed"]): r["subset_end"] for _, r in es[(es["exp"] == "exp1a") & (es["method"] == "rand")].iterrows()}
    main_runs = [r for e in ("exp1a", "exp1b", "exp3") for r in finished_runs(e) if r["seed"] <= 4]
    junk_runs = finished_runs("junk20")
    g = pd.concat([gaps(main_runs, "main", end_sub), gaps(junk_runs, "junk20", {})], ignore_index=True)
    g.to_csv(f"{OUT}/midrun_gaps_per_seed.csv", index=False)
    s = summarize(g)
    s.to_csv(f"{OUT}/midrun_gaps.csv", index=False)
    rd = reading(s)
    rd.to_csv(f"{OUT}/midrun_reading.csv", index=False)
    figure(s, "overnight_midrun_gaps")

    L = ["## A. Mid-run gaps to RAND", "",
         "**What the mid-run evals measure.** Rounds 1–7: the target loss on a fixed 500-example subset of "
         "the 2,000-example held-out set (stratified by cluster in proportion to the pool; 9–25 examples per "
         "real cluster). End: the full 2,000. Per-cluster losses are logged at every point, so the "
         "cluster-balanced loss (mean over the 32 real clusters) can be computed mid-run, but it rests on "
         "9–25 examples per cluster there. junk20 uses the same clean held-out set.", "",
         "**Lining up.** Gap = method − RAND (same seed) at the method's own charged fraction of F; RAND's "
         "curve is interpolated between its eval points (its end-of-run loss on the same 500 examples is "
         "available for seeds 0–2 on the main pool). Where RAND has no later point the same-round value is "
         f"used ({int(s['fallback'].sum())} of {2 * int(s['n'].sum())} seed-points). Main pool: seeds 0–4 that "
         "existed before tonight (the confirmation seeds 5–9 are kept out). The LR is the run's LR at that point "
         "(the same schedule for every method).", "",
         "**Pre-set reading:** 'clearly bigger mid-run than at the end' = at some mid-run point all seeds are on "
         "the same side of RAND and the mean gap is at least twice the final gap and at least 0.001 larger.", "",
         "### Per method: final gap vs the largest mid-run gap (main loss)", "",
         "| Pool | Method | Seeds | Final gap (k/n below) | Largest mid-run gap: round (frac), gap (k/n below) | Round 4 | Round 7 | Clearly bigger mid-run? |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in rd.sort_values(["pool", "final_gap"]).iterrows():
        L.append(f"| {r['pool']} | {style.METHOD_STYLE.get(r['method'], {'label': r['method']})['label']} | {r['n']} | "
                 f"{fmt(r['final_gap'])} ({r['final_k_below']}/{r['n']}) | {r['peak_round']} ({r['peak_frac']:.2f}), "
                 f"{fmt(r['peak_gap'])} ({r['peak_k_below']}/{r['n']}) | {fmt(r['gap_r4'])} | {fmt(r['gap_r7'])} | "
                 f"{'yes, rounds ' + r['rounds_clearly_bigger'] if r['clearly_bigger_mid_run'] else 'no'} |")
    L += ["", "### Every point (figure methods; full table for all methods in `results/overnight/midrun_gaps.csv`)", "",
          "| Pool | Method | Round | Frac. of F | LR | Gap (main) | seed range | k/n below | Gap (cluster-bal.) | k/n below | Same-round gap |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s[s["method"].isin(FIG_METHODS)].sort_values(["pool", "method", "round"]).iterrows():
        L.append(f"| {r['pool']} | {style.METHOD_STYLE[r['method']]['label']} | {'end' if r['round'] == 8 else int(r['round'])} | "
                 f"{r['frac']:.3f} | {r['lr']:.2e} | {fmt(r['gap'])} | {fmt(r['gap_min'])} to {fmt(r['gap_max'])} | "
                 f"{int(r['k_below'])}/{int(r['n'])} | {fmt(r['macro_gap'])} | {int(r['k_macro_below'])}/{int(r['n'])} | "
                 f"{fmt(r['gap_same_round'])} |")
    L += ["", "Figure: `figures/appendix/overnight_midrun_gaps.pdf` (main pool; lines = seed means, ticks = seed range)."]
    with open(f"{OUT}/midrun_gaps.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
