"""Junk-cluster stress test: tables from runs/ only (STATUS decision 30.1; design and
pre-set analysis in docs/proposals/junk_stress.md, written before any junk run).

Pre-set:
- Primary metric: final target loss on the full 2,000-example clean held-out set (the same
  set and metric as Exp 1a).
- Main comparisons: each curiosity measure (LP-rel, GOLD-ref, WC-Count) minus RAND and
  minus UNIF on the same seed. A measure "beats" RAND (or UNIF) under junk only if it is
  lower on all 3 seeds; the mean difference and the seed count are reported either way.
- How much the junk hurts: each method's junk20 loss minus its own Exp 1a (main pool) loss
  on the same seed. If RAND is hurt by less than 0.002, the test can't show a benefit from
  avoiding junk; that is reported as it is.
- Check: HIGH-LOSS should spend more of its examples on junk than RAND (on the random-token
  clusters at least); if it doesn't, the setup is suspect.
- Diagnostics (no decisions): junk share by kind and by round window, macro target loss,
  every-run benchmarks.

Writes to results/junk20/: per_run.csv, table.csv, comparisons.csv, damage.csv,
junk_share_windows.csv, junk_ranks.csv, sampling_limits.json, gap_to_rand.csv, tables.md.

Added after the runs (diagnostics only, labelled as such in tables.md): each method's gap
to RAND on the main pool vs junk20; real (non-junk) examples trained per run; the share of
the budget not spent on training (from run_rows); the mean trained example length; each measure's rank of the junk clusters per round (from
scores.jsonl); and the most and least that 2 of the 37 clusters can get under the frozen
sampling rule, which bounds the HIGH-LOSS check.

Usage: uv run python scripts/junk_results.py
"""

import json
import os

import numpy as np
import pandas as pd
import yaml

from curiosity.analysis.load import finished_runs, selection, window_shares
from curiosity.analysis.style import METHOD_STYLE
from curiosity.analysis.tables import mean_std, paired_vs, run_rows
from curiosity.selectors.score_based import mix_probs

OUT = "results/junk20"
POOL = "data/pools/junk20"
SEEDS = [0, 1, 2]
METHODS = ["rand", "unif", "high-loss", "lp-rel", "gold-ref", "wc-count"]
MEASURES = ["lp-rel", "gold-ref", "wc-count"]
N_WINDOWS = 8


def junk_ids():
    with open(os.path.join(POOL, "manifest.json")) as f:
        man = json.load(f)
    return {int(c): k for c, k in man["cluster_ids"]["junk_kind"].items()}


def junk_shares(r: dict, kind: dict) -> dict:
    cl = selection(r)["cluster"].to_numpy()
    out = {"junk_share": float(np.isin(cl, list(kind)).mean()),
           "real_examples": int((~np.isin(cl, list(kind))).sum())}
    for k in ("noise", "mismatch"):
        out[f"junk_{k}_share"] = float(np.isin(cl, [c for c, v in kind.items() if v == k]).mean())
    return out


def train_tokens(r: dict) -> int:
    with open(os.path.join(r["dir"], "compute.jsonl")) as f:
        return int([json.loads(line) for line in f][-1]["tokens"]["train"])


def junk_ranks(r: dict, kind: dict) -> list[dict]:
    """Mean rank score (0 = lowest-scored active cluster, 1 = highest) of each junk kind per round."""
    acc = {}
    with open(os.path.join(r["dir"], "scores.jsonl")) as f:
        for line in f:
            e = json.loads(line)
            if "rank_score" in e and e["cluster"] in kind and not e.get("final"):
                acc.setdefault((kind[e["cluster"]], e["round"]), []).append(e["rank_score"])
    return [{"method": r["method"], "seed": r["seed"], "kind": k, "round": rd, "rank_score": float(np.mean(v))}
            for (k, rd), v in sorted(acc.items())]


def sampling_limits(n_active: int, tau: float, eps: float) -> dict:
    """Share of draws that the 2 top-ranked (or 2 bottom-ranked) clusters get under the frozen rule."""
    p = mix_probs(np.linspace(0, 1, n_active), np.ones(n_active, bool), tau, eps)
    return {"n_active": n_active, "tau": tau, "eps": eps, "top2": float(p[-2:].sum()),
            "bottom2": float(p[:2].sum()), "uniform2": 2 / n_active}


def _label(m):
    return METHOD_STYLE.get(m, {"label": m})["label"]


def _ms(r, c, nd, k=1.0):
    m, s = r.get(f"{c}_mean"), r.get(f"{c}_std")
    if m is None or pd.isna(m):
        return "–"
    return f"{k * m:.{nd}f}" if s is None or pd.isna(s) else f"{k * m:.{nd}f} ± {k * s:.{nd}f}"


def _diff(r, c, nd):
    return f"{r[f'{c}_diff_mean']:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def main():
    os.makedirs(OUT, exist_ok=True)
    kind = junk_ids()
    n_clusters = max(kind) + 1
    runs = [r for r in finished_runs("junk20") if r["method"] in METHODS and r["seed"] in SEEDS]
    if not runs:
        raise SystemExit("no finished junk20 runs")
    df = run_rows(["junk20"])
    df = df[df["dir"].isin([r["dir"] for r in runs])]
    extra = pd.DataFrame([{"dir": r["dir"], **junk_shares(r, kind), "train_tokens": train_tokens(r)} for r in runs])
    df = df.merge(extra, on="dir")
    df["tokens_per_example"] = df["train_tokens"] / df["examples"]
    df.to_csv(f"{OUT}/per_run.csv", index=False)

    cols = ["target_loss", "target_loss_macro", "gsm8k", "genmath", "ifeval", "kodcode", "examples", "real_examples", "overhead_share", "tokens_per_example",
            "junk_share", "junk_noise_share", "junk_mismatch_share"]
    g = df.groupby("method")
    t = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    t.insert(0, "n_seeds", g.size())
    t = t.reindex([m for m in METHODS if m in t.index])
    t.to_csv(f"{OUT}/table.csv")

    comp = []
    for ref in ("rand", "unif"):
        sub = df[df["method"].isin(MEASURES + [ref])]
        p = paired_vs(sub, ref=ref)
        p = p[p.index.isin(MEASURES)]
        p.index = pd.MultiIndex.from_tuples([(m, ref) for m in p.index], names=["method", "vs"])
        comp.append(p)
    comp = pd.concat(comp)
    comp.to_csv(f"{OUT}/comparisons.csv")

    main_runs = run_rows(["exp1a"])
    main_runs = main_runs[main_runs["method"].isin(METHODS) & main_runs["seed"].isin(SEEDS)]
    dm = df.set_index(["method", "seed"])["target_loss"] - main_runs.set_index(["method", "seed"])["target_loss"]
    dm = dm.dropna().rename("junk_minus_main").reset_index()
    dmg = dm.groupby("method")["junk_minus_main"].agg(["mean", "std", "count"]).reindex(
        [m for m in METHODS if m in set(dm["method"])])
    dmg.to_csv(f"{OUT}/damage.csv")

    wrows = []
    for r in runs:
        sh = window_shares(selection(r), N_WINDOWS, n_clusters)
        for w in range(N_WINDOWS):
            row = {"method": r["method"], "seed": r["seed"], "window": w,
                   "junk": float(sh[w, list(kind)].sum())}
            for k in ("noise", "mismatch"):
                row[k] = float(sh[w, [c for c, v in kind.items() if v == k]].sum())
            wrows.append(row)
    win = pd.DataFrame(wrows)
    win.to_csv(f"{OUT}/junk_share_windows.csv", index=False)

    rk = pd.DataFrame([x for r in runs if r["method"] not in ("rand", "unif") for x in junk_ranks(r, kind)])
    rk.to_csv(f"{OUT}/junk_ranks.csv", index=False)
    with open(os.path.join(runs[0]["dir"], "config.yaml")) as f:
        sel_cfg = yaml.safe_load(f)["selection"]
    # 37 active clusters: real 0-31, REPEAT 33, junk 32 and 34-36 (ids run 0..36)
    lim = sampling_limits(n_clusters, sel_cfg["tau"], sel_cfg["epsilon"])
    with open(f"{OUT}/sampling_limits.json", "w") as f:
        json.dump(lim, f, indent=2)

    L = ["<!-- Generated by scripts/junk_results.py -->", "",
         "### Junk-cluster stress test (junk20 pool; seeds 0–2; mean ± std)", "",
         "| Method | Target loss (clean held-out) | Junk share | Random-token | Mismatched | Examples | GSM8K | Gen. math | IFEval | KodCode |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        L.append(f"| {_label(m)} | {_ms(r, 'target_loss', 4)} | {_ms(r, 'junk_share', 1, 100)}% | "
                 f"{_ms(r, 'junk_noise_share', 1, 100)}% | {_ms(r, 'junk_mismatch_share', 1, 100)}% | "
                 f"{r['examples_mean']:,.0f} | " + " | ".join(_ms(r, c, 1) for c in ["gsm8k", "genmath", "ifeval", "kodcode"]) + " |")
    L += ["", "### Main comparisons (pre-set): measure minus RAND and minus UNIF, same seed", "",
          "Negative = better. (k/3) = seeds on which the measure is lower. \"Beats\" = lower on all 3 seeds.", "",
          "| Comparison | Target loss | Beats? | Macro target loss (diagnostic) |", "|---|---|---|---|"]
    for (m, ref), r in comp.iterrows():
        beats = "yes" if r["target_loss_seeds_better"] == r["n_seeds"] == 3 else "no"
        L.append(f"| {_label(m)} − {_label(ref)} | {_diff(r, 'target_loss', 4)} | {beats} | "
                 f"{_diff(r, 'target_loss_macro', 4)} |")
    L += ["", "### How much the junk hurts: junk20 loss minus the same method's Exp 1a (main pool) loss, same seed", "",
          "| Method | Junk20 minus main pool | Seeds |", "|---|---|---|"]
    for m, r in dmg.iterrows():
        L.append(f"| {_label(m)} | {r['mean']:+.4f} ± {r['std']:.4f} | {int(r['count'])} |")
    rand_hurt = dmg.loc["rand", "mean"] if "rand" in dmg.index else np.nan
    L += ["", f"RAND is hurt by {rand_hurt:+.4f}; the pre-set threshold for an informative test is +0.0020."]
    if {"high-loss", "rand"} <= set(t.index):
        hl, rd = t.loc["high-loss"], t.loc["rand"]
        L += [f"Check: HIGH-LOSS junk share {100 * hl['junk_share_mean']:.1f}% (random-token "
              f"{100 * hl['junk_noise_share_mean']:.1f}%) vs RAND {100 * rd['junk_share_mean']:.1f}% "
              f"(random-token {100 * rd['junk_noise_share_mean']:.1f}%)."]
        ps = df.set_index(["method", "seed"])["junk_noise_share"]
        k = sum(ps[("high-loss", s)] > ps[("rand", s)] for s in SEEDS if ("high-loss", s) in ps and ("rand", s) in ps)
        L += [f"HIGH-LOSS puts more on random-token junk than RAND on {k}/{len(SEEDS)} seeds."]
    gaps = []
    for name, d in (("main", main_runs), ("junk20", df)):
        p = paired_vs(d[d["method"].isin(METHODS)], ref="rand")
        gaps.append(p[["target_loss_diff_mean", "target_loss_seeds_better", "n_seeds"]].add_prefix(f"{name}_"))
    gaps = gaps[0].join(gaps[1], how="inner").reindex([m for m in METHODS if m != "rand"])
    gaps.to_csv(f"{OUT}/gap_to_rand.csv")
    L += ["", "### Added after the runs (diagnostics only)", "",
          "Gap to RAND on the same seed, clean main pool (Exp 1a) vs junk20 (target loss; negative = better than RAND):", "",
          "| Method | Main pool | Junk20 |", "|---|---|---|"]
    for m, r in gaps.iterrows():
        L.append(f"| {_label(m)} | {r['main_target_loss_diff_mean']:+.4f} ({int(r['main_target_loss_seeds_better'])}/{int(r['main_n_seeds'])}) | "
                 f"{r['junk20_target_loss_diff_mean']:+.4f} ({int(r['junk20_target_loss_seeds_better'])}/{int(r['junk20_n_seeds'])}) |")
    L += [""]
    L += [
          f"- Sampling limits under the frozen rule ({lim['n_active']} active clusters, τ = {lim['tau']}, ε = {lim['eps']}): "
          f"the 2 top-ranked clusters get at most {100 * lim['top2']:.1f}% of draws, the 2 bottom-ranked at least "
          f"{100 * lim['bottom2']:.1f}% (uniform: {100 * lim['uniform2']:.1f}%). The 2 random-token clusters hold 10% of the pool, "
          "so RAND gives them about 10%.", "",
          "Real (non-junk) examples trained, mean over seeds: " + "; ".join(
              f"{_label(m)} {r['real_examples_mean']:,.0f}" for m, r in t.iterrows()) + ".", "",
          "Share of the budget not spent on training (probing, WC backward passes): " + "; ".join(
              f"{_label(m)} {100 * r['overhead_share_mean']:.1f}%" for m, r in t.iterrows()) + ".", "",
          "Mean length of a trained example (tokens): " + "; ".join(
              f"{_label(m)} {r['tokens_per_example_mean']:.0f}" for m, r in t.iterrows()) + ".", "",
          "Mean rank of the junk clusters per scoring round (0 = scored lowest, 1 = highest; mean over the 2 clusters and 3 seeds):", "",
          "| Method | Junk kind | " + " | ".join(f"Round {i}" for i in sorted(rk["round"].unique())) + " |",
          "|---|---|" + "---|" * rk["round"].nunique()]
    rg = rk.groupby(["method", "kind", "round"])["rank_score"].mean()
    for m in [x for x in METHODS if x in set(rk["method"])]:
        for k in ("noise", "mismatch"):
            L.append(f"| {_label(m)} | {'random-token' if k == 'noise' else 'mismatched'} | "
                     + " | ".join(f"{rg[(m, k, i)]:.2f}" for i in sorted(rk["round"].unique())) + " |")
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
