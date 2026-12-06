"""P3 (follow-ups after Exp 3; CPU, logged numbers): which clusters does T-LEARN over-weight compared
with RAND and with WC-Count (main pool, seeds 0-4), what are they about, are they the same across
seeds, and are they the small clusters behind its cluster-balanced gain?

Definitions, fixed before looking:
- Training share of a cluster in a run = its examples trained / all examples trained (selection.jsonl).
- Weight ratio vs a reference method = T-LEARN's mean share over seeds 0-4 / the reference's mean
  share over seeds 0-4. Over-weighted: ratio >= 1.5. Under-weighted: ratio <= 1/1.5.
- Same across seeds: the per-seed ratio (T-LEARN seed s / reference seed s) is >= 1.5 in k of 5
  seeds (reported as k/5); also the mean Spearman correlation of the per-seed ratios between every
  pair of seeds (all 34 clusters).
- Small clusters: the 11 real clusters with the smallest pool share (as in last night's C).
- Contribution to the cluster-balanced gain: the cluster's loss gap to RAND (T-LEARN minus RAND,
  same seed, mean over seeds 0-4) divided by 32, so the contributions of the 32 real clusters add up
  to the cluster-balanced gap. On the old held-out set (end of run, per_cluster in eval.jsonl);
  on the fresh balanced set too once its scores exist (results/followups/scores/).
- "What they are about": the cluster descriptions written for T-LLM (data/pools/main/
  cluster_descriptions.json) and two sample prompts from the pool (shortened).

Outputs: results/followups/p3_overweight.csv, results/followups/p3_overweight.md
Usage: uv run python scripts/followup_p3_overweight.py
"""

import json
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, finished_runs

OUT = "results/followups"
POOL = "data/pools/main"
SEEDS = range(5)
NC = 34
RATIO = 1.5


def shares(exp, method):
    out = {}
    for r in finished_runs(exp):
        if r["method"] == method and r["seed"] in SEEDS:
            cnt = np.zeros(NC)
            for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")):
                cnt += np.bincount(s["clusters"], minlength=NC)
            out[r["seed"]] = cnt / cnt.sum()
    assert sorted(out) == list(SEEDS), (exp, method, sorted(out))
    return out


def final_per_cluster(exp, method):
    out = {}
    for r in finished_runs(exp):
        if r["method"] == method and r["seed"] in SEEDS:
            ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("final") and e.get("task") == "target_loss"]
            out[r["seed"]] = {int(k): v for k, v in ev[-1]["per_cluster"].items()}
    return out


def fresh_per_cluster(exp, method, key="fresh_balanced"):
    out = {}
    for s in SEEDS:
        p = f"{OUT}/scores/{exp}_{method}_s{s}.json"
        if os.path.exists(p):
            with open(p) as f:
                out[s] = {int(k): v for k, v in json.load(f)["sets"][key]["per_cluster"].items()}
    return out if len(out) == len(SEEDS) else None


def main():
    pool = pd.read_parquet(os.path.join(POOL, "pool.parquet"), columns=["cluster", "messages"])
    pool_share = pool.groupby("cluster").size().reindex(range(NC)).to_numpy() / len(pool)
    small = set(np.argsort(pool_share[:32], kind="stable")[:11].tolist())
    with open(os.path.join(POOL, "cluster_descriptions.json")) as f:
        desc = json.load(f)["descriptions"]
    tl, rd, wc = shares("exp3", "t-learn"), shares("exp1a", "rand"), shares("exp1a", "wc-count")
    m = {k: np.mean([v[s] for s in SEEDS], 0) for k, v in (("tl", tl), ("rand", rd), ("wc", wc))}
    rows = []
    gaps_old = {s: None for s in SEEDS}
    lt, lr = final_per_cluster("exp3", "t-learn"), final_per_cluster("exp1a", "rand")
    ft, fr = fresh_per_cluster("exp3", "t-learn"), fresh_per_cluster("exp1a", "rand")
    for c in range(NC):
        r_rand = m["tl"][c] / m["rand"][c]
        r_wc = m["tl"][c] / m["wc"][c]
        k_rand = sum(tl[s][c] / rd[s][c] >= RATIO for s in SEEDS)
        k_wc = sum(tl[s][c] / wc[s][c] >= RATIO for s in SEEDS)
        gap_old = np.mean([lt[s][c] - lr[s][c] for s in SEEDS]) if c < 32 else np.nan
        gap_fresh = np.mean([ft[s][c] - fr[s][c] for s in SEEDS]) if (ft and fr and c < 32) else np.nan
        msgs = pool[pool["cluster"] == c]["messages"].head(2).tolist()
        sample = " | ".join(" ".join(list(mm)[0]["content"].split())[:90] for mm in msgs)
        label = "NOISE (planted)" if c == 32 else "REPEAT (planted)" if c == 33 else desc.get(str(c), "")
        rows.append({"cluster": c, "pool_share": pool_share[c], "small": c in small,
                     "share_rand": m["rand"][c], "share_wc": m["wc"][c], "share_tlearn": m["tl"][c],
                     "ratio_vs_rand": r_rand, "k_seeds_ge1.5_vs_rand": k_rand,
                     "ratio_vs_wc": r_wc, "k_seeds_ge1.5_vs_wc": k_wc,
                     "gap_old": gap_old, "contrib_old": gap_old / 32 if c < 32 else np.nan,
                     "gap_fresh_bal": gap_fresh, "contrib_fresh_bal": gap_fresh / 32 if c < 32 else np.nan,
                     "about": label, "sample_prompts": sample})
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(f"{OUT}/p3_overweight.csv", index=False)

    def seed_corr(ref):
        lr_ = {s: np.log(tl[s] / ref[s]) for s in SEEDS}
        return float(np.mean([spearmanr(lr_[a], lr_[b])[0] for a, b in combinations(SEEDS, 2)]))

    over_r = df[df["ratio_vs_rand"] >= RATIO]
    over_w = df[df["ratio_vs_wc"] >= RATIO]
    under_r = df[(df["ratio_vs_rand"] <= 1 / RATIO)]
    macro_old = df["contrib_old"].sum()
    L = ["# P3. Which clusters does T-LEARN over-weight? (main pool, seeds 0-4; CPU, logged numbers)", "",
         f"Over-weighted = T-LEARN's mean training share >= {RATIO}x the reference's; k/5 = seeds where the "
         f"same-seed ratio is >= {RATIO}. Small = the 11 real clusters with the smallest pool share. Gap = "
         "T-LEARN minus RAND per-cluster loss (old held-out set, mean of seeds 0-4); contribution = gap/32 "
         "(the 32 contributions add up to the cluster-balanced gap).", "",
         f"Cluster-balanced gap on the old set: {macro_old:+.4f}. Seed agreement of the per-cluster weight "
         f"ratios (mean pairwise Spearman over 34 clusters): vs RAND {seed_corr(rd):.2f}, vs WC-Count {seed_corr(wc):.2f}.", ""]

    def table(d, title):
        fresh = "" if df["contrib_fresh_bal"].isna().all() else (
            f"; on the fresh balanced set {d['contrib_fresh_bal'].sum():+.4f} of {df['contrib_fresh_bal'].sum():+.4f}")
        L.append(f"**{title}** ({len(d)} clusters; {int(d['small'].sum())} of them small; their summed contribution "
                 f"to the cluster-balanced gap: old set {d['contrib_old'].sum():+.4f} of {macro_old:+.4f}{fresh})")
        L.append("")
        L.append("| Cluster | Pool share | Small | RAND | WC-Count | T-LEARN | x RAND (k/5) | x WC-Count (k/5) | Gap (old) | Gap (fresh bal.) | About |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in d.sort_values("ratio_vs_rand", ascending=False).iterrows():
            L.append(f"| {r.cluster} | {r.pool_share:.1%} | {'yes' if r.small else ''} | {r.share_rand:.1%} | {r.share_wc:.1%} | "
                     f"{r.share_tlearn:.1%} | {r.ratio_vs_rand:.2f} ({r['k_seeds_ge1.5_vs_rand']}/5) | "
                     f"{r.ratio_vs_wc:.2f} ({r['k_seeds_ge1.5_vs_wc']}/5) | {r.gap_old:+.4f} | "
                     f"{'' if np.isnan(r.gap_fresh_bal) else f'{r.gap_fresh_bal:+.4f}'} | {r.about} |")
        L.append("")

    table(over_r, f"Over-weighted vs RAND (>= {RATIO}x)")
    table(over_w, f"Over-weighted vs WC-Count (>= {RATIO}x)")
    table(under_r, f"Under-weighted vs RAND (<= 1/{RATIO})")
    L.append("Two sample prompts per over-weighted cluster (shortened):")
    L.append("")
    for _, r in pd.concat([over_r, over_w]).drop_duplicates("cluster").iterrows():
        L.append(f"- {r.cluster}: {r.sample_prompts}")
    with open(f"{OUT}/p3_overweight.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
