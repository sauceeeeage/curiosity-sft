"""Exp 3 follow-ups (STATUS decision 33; plan and pre-set reading in
docs/proposals/exp3_followups.md, written before the runs). Tables from runs/ only.

1. T-LEARN on 5 paired seeds (0-4) vs RAND and vs SELF (WC-Count). RAND's and WC-Count's
   seeds 3-4 are the Exp 1a extra seeds. Pre-set: T-LEARN "beats RAND" only if it is lower on
   all 5 paired seeds; otherwise a tie. The same rule for the macro loss (exploratory).
2. T-LLM-SHUFFLED (T-LLM with its shortlist in random order), seeds 0-2, vs T-LLM, T-LLM-BLIND
   and RAND, plus the M7 judge diagnostics. Pre-set: "the list order hurts T-LLM" if SHUFFLED
   is lower than T-LLM on all 3 seeds; "the numbers (with recent picks) hurt" if SHUFFLED is
   higher than BLIND on all 3 seeds.

Writes results/exp3-followups/{tlearn_5seeds.csv, tlearn_5seeds_per_seed.csv,
tllm_shuffled.csv, tllm_shuffled_paired.csv, judge.csv, judge_runs.csv, tables.md}.
Usage: uv run python scripts/exp3_followups_results.py
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import finished_runs
from curiosity.analysis.tables import paired_vs, run_rows

sys.path.insert(0, os.path.dirname(__file__))
from m7_results import concentration, judge_diag, label  # noqa: E402

OUT = "results/exp3-followups"
BENCH = ["gsm8k", "genmath", "ifeval", "kodcode"]
LOSSES = ["target_loss", "target_loss_macro"]


def rows_for(spec: list[tuple[str, str, list[int]]]) -> pd.DataFrame:
    """spec: (exp, method, seeds) -> one row per finished run (run_rows), plus concentration."""
    df = run_rows(sorted({e for e, _, _ in spec}))
    keep = pd.Series(False, index=df.index)
    for e, m, seeds in spec:
        keep |= (df["exp"] == e) & (df["method"] == m) & df["seed"].isin(seeds)
    df = df[keep].copy()
    runs = [r for e in sorted({e for e, _, _ in spec}) for r in finished_runs(e)
            if r["dir"] in set(df["dir"])]
    return df.merge(pd.DataFrame([concentration(r) for r in runs]), on="dir") if runs else df


def cell(r, c, nd):
    m = r.get(f"{c}_diff_mean")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def tlearn_5seeds(L: list[str], seeds=(0, 1, 2, 3, 4)) -> None:
    seeds = list(seeds)
    df = rows_for([("exp1a", "rand", seeds), ("exp1a", "wc-count", seeds), ("exp3", "t-learn", seeds)])
    have = sorted(df.loc[df["method"] == "t-learn", "seed"])
    L += ["### 1. T-LEARN on 5 paired seeds (decision 33.3)", ""]
    if have != seeds:
        L += [f"(Waiting: T-LEARN has seeds {have}; the reading needs seeds {seeds}.)", ""]
        return
    per_seed = df.pivot_table(index="seed", columns="method", values=LOSSES)
    ps = pd.DataFrame({f"{c}_{ref}": per_seed[(c, "t-learn")] - per_seed[(c, ref)]
                       for c in LOSSES for ref in ("rand", "wc-count")})
    ps.to_csv(f"{OUT}/tlearn_5seeds_per_seed.csv")
    out = []
    for ref in ("rand", "wc-count"):
        p = paired_vs(df[df["method"].isin([ref, "t-learn"])], ref=ref).loc[["t-learn"]]
        p.insert(0, "reference", ref)
        out.append(p)
    tab = pd.concat(out)
    tab.to_csv(f"{OUT}/tlearn_5seeds.csv")
    L += ["T-LEARN minus the reference, same seed. Loss: negative = better; benchmarks: positive = better. "
          "(k/5) = seeds on which T-LEARN is better.", "",
          "| Reference | Target loss | Macro target loss (exploratory) | GSM8K | Gen. math | IFEval | KodCode |",
          "|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        L.append(f"| {label(r['reference'])} | " + " | ".join(
            [cell(r, c, 4) for c in LOSSES] + [cell(r, b, 1) for b in BENCH]) + " |")
    L += ["", "Per seed (T-LEARN minus the reference):", "",
          "| Seed | Target loss − RAND | Macro − RAND | Target loss − SELF | Macro − SELF |", "|---|---|---|---|---|"]
    for s, r in ps.iterrows():
        L.append(f"| {s} | {r['target_loss_rand']:+.5f} | {r['target_loss_macro_rand']:+.5f} | "
                 f"{r['target_loss_wc-count']:+.5f} | {r['target_loss_macro_wc-count']:+.5f} |")
    vr = tab[tab["reference"] == "rand"].iloc[0]
    n = int(vr["n_seeds"])
    for c, what in (("target_loss", "target loss (primary)"), ("target_loss_macro", "macro target loss (exploratory)")):
        k = int(vr[f"{c}_seeds_better"])
        verdict = "**beats RAND**" if k == n == len(seeds) else "**tie with RAND**"
        L.append("")
        L.append(f"- Pre-set reading, {what}: T-LEARN is lower than RAND on {k} of {n} paired seeds → {verdict}.")
    L.append("")


def tllm_shuffled(L: list[str]) -> None:
    seeds = [0, 1, 2]
    meths = ["t-llm", "t-llm-blind", "t-llm-shuffled"]
    df = rows_for([("exp1a", "rand", seeds)] + [("exp3", m, seeds) for m in meths])
    have = sorted(df.loc[df["method"] == "t-llm-shuffled", "seed"])
    L += ["### 2. T-LLM-SHUFFLED ablation (decision 33.4)", ""]
    if have != seeds:
        L += [f"(Waiting: T-LLM-SHUFFLED has seeds {have}; the reading needs seeds 0–2.)", ""]
        return
    cols = LOSSES + BENCH + ["examples", "repeat_share", "noise_share", "effective_clusters"]
    g = df.groupby("method")
    t = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    t = t.reindex(["rand"] + meths)
    t.to_csv(f"{OUT}/tllm_shuffled.csv")
    L += ["Seeds 0–2, mean ± std.", "",
          "| Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples | REPEAT | NOISE | Effective clusters |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        f = lambda c, nd: f"{r[c + '_mean']:.{nd}f} ± {r[c + '_std']:.{nd}f}"  # noqa: E731
        L.append(f"| {label(m)} | {f('target_loss', 4)} | {f('target_loss_macro', 4)} | "
                 + " | ".join(f(b, 1) for b in BENCH)
                 + f" | {r['examples_mean']:,.0f} | {100 * r['repeat_share_mean']:.1f}% | "
                   f"{100 * r['noise_share_mean']:.1f}% | {r['effective_clusters_mean']:.1f} |")
    pairs = [("t-llm", "t-llm-shuffled", "T-LLM-SHUFFLED − T-LLM (list order)"),
             ("t-llm-blind", "t-llm-shuffled", "T-LLM-SHUFFLED − T-LLM-BLIND (numbers + recent picks)"),
             ("rand", "t-llm-shuffled", "T-LLM-SHUFFLED − RAND")]
    out = []
    for ref, m, what in pairs:
        p = paired_vs(df[df["method"].isin([ref, m])], ref=ref).loc[[m]]
        p.insert(0, "comparison", what)
        out.append(p)
    pt = pd.concat(out)
    pt.to_csv(f"{OUT}/tllm_shuffled_paired.csv")
    L += ["", "Paired, same seed. Loss: negative = better. (k/3) = seeds on which T-LLM-SHUFFLED is better.", "",
          "| Comparison | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |",
          "|---|---|---|---|---|---|---|"]
    for _, r in pt.iterrows():
        L.append(f"| {r['comparison']} | " + " | ".join([cell(r, c, 4) for c in LOSSES]
                                                       + [cell(r, b, 1) for b in BENCH]) + " |")
    k_order = int(pt.iloc[0]["target_loss_seeds_better"])
    k_blind = 3 - int(pt.iloc[1]["target_loss_seeds_better"])  # seeds where SHUFFLED is higher than BLIND
    L += ["",
          f"- Pre-set reading, list order: T-LLM-SHUFFLED is lower than T-LLM on {k_order} of 3 seeds → "
          + ("**the list order hurts T-LLM**." if k_order == 3 else "**not shown**."),
          f"- Pre-set reading, numbers (with recent picks): T-LLM-SHUFFLED is higher than T-LLM-BLIND on "
          f"{k_blind} of 3 seeds → " + ("**they hurt**." if k_blind == 3 else "**not shown**."), ""]
    runs = [r for r in finished_runs("exp3") if r["method"] in meths and r["seed"] in seeds]
    jd = pd.DataFrame([judge_diag(r) for r in runs])
    jd.to_csv(f"{OUT}/judge.csv", index=False)
    L += ["Judge diagnostics (as in M7; seeds 0–2):", "",
          "| Method | Picks from the first third of a random-order list | Picks repeated from the last 2 rounds "
          "(their share of the shortlist) | REPEAT picked / shortlisted | NOISE picked / shortlisted | Failed attempts |",
          "|---|---|---|---|---|---|"]
    for m in meths:
        j = jd[jd["method"] == m]
        n_rand = j["picks_random_order"].sum()
        ft = (j["picks_in_first_third_random_order"] * j["picks_random_order"]).sum() / n_rand if n_rand else np.nan
        rep = j["t_llm_picks_repeated_from_last_2_rounds"].mean()
        sh = j["t_llm_shortlist_share_from_last_2_rounds"].mean()
        L.append(f"| {label(m)} | {100 * ft:.0f}% of {int(n_rand)} | "
                 + ("–" if pd.isna(rep) else f"{100 * rep:.0f}% ({100 * sh:.0f}%)")
                 + f" | {int(j['repeat_picked'].sum())} / {int(j['repeat_in_shortlist'].sum())} | "
                   f"{int(j['noise_picked'].sum())} / {int(j['noise_in_shortlist'].sum())} | "
                   f"{int(j['failed_attempts'].sum())} of {int(j['attempts'].sum())} |")
    # [post-hoc] per-run view: how much each judge run trained on the duplicated REPEAT cluster
    pr = df[df["method"].isin(meths)][["method", "seed", "target_loss", "repeat_share", "examples"]]
    pr = pr.sort_values(["method", "seed"])
    pr.to_csv(f"{OUT}/judge_runs.csv", index=False)
    rho, pval = spearmanr(pr["repeat_share"], pr["target_loss"])
    rho_n, _ = spearmanr(pr["examples"], pr["target_loss"])
    L += ["", "[post-hoc] Per run (LLM judges, seeds 0–2): target loss and the share of training examples from REPEAT.", "",
          "| Method | Seed | Target loss | REPEAT share | Examples |", "|---|---|---|---|---|"]
    for _, r in pr.iterrows():
        L.append(f"| {label(r['method'])} | {r['seed']} | {r['target_loss']:.4f} | {100 * r['repeat_share']:.1f}% | "
                 f"{r['examples']:,.0f} |")
    L += ["", f"- [post-hoc] Spearman ρ over these {len(pr)} runs: REPEAT share vs target loss {rho:+.2f} "
          f"(p = {pval:.2f}); examples trained vs target loss {rho_n:+.2f}.", ""]


def main():
    os.makedirs(OUT, exist_ok=True)
    L = ["<!-- Generated by scripts/exp3_followups_results.py -->", ""]
    tlearn_5seeds(L)
    tllm_shuffled(L)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
