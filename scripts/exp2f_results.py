"""Exp 2 follow-ups ("added after M6", STATUS decision 32.2; plan in
docs/proposals/exp2_followups.md, fixed before the runs). Tables from runs/ only.

Arms (WC-Count's examples, replayed from the base model):
- source LR, seeds 0-2: original, shuffled, easy-to-hard (M6); easy-to-hard-clean and
  hard-to-easy-clean (real examples sorted by base-model loss; NOISE and REPEAT at random
  positions);
- constant LR, seeds 0-1: shuffled (M6) and easy-to-hard-clean.

Writes to results/exp2-followup/:
- per_run.csv, table.csv       every run; mean and std per arm
- vs_shuffled.csv              each arm minus shuffled, same seed and LR (pre-set comparisons)
- lr_check.csv                 easy-to-hard-clean minus shuffled under the source LR and under
                               the constant LR, on the same seeds (0-1)
- domain_positions.csv         per arm and domain: mean training position (0 = start, 1 = end)
                               and the share of the domain's examples in each quarter
- cluster_position_loss.csv    per arm, seed and cluster: mean training position and final
                               held-out loss minus shuffled's (exploratory)
- position_vs_loss.csv         per arm: rank correlation of the two (exploratory)
- tables.md                    markdown for the report

Usage: uv run python scripts/exp2f_results.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, finished_runs
from curiosity.analysis.tables import final_per_cluster_loss, mean_std, paired_vs, run_rows

sys.path.insert(0, os.path.dirname(__file__))
from m3_results import DOMAINS  # noqa: E402  (code, math, instruction-following sources)

OUT = "results/exp2-followup"
EXPS = ["exp2", "exp2-constlr", "exp2-followup", "exp2-followup-constlr"]
ARMS = ["order-original", "order-shuffled", "order-easy-to-hard", "order-easy-to-hard-clean",
        "order-hard-to-easy-clean", "order-shuffled+const-lr", "order-easy-to-hard-clean+const-lr"]
LABEL = {"order-original": "original", "order-shuffled": "shuffled",
         "order-easy-to-hard": "easy-to-hard (M6: junk at the end)",
         "order-easy-to-hard-clean": "easy-to-hard, cleaned", "order-hard-to-easy-clean": "hard-to-easy, cleaned",
         "order-shuffled+const-lr": "shuffled, constant LR",
         "order-easy-to-hard-clean+const-lr": "easy-to-hard cleaned, constant LR"}
BENCH = ["gsm8k", "genmath", "ifeval", "kodcode"]
DOMAIN_ORDER = ["math", "code", "instruction_following", "other", "planted (NOISE, REPEAT)"]


def arm_of(exp: str, method: str) -> str:
    return method + ("+const-lr" if exp.endswith("constlr") else "")


def domain_map() -> dict[str, str]:
    pool = pd.read_parquet("data/pools/main/pool.parquet", columns=["id", "source", "kind"])
    out = {}
    for i, src, kind in zip(pool["id"], pool["source"], pool["kind"]):
        if kind != "real":
            out[i] = "planted (NOISE, REPEAT)"
        else:
            out[i] = next((d for d, S in DOMAINS.items() if src in S), "other")
    return out


def positions(r: dict) -> tuple[list[str], np.ndarray]:
    """Trained example ids in order and each one's position in training (0 = first, 1 = last)."""
    ids = [i for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")) for i in s["ids"]]
    return ids, (np.arange(len(ids)) + 0.5) / len(ids)


def _d(r, c, nd):
    return f"{r[f'{c}_diff_mean']:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def _ms(r, c, nd):
    m, s = r.get(f"{c}_mean"), r.get(f"{c}_std")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    df = run_rows(EXPS)
    df = df[df["method"].isin([a.replace("+const-lr", "") for a in ARMS])]
    df["arm"] = [arm_of(e, m) for e, m in zip(df["exp"], df["method"])]
    df = df[df["arm"].isin(ARMS)]
    df.to_csv(f"{OUT}/per_run.csv", index=False)
    arms = [a for a in ARMS if a in set(df["arm"])]
    t = mean_std(df.assign(method=df["arm"]), by="arm").reindex(arms)
    t.to_csv(f"{OUT}/table.csv")

    # pre-set: each arm minus shuffled, same seed and same LR
    vs = []
    for ref, members in [("order-shuffled", [a for a in arms if not a.endswith("+const-lr") and a != "order-shuffled"]),
                         ("order-shuffled+const-lr", [a for a in arms if a.endswith("+const-lr") and a != "order-shuffled+const-lr"])]:
        sub = df[df["arm"].isin(members + [ref])].assign(method=lambda d: d["arm"])
        if ref in set(sub["arm"]) and len(members) and set(members) & set(sub["arm"]):
            vs.append(paired_vs(sub, ref=ref).reindex([m for m in members if m in set(sub["arm"])]))
    vs = pd.concat(vs) if vs else pd.DataFrame()
    vs.to_csv(f"{OUT}/vs_shuffled.csv")

    # does LR decay hide (or create) a curriculum effect? easy-to-hard-clean minus shuffled,
    # under each LR, on the seeds both arms have (0-1)
    lr_rows = []
    for a, b, what in [("order-easy-to-hard-clean", "order-shuffled", "source LR"),
                       ("order-easy-to-hard-clean+const-lr", "order-shuffled+const-lr", "constant LR")]:
        seeds = set(df.loc[df["arm"] == "order-easy-to-hard-clean+const-lr", "seed"])
        sub = df[df["arm"].isin([a, b]) & df["seed"].isin(seeds)].assign(method=lambda d: d["arm"])
        if {a, b} <= set(sub["arm"]):
            p = paired_vs(sub, ref=b).loc[[a]]
            p.insert(0, "lr", what)
            lr_rows.append(p)
    lr = pd.concat(lr_rows) if lr_rows else pd.DataFrame()
    lr.to_csv(f"{OUT}/lr_check.csv")

    # what was trained early vs late, per domain
    dom = domain_map()
    runs = {(arm_of(e, r["method"]), r["seed"]): r for e in EXPS for r in finished_runs(e)
            if arm_of(e, r["method"]) in arms}
    drows, crows = [], []
    shuffled_pcl = {s: final_per_cluster_loss(r) for (a, s), r in runs.items() if a == "order-shuffled"}
    shuffled_pcl_c = {s: final_per_cluster_loss(r) for (a, s), r in runs.items() if a == "order-shuffled+const-lr"}
    for (a, seed), r in runs.items():
        ids, pos = positions(r)
        d = np.array([dom[i] for i in ids])
        for name in DOMAIN_ORDER:
            m = d == name
            if not m.any():
                continue
            q = np.histogram(pos[m], bins=[0, 0.25, 0.5, 0.75, 1.0])[0] / m.sum()
            drows.append({"arm": a, "seed": seed, "domain": name, "n": int(m.sum()),
                          "mean_position": float(pos[m].mean()),
                          **{f"q{k + 1}_share": float(v) for k, v in enumerate(q)}})
        ref = (shuffled_pcl_c if a.endswith("+const-lr") else shuffled_pcl).get(seed)
        if ref is None or a in ("order-shuffled", "order-shuffled+const-lr"):
            continue
        pcl = final_per_cluster_loss(r)
        cl = np.array([c for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")) for c in s["clusters"]])
        for c in sorted(pcl):
            m = cl == c
            if m.any():
                crows.append({"arm": a, "seed": seed, "cluster": c, "n": int(m.sum()),
                              "mean_position": float(pos[m].mean()),
                              "loss_minus_shuffled": pcl[c] - ref[c]})
    dpos = pd.DataFrame(drows)
    dpos.to_csv(f"{OUT}/domain_positions.csv", index=False)
    cpl = pd.DataFrame(crows)
    cpl.to_csv(f"{OUT}/cluster_position_loss.csv", index=False)
    corr = []
    for a, g in cpl.groupby("arm") if len(cpl) else []:
        rho, p = spearmanr(g["mean_position"], g["loss_minus_shuffled"])
        corr.append({"arm": a, "n_points": len(g), "spearman_position_vs_loss": rho, "p_value": p})
    corr = pd.DataFrame(corr)
    corr.to_csv(f"{OUT}/position_vs_loss.csv", index=False)

    L = ["<!-- Generated by scripts/exp2f_results.py -->", "",
         "### Exp 2 follow-ups (added after M6): WC-Count's examples replayed (mean ± std over seeds)", "",
         "| Arm | Seeds | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |",
         "|---|---|---|---|---|---|---|---|"]
    for a, r in t.iterrows():
        L.append(f"| {LABEL[a]} | {r['seeds']} | {_ms(r, 'target_loss', 4)} | {_ms(r, 'target_loss_macro', 4)} | "
                 + " | ".join(_ms(r, c, 1) for c in BENCH) + " |")
    if len(vs):
        L += ["", "### Each arm minus shuffled (same seed, same LR schedule)", "",
              "Loss: negative = better. Benchmarks: positive = better. (k/n) = seeds on which the arm is better.", "",
              "| Arm | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|---|"]
        for a, r in vs.iterrows():
            L.append(f"| {LABEL[a]} | " + " | ".join(_d(r, c, nd) for c, nd in
                                                     [("target_loss", 4), ("target_loss_macro", 4)] + [(b, 1) for b in BENCH]) + " |")
    if len(lr):
        L += ["", "### Does LR decay hide a curriculum effect? easy-to-hard (cleaned) minus shuffled, seeds 0–1", "",
              "| LR schedule | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|---|"]
        for _, r in lr.iterrows():
            L.append(f"| {r['lr']} | " + " | ".join(_d(r, c, nd) for c, nd in
                                                    [("target_loss", 4), ("target_loss_macro", 4)] + [(b, 1) for b in BENCH]) + " |")
    if len(dpos):
        mp = dpos.groupby(["arm", "domain"])[["mean_position", "q1_share", "q4_share"]].mean()
        share = dpos.groupby(["arm", "domain"])["n"].mean()
        L += ["", "### What was trained early vs late, per domain (mean over seeds)", "",
              "Mean position: 0 = start of training, 1 = end (0.50 = spread evenly). "
              "First / last quarter: share of the domain's examples trained in that quarter (0.25 = even).", "",
              "| Arm | " + " | ".join(f"{d} (mean pos.; first / last quarter)" for d in DOMAIN_ORDER) + " |",
              "|---|" + "---|" * len(DOMAIN_ORDER)]
        for a in arms:
            cells = []
            for d in DOMAIN_ORDER:
                if (a, d) in mp.index:
                    v = mp.loc[(a, d)]
                    cells.append(f"{v['mean_position']:.2f}; {v['q1_share']:.2f} / {v['q4_share']:.2f}")
                else:
                    cells.append("–")
            L.append(f"| {LABEL[a]} | " + " | ".join(cells) + " |")
        L += ["", "Examples per run, by domain (mean): " + ", ".join(
            f"{d} {share.xs(d, level='domain').mean():,.0f}" for d in DOMAIN_ORDER if d in share.index.get_level_values(1)) + "."]
    if len(corr):
        L += ["", "### Exploratory: are the clusters trained early the ones that end up worse? (per cluster, vs shuffled)", "",
              "Rank correlation between a cluster's mean training position and its final held-out loss minus shuffled's "
              "(same seed). Negative = clusters trained early end up relatively worse (a forgetting signature).", "",
              "| Arm | Points (clusters × seeds) | Spearman ρ | p |", "|---|---|---|---|"]
        for _, r in corr.iterrows():
            L.append(f"| {LABEL[r['arm']]} | {r['n_points']} | {r['spearman_position_vs_loss']:+.2f} | {r['p_value']:.3f} |")
    L += post_hoc(runs, arms)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def post_hoc(runs: dict, arms: list[str]) -> list[str]:
    """Added after the runs (not pre-set): the easy-to-hard runs often reply with nothing.
    - empty_replies.csv: per run and benchmark, the share of empty replies and the median
      reply length in words; for IFEval also how many empty replies the checker passed (a
      check: none do)
    - reply_length_by_tenth.csv: per run, the median reply length (assistant tokens) of the
      examples trained in each tenth of training."""
    n_asst = pd.read_parquet("data/pools/main/pool.parquet", columns=["id", "n_asst_tokens"]) \
        .set_index("id")["n_asst_tokens"]
    erows, lrows = [], []
    for (a, seed), r in runs.items():
        gens = {g["id"]: g["reply"] for g in _jsonl(os.path.join(r["dir"], "generations_every_run.jsonl"))}
        for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")):
            if e.get("task") not in ("gsm8k_test", "genmath", "ifeval", "kodcode_heldout"):
                continue
            empty = np.array([gens[it["id"]].strip() == "" for it in e["items"]])
            row = {"arm": a, "seed": seed, "task": e["task"], "n": len(empty),
                   "empty_share": float(empty.mean()), "score": e["score"],
                   "median_reply_words": float(np.median([len(gens[it["id"]].split()) for it in e["items"]]))}
            if e["task"] == "ifeval":
                ok = np.array([it["loose"] for it in e["items"]], dtype=bool)
                row["empty_passed"] = int((ok & empty).sum())
            erows.append(row)
        ids, _ = positions(r)
        tenths = np.array_split(n_asst.loc[ids].to_numpy(), 10)
        lrows.append({"arm": a, "seed": seed, **{f"t{k + 1}": float(np.median(t)) for k, t in enumerate(tenths)}})
    emp = pd.DataFrame(erows).sort_values(["arm", "seed", "task"])
    emp.to_csv(f"{OUT}/empty_replies.csv", index=False)
    rl = pd.DataFrame(lrows).sort_values(["arm", "seed"])
    rl.to_csv(f"{OUT}/reply_length_by_tenth.csv", index=False)

    L = ["", "### Added after the runs (not pre-set): empty replies", "",
         "Share of benchmark replies that are empty, and the median GSM8K reply length (mean over seeds). "
         "Every empty reply is scored as a "
         f"failure (empty IFEval replies the checker passed: {int(emp['empty_passed'].sum())}).", "",
         "| Arm | GSM8K empty | Gen. math empty | IFEval empty | KodCode empty | GSM8K median reply (words) |",
         "|---|---|---|---|---|---|"]
    m = emp.groupby(["arm", "task"])[["empty_share", "median_reply_words"]].mean()
    for a in arms:
        if (a, "ifeval") not in m.index:
            continue
        cells = [f"{100 * m.loc[(a, t), 'empty_share']:.1f}%" for t in ("gsm8k_test", "genmath", "ifeval", "kodcode_heldout")]
        L.append(f"| {LABEL[a]} | " + " | ".join(cells) + f" | {m.loc[(a, 'gsm8k_test'), 'median_reply_words']:.0f} |")
    lm = rl.groupby("arm")[[f"t{k}" for k in range(1, 11)]].mean()
    L += ["", "### Added after the runs (not pre-set): reply length of the trained examples over training", "",
          "Median reply length (assistant tokens) of the examples trained in each tenth of training "
          "(mean over seeds).", "",
          "| Arm | " + " | ".join(f"{k}" for k in range(1, 11)) + " |", "|---|" + "---|" * 10]
    for a in arms:
        if a in lm.index:
            L.append(f"| {LABEL[a]} | " + " | ".join(f"{v:.0f}" for v in lm.loc[a]) + " |")
    return L


if __name__ == "__main__":
    main()
