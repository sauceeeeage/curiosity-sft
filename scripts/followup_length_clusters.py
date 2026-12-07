"""D and E1 (post hoc, Dec 7; CPU, logged numbers; exploratory, descriptive).

D. For each real cluster: mean reply length in the pool (assistant tokens); T-LEARN's and RAND-short's
   training share relative to RAND (seeds 5-9, selection.jsonl); and each one's per-cluster loss gap to RAND
   on the balanced set (seeds 5-9, same seed). Questions: are the small clusters T-LEARN over-weights the
   short-reply clusters? Do T-LEARN's and RAND-short's per-cluster gains line up (Spearman over the 32
   clusters)?
E1. From the logged Exp 1a WC-Count runs (main pool, seeds 0-4): per round 1-7, the rank correlation
   (Spearman, 32 real clusters) between each cluster's WC-Count score (wc_count_x1_A) and (a) the mean reply
   length of its 4 WC probes, (b) its mean reply length in the pool; then averaged over rounds and seeds.
   Descriptive only (E2 is the real test).

Outputs: results/followups/length_clusters.csv, length_clusters_e1.csv, length_clusters.md
Usage: uv run python scripts/followup_length_clusters.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, finished_runs

OUT = "results/followups"
POOL = "data/pools/main"
NC, REAL = 34, 32
NEW = range(5, 10)


def shares(exp, method, seeds):
    out = {}
    for r in finished_runs(exp):
        if r["method"] == method and r["seed"] in seeds:
            cnt = np.zeros(NC)
            for s in _jsonl(os.path.join(r["dir"], "selection.jsonl")):
                cnt += np.bincount(s["clusters"], minlength=NC)
            out[r["seed"]] = cnt / cnt.sum()
    assert sorted(out) == list(seeds), (exp, method)
    return out


def balanced_gaps(exp, method):
    """Per-cluster loss minus RAND's, balanced set, seeds 5-9."""
    g = []
    for s in NEW:
        with open(f"{OUT}/scores/{exp}_{method}_s{s}.json") as f:
            a = json.load(f)["sets"]["fresh_balanced"]["per_cluster"]
        with open(f"{OUT}/scores/exp1a_rand_s{s}.json") as f:
            b = json.load(f)["sets"]["fresh_balanced"]["per_cluster"]
        g.append([a[str(c)] - b[str(c)] for c in range(REAL)])
    return np.mean(g, 0)


def main():
    pool = pd.read_parquet(os.path.join(POOL, "pool.parquet"), columns=["cluster", "kind", "n_asst_tokens"])
    real = pool[pool["kind"] == "real"]
    reply = real.groupby("cluster")["n_asst_tokens"].mean().reindex(range(REAL)).to_numpy()
    pool_share = (pool.groupby("cluster").size().reindex(range(NC)).to_numpy() / len(pool))[:REAL]
    small = set(np.argsort(pool_share, kind="stable")[:11].tolist())
    rd, tl, rs = shares("exp1a", "rand", NEW), shares("exp3", "t-learn", NEW), shares("fu-main", "rand-short", NEW)
    m = {k: np.mean([v[s] for s in NEW], 0)[:REAL] for k, v in (("rand", rd), ("tl", tl), ("rs", rs))}
    g_tl, g_rs = balanced_gaps("exp3", "t-learn"), balanced_gaps("fu-main", "rand-short")
    d = pd.DataFrame({"cluster": range(REAL), "pool_share": pool_share, "small": [c in small for c in range(REAL)],
                      "reply_tokens_pool": reply, "tlearn_x_rand": m["tl"] / m["rand"], "randshort_x_rand": m["rs"] / m["rand"],
                      "gap_tlearn_bal": g_tl, "gap_randshort_bal": g_rs})
    d["reply_rank"] = d["reply_tokens_pool"].rank().astype(int)  # 1 = shortest replies
    d.to_csv(f"{OUT}/length_clusters.csv", index=False)
    over = d[d.tlearn_x_rand >= 1.5].sort_values("tlearn_x_rand", ascending=False)
    rho = lambda a, b: spearmanr(a, b)[0]  # noqa: E731
    L = ["# D and E1: cluster reply length vs what T-LEARN and RAND-short train on (post hoc, exploratory)", "",
         "## D. Per cluster (32 real clusters; shares and gaps from seeds 5–9; gaps on the balanced set)", "",
         f"- Reply length vs training share relative to RAND (Spearman): T-LEARN {rho(d.reply_tokens_pool, d.tlearn_x_rand):+.2f}, "
         f"RAND-short {rho(d.reply_tokens_pool, d.randshort_x_rand):+.2f} (negative = more weight on short-reply clusters).",
         f"- T-LEARN's and RAND-short's per-cluster gains vs RAND line up: Spearman {rho(d.gap_tlearn_bal, d.gap_randshort_bal):+.2f}.",
         f"- Reply length vs per-cluster gain: T-LEARN {rho(d.reply_tokens_pool, d.gap_tlearn_bal):+.2f}, RAND-short "
         f"{rho(d.reply_tokens_pool, d.gap_randshort_bal):+.2f} (positive = bigger gains, i.e. more negative gaps, on "
         "short-reply clusters).",
         f"- The clusters T-LEARN over-weights (≥ 1.5× RAND's share, seeds 5–9): {len(over)}; their reply-length ranks "
         f"(1 = shortest of 32): {', '.join(f'{int(r.cluster)}: {int(r.reply_rank)}' for _, r in over.iterrows())}; "
         f"of these, small clusters: {int(over.small.sum())}.", "",
         "| Cluster | Small | Pool share | Mean reply tokens (rank) | T-LEARN × RAND | RAND-short × RAND | T-LEARN gap | RAND-short gap |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in d.sort_values("reply_tokens_pool").iterrows():
        L.append(f"| {int(r.cluster)} | {'yes' if r.small else ''} | {r.pool_share:.1%} | {r.reply_tokens_pool:.0f} ({int(r.reply_rank)}) | "
                 f"{r.tlearn_x_rand:.2f} | {r.randshort_x_rand:.2f} | {r.gap_tlearn_bal:+.4f} | {r.gap_randshort_bal:+.4f} |")
    # ---- E1
    probes = pd.read_parquet(os.path.join(POOL, "probes.parquet"), columns=["cluster", "wc_probe", "n_asst_tokens"])
    pr = probes[probes.wc_probe].groupby("cluster")["n_asst_tokens"].mean().reindex(range(REAL)).to_numpy()
    rows = []
    for r in finished_runs("exp1a"):
        if r["method"] != "wc-count" or r["seed"] not in range(5):
            continue
        sc = pd.DataFrame(_jsonl(os.path.join(r["dir"], "scores.jsonl")))
        for rd_ in range(1, 8):
            x = sc[(sc["round"] == rd_) & (~sc["final"]) & (sc["cluster"] < REAL)].set_index("cluster").reindex(range(REAL))
            w = x["wc_count_x1_A"].to_numpy()
            rows.append({"seed": r["seed"], "round": rd_, "rho_probe_reply": rho(w, pr), "rho_pool_reply": rho(w, reply)})
    e1 = pd.DataFrame(rows)
    e1.to_csv(f"{OUT}/length_clusters_e1.csv", index=False)
    by_round = e1.groupby("round")[["rho_probe_reply", "rho_pool_reply"]].mean()
    L += ["", "## E1. WC-Count score vs reply length across clusters (logged Exp 1a WC-Count runs, seeds 0–4; descriptive)", "",
          f"Averaged over rounds 1–7 and seeds: Spearman with the WC probes' mean reply length {e1.rho_probe_reply.mean():+.2f}; "
          f"with the pool's mean reply length {e1.rho_pool_reply.mean():+.2f} (negative = shorter-reply clusters score higher).", "",
          "| Round | vs WC probes' reply length | vs pool reply length |", "|---|---|---|"]
    for rd_, r in by_round.iterrows():
        L.append(f"| {rd_} | {r.rho_probe_reply:+.2f} | {r.rho_pool_reply:+.2f} |")
    with open(f"{OUT}/length_clusters.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
