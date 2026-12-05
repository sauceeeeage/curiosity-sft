"""Appendix-only log analyses for M12 (PLAN §13; STATUS decision 37.3). No training; reads runs/ only.
All definitions below were fixed before computing anything.

1. Boredom check (PLAN §13, human-likeness): does a cluster's share drop once its probe loss plateaus?
   Exp 1a, seeds 0-2. At each scoring round r = 2..7, a cluster has "plateaued" if its relative probe-loss
   drop since the previous round, (L(r-1) - L(r)) / L(r-1), is in the bottom quarter of that round's
   clusters (within the run). Response: the cluster's share of training in the stretch after round r
   minus its share in the stretch after round r-1 (8 equal stretches of the budget, rounds at r/8 of F).
   Boredom index = mean response of plateaued clusters minus mean response of the others, in percentage
   points; negative = their share drops (boredom-like). RAND and UNIF don't use the probes (null
   references). For LP-rel the index is mechanical: its score *is* the relative drop.
   Also the REPEAT case: REPEAT's probe loss per round (with GOLD-ref's AI2-SFT floor) and its share per
   stretch for RAND, LP-rel and GOLD-ref.

2. GOLD-self after the fact (PLAN §4 and §13 A6): GOLD-ref's score with the floor taken from the
   learner's own history instead of AI2-SFT. For each cluster, fit L(n) = E + B (n + 1)^(-alpha) to its
   probe losses up to round r, where n = examples trained from the cluster before that probe (as ADO
   does per domain); E is kept between 0 and the lowest loss seen, B >= 0, alpha in [0.01, 3]. Needs at
   least 4 rounds with n > 0 (so from round 4 on); until then the score is 0.5 (neutral). Then
   f = (L(0) - L(r)) / (L(0) - E), clamped to [0, 1] (f = 1 if L(0) - E < 0.05), score = 1 - 2 |f - 0.5|.
   Computed on the Exp 1a GOLD-ref runs' logged probe losses (seeds 0-2); compared with GOLD-ref's logged
   scores, round by round (Spearman rank correlation over the active clusters).
   [post hoc, decision 37.3] The same on the junk test's GOLD-ref runs: the rank GOLD-self would have
   given the mismatched-reply junk clusters (0 = lowest-scored active cluster, 1 = highest, as the
   selector ranks), against GOLD-ref's logged rank. Caveat: both are computed on GOLD-ref's trajectories
   (its choices decided what was trained); a live GOLD-self run would have seen different data.

Writes results/human_likeness/: boredom_by_run.csv, boredom.csv, repeat_case.csv, gold_self_scores.csv,
gold_self_vs_ref.csv, junk_gold_self_ranks.csv, tables.md.
Usage: uv run python scripts/human_likeness.py
"""

import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

from curiosity.analysis.load import cluster_ids, finished_runs, probe_losses, selection, window_shares
from curiosity.selectors.score_based import rank_normalize

OUT = "results/human_likeness"
SEEDS = [0, 1, 2]
N_WIN = 8
METHODS = ["rand", "unif", "high-loss", "lp-rel", "lp-abs", "wc-adam", "wc-count", "gold-ref"]
LABEL = {"rand": "RAND", "unif": "UNIF", "high-loss": "HIGH-LOSS", "lp-rel": "LP-rel", "lp-abs": "LP-abs",
         "wc-adam": "WC-Adam", "wc-count": "WC-Count", "gold-ref": "GOLD-ref"}
MIN_GAP = 0.05  # as GOLD-ref


def loss_table(run) -> pd.DataFrame:
    """[round x cluster] probe loss, scoring rounds 0-7 (not the final logging-only probe)."""
    sc = probe_losses(run)
    sc = sc[~sc["final"].astype(bool)]
    return sc.pivot_table(index="round", columns="cluster", values="probe_loss")


# ------------------------------------------------------------------------------------- boredom
def boredom(runs, ids):
    rows = []
    n_clusters = ids["repeat"] + 1
    for run in runs:
        L = loss_table(run)
        sh = window_shares(selection(run), N_WIN, n_clusters)
        for r in range(2, 8):
            drop = (L.loc[r - 1] - L.loc[r]) / L.loc[r - 1]
            plateau = drop <= drop.quantile(0.25)
            resp = pd.Series(sh[r] - sh[r - 1], index=range(n_clusters)).reindex(drop.index)
            rows.append({"method": run["method"], "seed": run["seed"], "round": r,
                         "plateau_response_pp": 100 * resp[plateau].mean(),
                         "other_response_pp": 100 * resp[~plateau].mean()})
    d = pd.DataFrame(rows)
    d["boredom_index_pp"] = d["plateau_response_pp"] - d["other_response_pp"]
    by_run = d.groupby(["method", "seed"])["boredom_index_pp"].mean().reset_index()
    return d, by_run


def repeat_case(runs, ids, ref_floor):
    rows = []
    n_clusters = ids["repeat"] + 1
    for run in runs:
        if run["method"] not in ("rand", "lp-rel", "gold-ref"):
            continue
        L = loss_table(run)[ids["repeat"]]
        sh = window_shares(selection(run), N_WIN, n_clusters)[:, ids["repeat"]]
        for r in range(8):
            rows.append({"method": run["method"], "seed": run["seed"], "round": r, "repeat_probe_loss": L.loc[r],
                         "repeat_share_after_round": sh[r], "ai2_sft_floor": ref_floor})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ GOLD-self
def _curve(n, E, B, a):
    return E + B * (n + 1.0) ** (-a)


def trained_before_probes(run, n_clusters) -> pd.DataFrame:
    """[round x cluster] examples trained from each cluster before that round's probe."""
    sc = probe_losses(run)
    sc = sc[~sc["final"].astype(bool)]
    at = sc.groupby("round")["charged_flops"].first() / run["summary"]["budget_flops"]
    sel = selection(run)
    out = {}
    for r, frac in at.items():
        cl = sel.loc[sel["progress"] < frac - 1e-12, "cluster"].to_numpy()
        out[r] = np.bincount(cl, minlength=n_clusters)[:n_clusters] if len(cl) else np.zeros(n_clusters, int)
    return pd.DataFrame(out).T


def gold_self_scores(L: pd.DataFrame, N: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """[round x cluster] GOLD-self raw score at rounds 1-7, and the number of failed fits."""
    scores, failed = {}, 0
    for r in range(1, 8):
        s = {}
        for c in L.columns:
            n, y = N.loc[:r, c].to_numpy(float), L.loc[:r, c].to_numpy(float)
            if (n[1:] > 0).sum() < 4:
                s[c] = 0.5
                continue
            lo = float(y.min())
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    (E, B, a), _ = curve_fit(_curve, n, y, p0=[0.8 * lo, max(y[0] - 0.8 * lo, 1e-3), 0.5],
                                             bounds=([0.0, 0.0, 0.01], [max(lo, 1e-9), np.inf, 3.0]), maxfev=20000)
            except (RuntimeError, ValueError):
                failed += 1
                s[c] = 0.5
                continue
            gap = y[0] - E
            f = 1.0 if gap < MIN_GAP else float(np.clip((y[0] - y[-1]) / gap, 0, 1))
            s[c] = 1.0 - 2.0 * abs(f - 0.5)
        scores[r] = s
    return pd.DataFrame(scores).T, failed


def logged(run, key) -> pd.DataFrame:
    sc = probe_losses(run)
    sc = sc[~sc["final"].astype(bool) & sc[key].notna()] if key in sc else sc.iloc[0:0]
    return sc.pivot_table(index="round", columns="cluster", values=key)


def gold_self_vs_ref(runs, ids):
    rows, score_rows, failed = [], [], 0
    n_clusters = ids["repeat"] + 1
    for run in runs:
        L, N = loss_table(run), trained_before_probes(run, n_clusters)
        S, nf = gold_self_scores(L, N)
        failed += nf
        ref = logged(run, "raw_score")
        act = logged(run, "active").astype(bool)
        for r in range(1, 8):
            a = act.loc[r]
            cl = a.index[a.to_numpy()]
            for c in L.columns:
                score_rows.append({"seed": run["seed"], "round": r, "cluster": c, "gold_self": S.loc[r, c],
                                   "gold_ref": ref.loc[r, c] if c in ref.columns else np.nan})
            if r >= 4:
                rho = spearmanr(S.loc[r, cl], ref.loc[r, cl]).statistic
                top_self = set(S.loc[r, cl].sort_values(ascending=False).index[:8])
                top_ref = set(ref.loc[r, cl].sort_values(ascending=False).index[:8])
                rs, rr = rank_normalize(S.loc[r].reindex(range(n_clusters)).to_numpy(), np.isin(range(n_clusters), cl)), \
                    rank_normalize(ref.loc[r].reindex(range(n_clusters)).to_numpy(), np.isin(range(n_clusters), cl))
                rows.append({"seed": run["seed"], "round": r, "spearman": rho, "top8_overlap": len(top_self & top_ref),
                             "repeat_rank_self": rs[ids["repeat"]], "repeat_rank_ref": rr[ids["repeat"]],
                             "noise_rank_self": rs[ids["noise"]], "noise_rank_ref": rr[ids["noise"]]})
    return pd.DataFrame(rows), pd.DataFrame(score_rows), failed


def junk_ranks(junk_runs, jids):
    rows, failed = [], 0
    n_clusters = max(max(jids["real"]), jids["repeat"], max(jids["junk"])) + 1
    kind = {int(c): k for c, k in jids["junk_kind"].items()}
    for run in junk_runs:
        L, N = loss_table(run), trained_before_probes(run, n_clusters)
        S, nf = gold_self_scores(L, N)
        failed += nf
        ref_rank = logged(run, "rank_score")
        act = logged(run, "active").astype(bool)
        for r in range(1, 8):
            active = act.loc[r].reindex(range(n_clusters)).fillna(False).to_numpy(bool)
            rs = rank_normalize(S.loc[r].reindex(range(n_clusters)).fillna(0.5).to_numpy(), active)
            for k in ("mismatch", "noise"):
                cl = [c for c, v in kind.items() if v == k and active[c]]
                rows.append({"seed": run["seed"], "round": r, "kind": k,
                             "gold_self_rank": float(np.mean(rs[cl])),
                             "gold_ref_rank": float(ref_rank.loc[r, cl].mean())})
    return pd.DataFrame(rows), failed


# ----------------------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    runs = [r for r in finished_runs("exp1a") if r["seed"] in SEEDS and r["method"] in METHODS]
    ids = cluster_ids(runs[0]["cfg"])
    L = ["<!-- Generated by scripts/human_likeness.py -->", "",
         "Appendix-only log analyses (PLAN §13; decision 37.3). Definitions fixed before computing; see the script's docstring.", ""]

    per_round, by_run = boredom(runs, ids)
    per_round.to_csv(f"{OUT}/boredom.csv", index=False)
    by_run.to_csv(f"{OUT}/boredom_by_run.csv", index=False)
    L += ["### 1. Boredom check: does a cluster's share drop once its probe loss plateaus? (Exp 1a, seeds 0–2)", "",
          "Plateaued = bottom quarter of relative probe-loss drop at that round. Boredom index = share change of plateaued "
          "clusters minus the others' (percentage points, next stretch of training; negative = boredom-like). "
          "Mean over rounds 2–7, then over seeds.", "",
          "| Method | Seed 0 | Seed 1 | Seed 2 | Mean | Seeds negative |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        v = by_run[by_run["method"] == m].sort_values("seed")["boredom_index_pp"].to_numpy()
        note = " (no probes used: null reference)" if m in ("rand", "unif") else (" (mechanical: its score is the drop)" if m == "lp-rel" else "")
        L.append(f"| {LABEL[m]}{note} | " + " | ".join(f"{x:+.3f}" for x in v) + f" | {v.mean():+.3f} | {(v < 0).sum()}/{len(v)} |")

    ref_floor = pd.read_csv("results/main/ref_probe_losses.csv")
    floor = float(ref_floor.set_index("cluster").loc[ids["repeat"], "ref_loss"])  # AI2-SFT's probe loss
    rc = repeat_case(runs, ids, floor)
    rc.to_csv(f"{OUT}/repeat_case.csv", index=False)
    m = rc.groupby(["method", "round"])[["repeat_probe_loss", "repeat_share_after_round"]].mean()
    L += ["", f"**The REPEAT case** (mean over seeds 0–2). GOLD-ref's floor for REPEAT (AI2-SFT's probe loss): {floor:.3f}.", "",
          "| | " + " | ".join(f"Round {r}" for r in range(8)) + " |", "|---" * 9 + "|"]
    for meth in ("lp-rel", "gold-ref"):
        L.append(f"| REPEAT probe loss, {LABEL[meth]} | " + " | ".join(f"{m.loc[(meth, r), 'repeat_probe_loss']:.3f}" for r in range(8)) + " |")
    for meth in ("rand", "lp-rel", "gold-ref"):
        L.append(f"| REPEAT share after the round, {LABEL[meth]} | " + " | ".join(f"{100 * m.loc[(meth, r), 'repeat_share_after_round']:.1f}%" for r in range(8)) + " |")

    gruns = [r for r in runs if r["method"] == "gold-ref"]
    cmp_, scores, failed = gold_self_vs_ref(gruns, ids)
    cmp_.to_csv(f"{OUT}/gold_self_vs_ref.csv", index=False)
    scores.to_csv(f"{OUT}/gold_self_scores.csv", index=False)
    g = cmp_.groupby("round")
    L += ["", "### 2. GOLD-self after the fact vs GOLD-ref (Exp 1a GOLD-ref runs, seeds 0–2)", "",
          "GOLD-self is neutral (0.5 for every cluster) until a cluster has 4 rounds of training data, i.e. rounds 1–3. "
          f"Failed curve fits (scored neutral): {failed}.", "",
          "| Round | Spearman ρ, GOLD-self vs GOLD-ref (mean; per seed) | Top-8 overlap (of 8) | REPEAT rank, self / ref | NOISE rank, self / ref |",
          "|---|---|---|---|---|"]
    for r, x in g:
        L.append(f"| {r} | {x['spearman'].mean():+.2f} ({', '.join(f'{v:+.2f}' for v in x['spearman'])}) | "
                 f"{x['top8_overlap'].mean():.1f} | {x['repeat_rank_self'].mean():.2f} / {x['repeat_rank_ref'].mean():.2f} | "
                 f"{x['noise_rank_self'].mean():.2f} / {x['noise_rank_ref'].mean():.2f} |")

    jruns = [r for r in finished_runs("junk20") if r["seed"] in SEEDS and r["method"] == "gold-ref"]
    jids = cluster_ids(jruns[0]["cfg"])
    jr, jfailed = junk_ranks(jruns, jids)
    jr.to_csv(f"{OUT}/junk_gold_self_ranks.csv", index=False)
    t = jr.groupby(["kind", "round"])[["gold_self_rank", "gold_ref_rank"]].mean()
    L += ["", "### [post hoc, decision 37.3] Junk test: how GOLD-self would have ranked the junk clusters (GOLD-ref junk runs, seeds 0–2)", "",
          "Mean rank among active clusters (0 = lowest-scored, 1 = highest). GOLD-ref's rank is the one it logged; GOLD-self's is "
          "computed afterwards on the same runs' probe losses (GOLD-ref's trajectories). Rounds 1–3: GOLD-self is neutral for every "
          f"cluster, so every rank ties at 0.5. Failed curve fits: {jfailed}.", "",
          "| Junk | Score | " + " | ".join(f"Round {r}" for r in range(1, 8)) + " |", "|---|---" + "|---" * 7 + "|"]
    for k, lab in (("mismatch", "mismatched replies"), ("noise", "random tokens")):
        for col_, nm in (("gold_ref_rank", "GOLD-ref (logged)"), ("gold_self_rank", "GOLD-self (after the fact)")):
            L.append(f"| {lab} | {nm} | " + " | ".join(f"{t.loc[(k, r), col_]:.2f}" for r in range(1, 8)) + " |")
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
