"""M7 / Exp 3 (RQ3: does a teacher choose better than the learner itself?): tables from runs/.

Methods: T-LEARN, T-EXCESS, T-LLM, T-LLM-BLIND (runs/*_exp3_*), compared with RAND and
SELF on the same seed. SELF is the best Exp 1a measure (WC-Count, decision on the best
measure); RAND and SELF are the Exp 1a runs (PLAN §7: "reuse the Exp 1a runs"). Seeds 0-2.

Views (PLAN §8.2):
- Primary: final target loss on the full held-out set at equal charged FLOPs (F).
- Wall-clock-matched: each run's target loss at RAND's total charged GPU time (same seed).
  Charged GPU time = training + charged overhead, measured with CUDA events; evaluation and
  logging are not counted (STATUS decision 8). A second version also counts the LLM
  judge's load/unload time per round (logged as judge_load_s; not GPU compute).
- One-time costs added: each run's target loss at F minus its own one-time costs (the
  cached work it reads; results/one_time_costs.csv).

Read-off rule for the two curve views (the read-off falls in a run's last eighth):
  loss(x) = final full-set loss + [subset loss at x - subset loss at the end],
  where the subset curve is the fixed 500-example round subset measured at rounds 0-7
  plus the end point (scripts/end_subset_loss.py), linearly interpolated in x. A run
  that reaches the read-off point only after its end keeps its final loss.

Diagnostics: overhead, examples, planted-cluster shares, the effective number of clusters
trained on (exp of the entropy of the cluster shares; 34 = all equally), the LLM judge's
failures, position bias and planted-cluster picks, T-LEARN's prediction quality.

Writes results/exp3/: per_run.csv, table.csv, vs_rand.csv, vs_self.csv, views.csv,
views_paired.csv, judge.csv, t_learn_predictions.csv, one_time_by_method.csv, tables.md.

Usage: uv run python scripts/m7_results.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs, selection, target_loss_curve
from curiosity.analysis.style import METHOD_STYLE
from curiosity.analysis.tables import paired_vs, run_rows

OUT = "results/exp3"
SEEDS = [0, 1, 2]
TEACHERS = ["t-learn", "t-excess", "t-llm", "t-llm-blind"]
METHODS = ["rand", "wc-count"] + TEACHERS
# One-time items each method reads (results/one_time_costs.csv). Round-0 probe losses: every
# score-based method and T-LEARN (used_by column); T-LLM also reads them (the loss change it
# shows in round 1); T-LLM-BLIND sees no learner numbers. RAND reads none.
ONE_TIME = {"rand": [], "wc-count": ["probe_loss_round0"], "t-learn": ["probe_loss_round0"],
            "t-excess": ["probe_loss_round0", "probe_loss_teacher"],
            "t-llm": ["probe_loss_round0", "cluster_descriptions"],
            "t-llm-blind": ["cluster_descriptions"]}
MAIN_POOL_PROBES = 272  # loss probes in the main pool (selects the main-pool cache rows)
UNCHARGED = ("logging", "one_time")


def label(m):
    return "SELF (WC-Count)" if m == "wc-count" else METHOD_STYLE[m]["label"]


def load_runs():
    runs = [r for r in finished_runs("exp1a") if r["method"] in ("rand", "wc-count") and r["seed"] in SEEDS]
    runs += [r for r in finished_runs("exp3") if r["method"] in TEACHERS and r["seed"] in SEEDS]
    return runs


def one_time_costs() -> pd.DataFrame:
    ot = pd.read_csv("results/one_time_costs.csv")
    pick = {}
    for item in ("probe_loss_round0", "probe_loss_teacher"):
        rows = ot[(ot["item"] == item) & (ot["n_examples"] == MAIN_POOL_PROBES)]
        assert len(rows) == 1, (item, len(rows))
        pick[item] = rows.iloc[0]
    rows = ot[ot["item"] == "cluster_descriptions"]
    assert len(rows) == 1
    pick["cluster_descriptions"] = rows.iloc[0]
    out = []
    for m, items in ONE_TIME.items():
        out.append({"method": m, "items": " + ".join(items) or "none",
                    "one_time_flops": float(sum(pick[i]["flops"] for i in items)),
                    "one_time_gpu_s": float(sum(pick[i]["gpu_s"] for i in items))})
    return pd.DataFrame(out).set_index("method")


def curve(r: dict, end_sub: pd.DataFrame) -> pd.DataFrame:
    """Measurement points of one run: x in charged FLOPs, charged GPU-s, and charged GPU-s
    plus the judge's cumulative load time; subset target loss (rounds 0-7 and the end)."""
    tl = target_loss_curve(r)
    tl = tl[~tl["final"]].set_index("round")
    comp = {c["round"]: c for c in _jsonl(os.path.join(r["dir"], "compute.jsonl"))}
    load = {t["round"]: t.get("judge_load_s") or 0.0 for t in _jsonl(os.path.join(r["dir"], "teacher.jsonl"))}
    rows, cum_load = [], 0.0
    for rd in sorted(tl.index):
        cum_load += load.get(rd, 0.0)
        g = comp[rd]["gpu_s"]
        gs = sum(v for k, v in g.items() if k not in UNCHARGED)
        rows.append({"round": rd, "flops": tl.loc[rd, "charged_flops"], "gpu_s": gs,
                     "gpu_s_load": gs + cum_load, "subset": tl.loc[rd, "target_loss"]})
    s = r["summary"]
    g = s["compute"]["gpu_s"]
    gs = sum(v for k, v in g.items() if k not in UNCHARGED)
    cum_load += sum(v for k, v in load.items() if k > max(tl.index))
    e = end_sub.loc[r["dir"], "subset_end"]
    rows.append({"round": "end", "flops": s["charged_flops"], "gpu_s": gs, "gpu_s_load": gs + cum_load,
                 "subset": e})
    return pd.DataFrame(rows)


def read_off(c: pd.DataFrame, xcol: str, x: float, final_full: float) -> tuple[float, float]:
    """(loss at x on the full-set scale, fraction of the run's own end x)."""
    xs, ys = c[xcol].to_numpy(float), c["subset"].to_numpy(float)
    if x >= xs[-1]:
        return final_full, 1.0
    return final_full + float(np.interp(x, xs, ys)) - ys[-1], x / xs[-1]


def judge_diag(r: dict) -> dict:
    t = _jsonl(os.path.join(r["dir"], "teacher.jsonl"))
    first_third, n, rep, rep_avail, n_late = 0, 0, 0, 0, 0
    random_list = []
    for e in t:
        sl, picks = e["shortlist"], e["picks"]
        # T-LLM-BLIND and the T-LLM-SHUFFLED ablation (added Dec 4) show every shortlist in random order
        blind_or_first = r["method"] in ("t-llm-blind", "t-llm-shuffled") or e["round"] == 1
        if blind_or_first:  # shortlist in random order: position is uninformative
            pos = [sl.index(p) for p in picks if p in sl]
            first_third += sum(p < len(sl) / 3 for p in pos)
            n += len(pos)
            random_list.append(1)
    prev = {}
    for e in t:
        rd = e["round"]
        earlier = set(prev.get(rd - 1, [])) | set(prev.get(rd - 2, []))
        if r["method"] in ("t-llm", "t-llm-shuffled") and earlier:
            rep += sum(p in earlier for p in e["picks"])
            n_late += len(e["picks"])
            rep_avail += sum(c in earlier for c in e["shortlist"]) / len(e["shortlist"])
        prev[rd] = e["picks"]
    ids = cluster_ids(r["cfg"])
    planted = {"noise": ids["noise"], "repeat": ids["repeat"]}
    plant = {}
    for k, c in planted.items():
        c = int(c[0]) if isinstance(c, (list, tuple)) else int(c)
        plant[f"{k}_in_shortlist"] = sum(c in e["shortlist"] for e in t)
        plant[f"{k}_picked"] = sum(c in e["picks"] for e in t)
    n_rounds = len(t)
    attempts = [a for e in t for a in e.get("attempts", [])]
    return {"method": r["method"], "seed": r["seed"], "judge_rounds": n_rounds,
            "fallback_rounds": int(sum(e["fallback"] for e in t)),
            "failed_attempts": int(sum(bool(a.get("error")) for a in attempts)), "attempts": len(attempts),
            "picks_in_first_third_random_order": first_third / n if n else np.nan,
            "picks_random_order": n,
            "t_llm_picks_repeated_from_last_2_rounds": rep / n_late if n_late else np.nan,
            "t_llm_shortlist_share_from_last_2_rounds": rep_avail / sum(1 for e in t if e["round"] > 1) if n_late else np.nan,
            "judge_load_s": float(sum(e.get("judge_load_s") or 0.0 for e in t)),
            "judge_gpu_s": float(sum(e.get("teacher_gpu_s") or 0.0 for e in t)), **plant}


def concentration(r: dict) -> dict:
    """Effective number of clusters trained on: exp(entropy of the run's cluster shares)."""
    sh = selection(r)["cluster"].value_counts(normalize=True).to_numpy()
    tokens = _jsonl(os.path.join(r["dir"], "compute.jsonl"))[-1]["tokens"]["train"]
    return {"dir": r["dir"], "effective_clusters": float(np.exp(-(sh * np.log(sh)).sum())),
            "tokens_per_example": tokens / r["summary"]["examples_trained"]}


def t_learn_diag(r: dict) -> list[dict]:
    out = []
    for e in _jsonl(os.path.join(r["dir"], "teacher.jsonl")):
        if e.get("predicted") is None:
            continue
        obs = {int(k): v for k, v in e["observed"].items()}
        cl = sorted(obs)
        pred = [e["predicted"][c] for c in cl]
        rho = spearmanr(pred, [obs[c] for c in cl]).statistic if len(cl) > 2 else np.nan
        out.append({"seed": r["seed"], "round": e["round"], "n_probed": len(cl), "spearman_pred_vs_obs": rho,
                    "mean_abs_err": float(np.mean([abs(e["predicted"][c] - obs[c]) for c in cl]))})
    return out


def fmt_diff(r, c, nd=4, k=1.0):
    m = r.get(f"{c}_diff_mean")
    if m is None or pd.isna(m):
        return "–"
    return f"{k * m:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = load_runs()
    df = run_rows(["exp1a", "exp3"])
    df = df[df["dir"].isin([r["dir"] for r in runs])].copy()
    df = df.merge(pd.DataFrame([concentration(r) for r in runs]), on="dir")
    df.to_csv(f"{OUT}/per_run.csv", index=False)
    cols = ["target_loss", "target_loss_macro", "gsm8k", "genmath", "ifeval", "kodcode", "examples",
            "overhead_share", "noise_share", "repeat_share", "effective_clusters", "tokens_per_example"]
    g = df.groupby("method")
    t = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    t.insert(0, "n_seeds", g.size())
    t = t.reindex([m for m in METHODS if m in t.index])
    t.to_csv(f"{OUT}/table.csv")
    vr = paired_vs(df, ref="rand").reindex([m for m in METHODS if m != "rand"])
    vs = paired_vs(df, ref="wc-count").reindex(TEACHERS)
    vr.to_csv(f"{OUT}/vs_rand.csv")
    vs.to_csv(f"{OUT}/vs_self.csv")

    L = ["<!-- Generated by scripts/m7_results.py -->", "",
         "### Exp 3: teachers vs SELF and RAND (seeds 0–2; mean ± std; primary view: equal charged FLOPs)", "",
         "| Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples | Overhead | NOISE | REPEAT | Effective clusters | Tokens per example |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        L.append(f"| {label(m)} | {r['target_loss_mean']:.4f} ± {r['target_loss_std']:.4f} | "
                 f"{r['target_loss_macro_mean']:.4f} ± {r['target_loss_macro_std']:.4f} | "
                 + " | ".join(f"{r[f'{c}_mean']:.1f} ± {r[f'{c}_std']:.1f}" for c in ["gsm8k", "genmath", "ifeval", "kodcode"])
                 + f" | {r['examples_mean']:,.0f} | {100 * r['overhead_share_mean']:.1f}% | "
                 f"{100 * r['noise_share_mean']:.1f}% | {100 * r['repeat_share_mean']:.1f}% | "
                 f"{r['effective_clusters_mean']:.1f} | {r['tokens_per_example_mean']:.0f} |")
    for name, p in (("RAND", vr), ("SELF (WC-Count)", vs)):
        L += ["", f"### Primary view, paired: method minus {name} (same seed)", "",
              "Loss: negative = better. Benchmarks: positive = better. (k/3) = seeds on which the method is better.", "",
              "| Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|---|"]
        for m, r in p.iterrows():
            L.append(f"| {label(m)} | {fmt_diff(r, 'target_loss')} | {fmt_diff(r, 'target_loss_macro')} | "
                     + " | ".join(fmt_diff(r, c, 1) for c in ["gsm8k", "genmath", "ifeval", "kodcode"]) + " |")

    # ---- curve-based views
    ot = one_time_costs()
    ot.to_csv(f"{OUT}/one_time_by_method.csv")
    end_path = f"{OUT}/end_subset_loss.csv"
    if os.path.exists(end_path):
        end_sub = pd.read_csv(end_path).set_index("dir")
        missing = [r["dir"] for r in runs if r["dir"] not in end_sub.index]
        assert not missing, f"no end-of-run subset loss for {missing}"
        assert (end_sub["full_abs_diff"] < 1e-4).all()
        curves = {r["dir"]: curve(r, end_sub) for r in runs}
        F = runs[0]["summary"]["budget_flops"]
        rand_t = {r["seed"]: curves[r["dir"]].iloc[-1]["gpu_s"] for r in runs if r["method"] == "rand"}
        vrows = []
        for r in runs:
            c, fin = curves[r["dir"]], r["summary"]["final_target_loss"]
            wc, wf = read_off(c, "gpu_s", rand_t[r["seed"]], fin)
            wl, wlf = read_off(c, "gpu_s_load", rand_t[r["seed"]], fin)
            oc, of = read_off(c, "flops", F - ot.loc[r["method"], "one_time_flops"], fin)
            vrows.append({"method": r["method"], "seed": r["seed"], "primary": fin,
                          "charged_gpu_s": c.iloc[-1]["gpu_s"], "charged_gpu_s_incl_judge_load": c.iloc[-1]["gpu_s_load"],
                          "rand_gpu_s": rand_t[r["seed"]],
                          "wallclock": wc, "wallclock_frac_of_run": wf,
                          "wallclock_incl_load": wl, "wallclock_incl_load_frac_of_run": wlf,
                          "onetime_added": oc, "onetime_frac_of_run": of})
        views = pd.DataFrame(vrows)
        views.to_csv(f"{OUT}/views.csv", index=False)
        pv = []
        for ref in ("rand", "wc-count"):
            for view in ("primary", "wallclock", "wallclock_incl_load", "onetime_added"):
                base = views[views["method"] == ref].set_index("seed")[view]
                for m in METHODS:
                    if m == ref:
                        continue
                    v = views[views["method"] == m].set_index("seed")[view]
                    d = (v - base).dropna()
                    pv.append({"vs": ref, "view": view, "method": m, "diff_mean": d.mean(),
                               "diff_std": d.std(ddof=1), "seeds_better": int((d < 0).sum()), "n_seeds": len(d)})
        pv = pd.DataFrame(pv)
        pv.to_csv(f"{OUT}/views_paired.csv", index=False)
        vm = views.groupby("method")[["charged_gpu_s", "charged_gpu_s_incl_judge_load", "wallclock_frac_of_run",
                                       "wallclock_incl_load_frac_of_run", "onetime_frac_of_run"]].mean()
        L += ["", "### Curve-based views (PLAN §8.2): method minus RAND and minus SELF, same seed", "",
              "Wall-clock: target loss at RAND's total charged GPU time. One-time costs added: target loss at F minus the "
              "method's one-time costs. Read off the run's own curve (rule in the script docstring). Negative = better; "
              "(k/3) = seeds better.", "",
              "| Method | Charged GPU-s | Judge load s | One-time cost (% of F) | Read-off (wall-clock, % of run) | "
              "Read-off (one-time, % of run) |", "|---|---|---|---|---|---|"]
        for m in METHODS:
            r = vm.loc[m]
            L.append(f"| {label(m)} | {r['charged_gpu_s']:.0f} | {r['charged_gpu_s_incl_judge_load'] - r['charged_gpu_s']:.0f} | "
                     f"{100 * ot.loc[m, 'one_time_flops'] / F:.1f}% ({ot.loc[m, 'items']}) | "
                     f"{100 * r['wallclock_frac_of_run']:.1f}% | {100 * r['onetime_frac_of_run']:.1f}% |")
        for ref, name in (("rand", "RAND"), ("wc-count", "SELF (WC-Count)")):
            L += ["", f"Minus {name}:", "",
                  "| Method | Primary (equal FLOPs) | Wall-clock | Wall-clock incl. judge load | One-time costs added |",
                  "|---|---|---|---|---|"]
            for m in METHODS:
                if m == ref:
                    continue
                cells = []
                for view in ("primary", "wallclock", "wallclock_incl_load", "onetime_added"):
                    r = pv[(pv["vs"] == ref) & (pv["view"] == view) & (pv["method"] == m)].iloc[0]
                    cells.append(f"{r['diff_mean']:+.4f} ({r['seeds_better']}/{r['n_seeds']})")
                L.append(f"| {label(m)} | " + " | ".join(cells) + " |")
    else:
        L += ["", f"(Curve-based views: waiting for {end_path}.)"]

    # ---- diagnostics
    jd = pd.DataFrame([judge_diag(r) for r in runs if r["method"] in ("t-llm", "t-llm-blind")])
    jd.to_csv(f"{OUT}/judge.csv", index=False)
    tl = pd.DataFrame([x for r in runs if r["method"] == "t-learn" for x in t_learn_diag(r)])
    tl.to_csv(f"{OUT}/t_learn_predictions.csv", index=False)
    L += ["", "### Diagnostics", ""]
    for m, gj in jd.groupby("method"):
        s = gj.sum(numeric_only=True)
        L.append(f"- {label(m)}: {int(s['judge_rounds'])} judge calls over 3 seeds, {int(s['fallback_rounds'])} fell back to "
                 f"uniform, {int(s['failed_attempts'])} of {int(s['attempts'])} attempts failed validation. "
                 f"Where the shortlist was in random order ({int(s['picks_random_order'])} picks), "
                 f"{100 * (gj['picks_in_first_third_random_order'] * gj['picks_random_order']).sum() / s['picks_random_order']:.0f}% "
                 f"of picks came from the first third of the list (33% if position didn't matter). "
                 f"Judge load/unload: {gj['judge_load_s'].mean():.0f} s per run; judge generation {gj['judge_gpu_s'].mean():.1f} GPU-s per run.")
        L.append(f"  - Planted clusters: NOISE was on the shortlist {int(s['noise_in_shortlist'])} times and picked "
                 f"{int(s['noise_picked'])} times; REPEAT on the shortlist {int(s['repeat_in_shortlist'])} times and picked "
                 f"{int(s['repeat_picked'])} times.")
        if m == "t-llm":
            L.append(f"  - Rounds 2–7: {100 * gj['t_llm_picks_repeated_from_last_2_rounds'].mean():.0f}% of T-LLM's picks repeat "
                     f"a pick from the previous two rounds; such clusters fill "
                     f"{100 * gj['t_llm_shortlist_share_from_last_2_rounds'].mean():.0f}% of its shortlist (they are listed first).")
    if len(tl):
        L.append(f"- T-LEARN's predictions vs the observed score on the clusters it probed (rounds 2–7, about 9 "
                 f"clusters per round): mean Spearman {tl['spearman_pred_vs_obs'].mean():.2f} "
                 f"(per-seed means {', '.join(f'{v:.2f}' for v in tl.groupby('seed')['spearman_pred_vs_obs'].mean())}).")
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
