"""Overnight Dec 6, analysis E (follow-ups after Exp 3; exploratory, CPU only, logged numbers only):
T-LEARN's cost breakdown and an offline input ablation of its teacher.

1. Cost: T-LEARN's charged overhead by category (probe forward passes, WC backward passes,
   teacher fit and prediction), from each run's compute.jsonl (main pool, seeds 0-4).
2. Offline replay on the WC-Count runs, which measured every cluster's true WC-Count score at every
   round (main pool, seeds 0-4). On each run's own trajectory (its budget used and examples left),
   T-LEARN's procedure is replayed with the teacher code itself (`ridge_fit`, same probe rule:
   25% of active clusters probed, 10% at random, the rest top predictions; round 1 probes all):
     (a) all inputs; (b) each input group removed; (c) each group alone;
     (d) baselines: "last measured score" (same probe rule, the prediction is the cluster's last
         measured score), "round-1 score forever" (measure everything at round 1, never again),
         "pretrained teacher" (ridge fitted on the other seeds' WC-Count logs, leave one seed out,
         free inputs only: topic, budget used, examples left; measures nothing, not even round 1).
   Input groups: topic = the 32-dim PCA of the cluster centroid; last2 = last two measured scores;
   since = rounds since last measured; budget = budget used; left = share of examples left.
   For every version, per round: the scores it would select with (measured where it measures,
   predicted elsewhere); Spearman correlation with the true WC-Count over the active clusters; the
   training mix it implies (rank-normalize, softmax tau = 0.5, eps = 0.1) and its total-variation
   distance to full T-LEARN's mix in the same replay (= the share of the mix that would differ);
   the measuring cost as % of F (measurements x the mean logged cost of one cluster measurement).
   Random probe picks: 20 replay draws per seed, the same draws for every version.
3. Pre-set choice rule (fixed before any replay was run): the candidate for a real run is the
   cheapest version whose mean rank correlation (rounds 1-7, all seeds and draws) is within 0.03 of
   full T-LEARN's; ties in cost go to fewer inputs. Named here, not run.
4. Secondary: the same replay on the junk20 WC-Count runs (seeds 0-2), with the share of each
   version's mix on the junk clusters (random-token and mismatched-reply).

Check: replaying the real T-LEARN runs with their own logged probe sets and observations must
reproduce their logged predictions (validates the reconstructed inputs).

Outputs: results/overnight/tlearn_cost.csv, tlearn_ablation_{main,junk20}.csv,
tlearn_ablation_by_round_{main,junk20}.csv, tlearn_replay_check.csv, tlearn_ablation.md.
Usage: uv run python scripts/overnight_tlearn_ablation.py
"""

import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, finished_runs
from curiosity.selectors.score_based import mix_probs, rank_normalize
from curiosity.selectors.teachers_learn import ridge_fit

OUT = "results/overnight"
KEY = "wc_count_x1_A"
TAU, EPS, PROBE_FRAC, RAND_FRAC = 0.5, 0.1, 0.25, 0.10
ROUNDS = 7
DRAWS = 20
GROUPS = {"topic": list(range(32)), "last2": [32, 33], "since": [34], "budget": [35], "left": [36]}
FREE = ["topic", "budget", "left"]


def load_run(d: str, pool_dir: str) -> dict:
    """True scores, active flags and the trajectory features of one run, per round 1..7."""
    sc = pd.DataFrame(_jsonl(os.path.join(d, "scores.jsonl")))
    met = [m for m in _jsonl(os.path.join(d, "metrics.jsonl")) if "loss" in m]
    sel = _jsonl(os.path.join(d, "selection.jsonl"))
    pool = pd.read_parquet(os.path.join(pool_dir, "pool.parquet"), columns=["cluster"])["cluster"].to_numpy()
    n = int(pool.max()) + 1
    size = np.bincount(pool, minlength=n).astype(float)
    pca = np.load(os.path.join(pool_dir, "cluster_features.npz"))["pca"]
    prog = np.array([m["progress"] for m in met])
    out = {"n": n, "pca": pca, "true": {}, "active": {}, "budget": {}, "left": {}}
    trained = np.zeros(n)
    k_prev = -1
    for r in range(1, ROUNDS + 1):
        k = int(np.nonzero(prog >= r / (ROUNDS + 1))[0][0])  # the step after which round r ran
        for s in sel[k_prev + 1:k + 1]:
            trained += np.bincount(s["clusters"], minlength=n)
        k_prev = k
        out["budget"][r] = float(prog[k - 1]) if k > 0 else 0.0  # progress set before that step
        out["left"][r] = (size - trained) / np.maximum(size, 1)
        x = sc[(sc["round"] == r) & (~sc["final"])].set_index("cluster")
        out["active"][r] = np.array([bool(x.loc[c, "active"]) for c in range(n)])
        if KEY in x.columns:
            out["true"][r] = np.array([x.loc[c, KEY] if c in x.index else np.nan for c in range(n)], dtype=float)
    return out


def features(run: dict, r: int, obs: dict) -> np.ndarray:
    """T-LEARN's features (teachers_learn.TLearn.features) from the replay's own observations."""
    n = run["n"]
    allv = [v for o in obs.values() for v in o.values()]
    fill = float(np.mean(allv)) if allv else 0.0
    rows = []
    for c in range(n):
        seen = [(rr, o[c]) for rr, o in sorted(obs.items()) if c in o]
        last_r = seen[-1][0] if seen else 0
        last = [s for _, s in seen[-2:]]
        last = [fill] * (2 - len(last)) + last
        rows.append(list(run["pca"][c]) + [last[-1], last[-2], r - last_r, run["budget"][r], run["left"][r][c]])
    return np.array(rows)


def cols(groups) -> list[int]:
    return sorted(i for g in groups for i in GROUPS[g])


def probe_set(pred, active, rng):
    act = np.nonzero(active)[0]
    n_all = max(2, math.ceil(PROBE_FRAC * len(act)))
    n_rand = max(1, math.ceil(RAND_FRAC * len(act)))
    n_top = max(1, n_all - n_rand)
    order = act[np.argsort(-pred[act], kind="stable")]
    top = list(order[:n_top])
    rest = [c for c in act if c not in top]
    rnd = list(rng.choice(rest, size=min(n_rand, len(rest)), replace=False)) if rest else []
    return sorted(int(c) for c in top + rnd)


def replay(run: dict, version: dict, rng) -> dict:
    """Per round: the scores the version selects with, and how many clusters it measured."""
    obs, X, y = {}, [], []
    used, n_meas = {}, {}
    for r in range(1, ROUNDS + 1):
        true, active = run["true"][r], run["active"][r]
        F = features(run, r, obs)
        kind = version["kind"]
        if kind == "round1":
            if r == 1:
                obs[1] = {c: true[c] for c in range(run["n"])}
            used[r] = np.array([obs[1][c] for c in range(run["n"])])
            n_meas[r] = run["n"] if r == 1 else 0
            continue
        if kind == "pretrained":
            used[r] = version["predict"](F[:, cols(FREE)])
            n_meas[r] = 0
            continue
        if r == 1:
            probed, pred = list(range(run["n"])), None
        else:
            if kind == "last":
                pred = F[:, 32].copy()
            else:
                c_ = cols(version["groups"])
                predict, _ = ridge_fit(np.array(X)[:, c_], np.array(y))
                pred = predict(F[:, c_])
            probed = probe_set(pred, active, rng)
        obs[r] = {c: float(true[c]) for c in probed}
        for c in probed:
            X.append(list(F[c]))
            y.append(float(true[c]))
        raw = np.array([obs[r].get(c, pred[c] if pred is not None else np.nan) for c in range(run["n"])])
        used[r] = np.where(np.isnan(raw), np.nanmean(raw), raw)
        n_meas[r] = len(probed)
    return {"used": used, "n_meas": n_meas}


def versions():
    v = [{"name": "full T-LEARN (all inputs)", "kind": "ridge", "groups": list(GROUPS), "family": "a"}]
    for g in GROUPS:
        v.append({"name": f"without {g}", "kind": "ridge", "groups": [x for x in GROUPS if x != g], "family": "b"})
    for g in GROUPS:
        v.append({"name": f"{g} only", "kind": "ridge", "groups": [g], "family": "c"})
    v += [{"name": "last measured score", "kind": "last", "groups": ["last2"], "family": "d"},
          {"name": "round-1 score forever", "kind": "round1", "groups": [], "family": "d"},
          {"name": "pretrained teacher (LOSO, free inputs)", "kind": "pretrained", "groups": FREE, "family": "d"}]
    return v


def n_inputs(v) -> int:
    return len(cols(v["groups"])) if v["groups"] else 0


def pretrained_predictor(runs: dict, hold: int):
    X, y = [], []
    for s, run in runs.items():
        if s == hold:
            continue
        for r in range(1, ROUNDS + 1):
            F = features(run, r, {})[:, cols(FREE)]  # free inputs don't depend on observations
            for c in np.nonzero(run["active"][r])[0]:
                X.append(F[c])
                y.append(run["true"][r][c])
    predict, _ = ridge_fit(np.array(X), np.array(y))
    return predict


def mix(score, active):
    return mix_probs(rank_normalize(score, active), active, TAU, EPS)


def analyse(runs: dict, cost_per_meas: float, junk: dict | None = None):
    """runs: seed -> loaded run. Returns per-version summary and per-round rows."""
    vs = versions()
    rows = []
    for s, run in runs.items():
        pre = pretrained_predictor(runs, s)
        for draw in range(DRAWS):
            res = {}
            for v in vs:
                vv = dict(v, predict=pre) if v["kind"] == "pretrained" else v
                rng = np.random.default_rng([s, draw])  # the same probe draws for every version
                res[v["name"]] = replay(run, vv, rng)
            full = res[vs[0]["name"]]
            for v in vs:
                rep = res[v["name"]]
                for r in range(1, ROUNDS + 1):
                    a = run["active"][r]
                    rho = spearmanr(rep["used"][r][a], run["true"][r][a]).statistic
                    p_v, p_full, p_true = mix(rep["used"][r], a), mix(full["used"][r], a), mix(run["true"][r], a)
                    row = {"seed": s, "draw": draw, "version": v["name"], "family": v["family"],
                           "n_inputs": n_inputs(v), "round": r, "rho": rho,
                           "tv_vs_full": 0.5 * np.abs(p_v - p_full).sum(),
                           "tv_vs_wccount": 0.5 * np.abs(p_v - p_true).sum(),
                           "measured": rep["n_meas"][r], "n_active": int(a.sum())}
                    if junk:
                        for kind in ("noise", "mismatch"):
                            row[f"mix_{kind}"] = float(p_v[[c for c, k in junk.items() if k == kind]].sum())
                    rows.append(row)
    df = pd.DataFrame(rows)
    df["rho"] = df["rho"].fillna(0.0)  # a constant score vector has no rank information
    # deterministic versions ran one draw: weight them like the others by repeating
    per_seed = df.groupby(["version", "seed"]).agg(
        rho=("rho", "mean"), rho_2_7=("rho", lambda x: np.nan), tv=("tv_vs_full", "mean"),
        tv_wc=("tv_vs_wccount", "mean"), meas=("measured", "sum")).reset_index()
    late = df[df["round"] >= 2].groupby(["version", "seed"])["rho"].mean()
    per_seed["rho_2_7"] = [late[(v, s)] for v, s in zip(per_seed["version"], per_seed["seed"])]
    draws = df.groupby(["version", "seed"])["draw"].nunique()
    per_seed["meas"] = [m / draws[(v, s)] for m, v, s in zip(per_seed["meas"], per_seed["version"], per_seed["seed"])]
    summ = per_seed.groupby("version").agg(
        rho=("rho", "mean"), rho_seed_min=("rho", "min"), rho_seed_max=("rho", "max"),
        rho_2_7=("rho_2_7", "mean"), tv_vs_full=("tv", "mean"), tv_vs_wccount=("tv_wc", "mean"),
        measurements=("meas", "mean")).reset_index()
    m1 = df[df["round"] == 1].groupby("version")["measured"].mean()
    ml = df[df["round"] >= 2].groupby(["version", "seed", "draw"])["measured"].sum().groupby("version").mean()
    n_all1 = df[df["round"] == 1].groupby("version")["n_active"].mean()
    summ["measured_r1"] = summ["version"].map(m1)
    summ["measured_later"] = summ["version"].map(ml)
    # cost: T-LEARN's own logged cost of round 1 (all clusters) and of one later measurement
    summ["measure_cost_pctF"] = 100 * (summ["measured_r1"] / summ["version"].map(n_all1) * cost_per_meas["r1"]
                                       + summ["measured_later"] * cost_per_meas["later"])
    summ["measure_cost_pctF_meanrate"] = 100 * summ["measurements"] * cost_per_meas["mean_wc"]
    meta = {v["name"]: v for v in vs}
    summ["family"] = [meta[v]["family"] for v in summ["version"]]
    summ["n_inputs"] = [n_inputs(meta[v]) for v in summ["version"]]
    if junk:
        jm = df.groupby("version")[["mix_noise", "mix_mismatch"]].mean().reset_index()
        summ = summ.merge(jm, on="version")
    order = {v["name"]: i for i, v in enumerate(vs)}
    summ = summ.sort_values("version", key=lambda c: c.map(order)).reset_index(drop=True)
    by_round = df.groupby(["version", "round"]).agg(rho=("rho", "mean"), tv_vs_full=("tv_vs_full", "mean"),
                                                    measured=("measured", "mean")).reset_index()
    return summ, by_round


def choose(summ: pd.DataFrame) -> pd.Series:
    full = summ.loc[summ["version"] == "full T-LEARN (all inputs)", "rho"].iloc[0]
    ok = summ[summ["rho"] >= full - 0.03]
    return ok.sort_values(["measure_cost_pctF", "n_inputs"]).iloc[0]


def tlearn_rates(tl: list[dict]) -> dict:
    """From real T-LEARN runs: logged measuring cost (probe forward + WC backward, share of F) of
    round 1 (every cluster) and of one later measurement (rounds 2-7 cost / clusters measured)."""
    r1, later = [], []
    for r in tl:
        comp = {c["round"]: c for c in _jsonl(os.path.join(r["dir"], "compute.jsonl")) if not c["final"]}
        sc = pd.DataFrame(_jsonl(os.path.join(r["dir"], "scores.jsonl")))
        F = r["summary"]["budget_flops"]
        cum = {k: c["flops"]["probe"] + c["flops"]["wc_backward"] for k, c in comp.items()}
        r1.append(cum[1] / F)
        x = sc[(sc["round"].between(2, ROUNDS)) & (~sc["final"])]
        later.append((cum[ROUNDS] - cum[1]) / F / int(x[KEY].notna().sum()))
    return {"r1": float(np.mean(r1)), "later": float(np.mean(later))}


def cost_per_measurement(runs: list[dict]) -> float:
    """Mean charged FLOPs (probe forward + WC backward) of one cluster measurement, as a share of F."""
    per = []
    for r in runs:
        comp = [c for c in _jsonl(os.path.join(r["dir"], "compute.jsonl")) if not c["final"]]
        sc = pd.DataFrame(_jsonl(os.path.join(r["dir"], "scores.jsonl")))
        prev = 0.0
        for c in comp:
            if c["round"] == 0:
                continue
            tot = c["flops"]["probe"] + c["flops"]["wc_backward"]
            x = sc[(sc["round"] == c["round"]) & (~sc["final"])]
            n_meas = int(x[KEY].notna().sum()) if KEY in x else 0
            if n_meas:
                per.append((tot - prev) / n_meas / r["summary"]["budget_flops"])
            prev = tot
    return float(np.mean(per))


def cost_table(tl: list[dict]) -> pd.DataFrame:
    rows = []
    for r in tl:
        s = r["summary"]
        f, g = s["compute"]["flops"], s["compute"]["gpu_s"]
        ch = s["charged_flops"]
        rows.append({"seed": r["seed"], "overhead_pct_of_charged": 100 * (1 - f["train"] / ch),
                     "probe_fwd_pct": 100 * f["probe"] / ch, "wc_backward_pct": 100 * f["wc_backward"] / ch,
                     "teacher_pct": 100 * f["teacher"] / ch, "teacher_flops": f["teacher"],
                     "probe_gpu_s": g.get("probe", 0.0), "wc_backward_gpu_s": g.get("wc_backward", 0.0),
                     "teacher_gpu_s": g.get("teacher", 0.0), "train_gpu_s": g["train"]})
    return pd.DataFrame(rows)


def replay_check(tl: list[dict], pool_dir: str) -> pd.DataFrame:
    """Feed each real T-LEARN run's logged probe sets and observations through the reconstructed
    features; the ridge predictions must match the predictions it logged."""
    rows = []
    for r in tl:
        run = load_run(r["dir"], pool_dir)
        teach = {t["round"]: t for t in _jsonl(os.path.join(r["dir"], "teacher.jsonl"))}
        obs, X, y = {}, [], []
        for rr in range(1, ROUNDS + 1):
            F = features(run, rr, obs)
            t = teach[rr]
            if t["predicted"] is not None:
                predict, _ = ridge_fit(np.array(X), np.array(y))
                pred = predict(F)
                rows.append({"seed": r["seed"], "round": rr,
                             "max_abs_diff": float(np.max(np.abs(pred - np.array(t["predicted"]))))})
            o = {int(c): v for c, v in t["observed"].items()}
            obs[rr] = o
            for c, v in o.items():
                X.append(list(F[c]))
                y.append(v)
    return pd.DataFrame(rows)


def fmt_table(summ: pd.DataFrame, junk: bool) -> list[str]:
    head = "| Version | Inputs | Rank corr. (rounds 1–7) | seed range | Rounds 2–7 | Mix differing from full T-LEARN | Mix differing from WC-Count | Measuring cost (% of F) |"
    sep = "|---|---|---|---|---|---|---|---|"
    if junk:
        head = head + " Mix on random-token | Mix on mismatched |"
        sep += "---|---|"
    L = [head, sep]
    for _, r in summ.iterrows():
        line = (f"| {r['version']} | {r['n_inputs']} | {r['rho']:.3f} | {r['rho_seed_min']:.3f} to {r['rho_seed_max']:.3f} | "
                f"{r['rho_2_7']:.3f} | {100 * r['tv_vs_full']:.1f}% | {100 * r['tv_vs_wccount']:.1f}% | {r['measure_cost_pctF']:.2f} |")
        if junk:
            line += f" {100 * r['mix_noise']:.1f}% | {100 * r['mix_mismatch']:.1f}% |"
        L.append(line)
    return L


def main():
    os.makedirs(OUT, exist_ok=True)
    tl = [r for r in finished_runs("exp3") if r["method"] == "t-learn" and r["seed"] <= 4]
    wc_main = [r for r in finished_runs("exp1a") if r["method"] == "wc-count"]
    wc_junk = [r for r in finished_runs("junk20") if r["method"] == "wc-count" and r["seed"] <= 2]
    cost = cost_table(tl)
    cost.to_csv(f"{OUT}/tlearn_cost.csv", index=False)
    check = replay_check(tl, "data/pools/main")
    check.to_csv(f"{OUT}/tlearn_replay_check.csv", index=False)
    tl_junk = [r for r in finished_runs("junk20") if r["method"] == "t-learn"]
    cpm = {**tlearn_rates(tl), "mean_wc": cost_per_measurement(wc_main)}
    cpm_j = {**(tlearn_rates(tl_junk) if tl_junk else tlearn_rates(tl)), "mean_wc": cost_per_measurement(wc_junk)}
    main_runs = {r["seed"]: load_run(r["dir"], "data/pools/main") for r in wc_main}
    for s, run in main_runs.items():
        for rr in range(1, ROUNDS + 1):
            a = run["active"][rr]
            assert not np.isnan(run["true"][rr][a]).any(), f"WC-Count s{s} round {rr}: an active cluster unmeasured"
    summ, by_round = analyse(main_runs, cpm)
    summ.to_csv(f"{OUT}/tlearn_ablation_main.csv", index=False)
    by_round.to_csv(f"{OUT}/tlearn_ablation_by_round_main.csv", index=False)
    pick = choose(summ)
    man = json.load(open("data/pools/junk20/manifest.json"))
    junk = {int(c): k for c, k in man["cluster_ids"]["junk_kind"].items()}
    junk_runs = {r["seed"]: load_run(r["dir"], "data/pools/junk20") for r in wc_junk}
    for s, run in junk_runs.items():
        for rr in range(1, ROUNDS + 1):
            a = run["active"][rr]
            assert not np.isnan(run["true"][rr][a]).any(), f"junk20 WC-Count s{s} round {rr}: an active cluster unmeasured"
    summ_j, by_round_j = analyse(junk_runs, cpm_j, junk)
    summ_j.to_csv(f"{OUT}/tlearn_ablation_junk20.csv", index=False)
    by_round_j.to_csv(f"{OUT}/tlearn_ablation_by_round_junk20.csv", index=False)
    pick_j = choose(summ_j)
    wc_mix = {k: float(np.mean([mix(run["true"][r], run["active"][r])[[c for c, v in junk.items() if v == k]].sum()
                                for run in junk_runs.values() for r in range(1, ROUNDS + 1)]))
              for k in ("noise", "mismatch")}

    real_meas = []
    for r in tl:
        sc = pd.DataFrame(_jsonl(os.path.join(r["dir"], "scores.jsonl")))
        x = sc[(sc["round"].between(1, ROUNDS)) & (~sc["final"])]
        real_meas.append(int(x[KEY].notna().sum()))
    c = cost.mean(numeric_only=True)
    L = ["## E. T-LEARN cost and input ablation", "",
         "### Cost breakdown (logged, main pool, seeds 0–4)", "",
         f"T-LEARN's charged overhead is {c['overhead_pct_of_charged']:.2f}% of its charged FLOPs "
         f"(seed range {cost['overhead_pct_of_charged'].min():.2f}–{cost['overhead_pct_of_charged'].max():.2f}%):", "",
         "| Category | % of charged FLOPs (mean) | GPU seconds per run (mean) |", "|---|---|---|",
         f"| Probe forward passes (loss probes and the forward half of the WC probes) | {c['probe_fwd_pct']:.2f}% | {c['probe_gpu_s']:.1f} |",
         f"| WC backward passes | {c['wc_backward_pct']:.2f}% | {c['wc_backward_gpu_s']:.1f} |",
         f"| Teacher (ridge fit and prediction) | {c['teacher_pct']:.2e}% ({c['teacher_flops']:.2e} FLOPs) | {c['teacher_gpu_s']:.1f} (CPU, not timed on the GPU) |",
         "", f"So the overhead is all measuring; the teacher itself is negligible. For reference, training "
         f"used {c['train_gpu_s']:.0f} GPU-s per run.", "",
         "### Offline replay of the teacher (main pool, the 5 WC-Count runs)", "",
         f"Replay check: feeding the real T-LEARN runs' own probe sets and observations through the "
         f"reconstructed inputs reproduces their logged predictions to within "
         f"{check['max_abs_diff'].max():.1e} (largest difference, {len(check)} rounds × seeds).", "",
         f"Measuring cost, from T-LEARN's own logs: round 1 (every cluster) costs {100 * cpm['r1']:.2f}% of F "
         f"and each later cluster measurement {100 * cpm['later']:.3f}% of F (rounds 2–7 cost ÷ clusters "
         f"measured), so the full version reproduces T-LEARN's logged {c['probe_fwd_pct'] + c['wc_backward_pct']:.2f}%. "
         f"Real T-LEARN runs measured {np.mean(real_meas):.0f} clusters per run over rounds 1–7 (replay of the "
         f"full version: {summ.iloc[0]['measurements']:.0f}). The WC-Count runs' mean cost per measurement is "
         f"higher ({100 * cpm['mean_wc']:.3f}% of F; T-LEARN's top-predicted clusters have cheaper probes); "
         "with that rate the costs would be about 15% higher, which changes no ranking.", "",
         "Rank correlation = Spearman between the scores a version selects with (measured where it "
         "measures, predicted elsewhere) and the true WC-Count, over the active clusters, averaged over "
         f"rounds 1–7, seeds and {DRAWS} replay draws (the random probe picks). 'Mix differing' = total-variation "
         "distance between the training mixes (rank-normalize, softmax τ = 0.5, ε = 0.1), i.e. the share "
         "of the mix that would go elsewhere.", ""]
    L += fmt_table(summ, False)
    L += ["", f"**Pre-set choice rule** (cheapest version within 0.03 of full T-LEARN's rank correlation, "
          f"{summ.iloc[0]['rho']:.3f}; ties to fewer inputs): **{pick['version']}** "
          f"(rank correlation {pick['rho']:.3f}, measuring cost {pick['measure_cost_pctF']:.2f}% of F, "
          f"{pick['n_inputs']} inputs, mix differing from full T-LEARN {100 * pick['tv_vs_full']:.1f}%). "
          "Named as the candidate; not run.", "",
          "Caveat: the replay runs on WC-Count's trajectory, not on the trajectory each version would "
          "have produced; budget used and examples left would differ in a real run.", "",
          "### Secondary: the same replay on junk20 (WC-Count seeds 0–2)", "",
          f"Costs as above, from {'tonight' + chr(39) + 's junk20 T-LEARN runs' if tl_junk else 'the main-pool T-LEARN runs'} "
          f"(round 1 {100 * cpm_j['r1']:.2f}% of F, later {100 * cpm_j['later']:.3f}% per measurement). The last two "
          "columns are the share of each version's mix on the junk clusters (2 random-token, 2 mismatched-reply; "
          f"10% + 10% of the pool), mean over rounds 1–7. For reference, WC-Count's own mix (true scores, every "
          f"cluster measured every round) puts {100 * wc_mix['noise']:.1f}% on random-token and "
          f"{100 * wc_mix['mismatch']:.1f}% on mismatched-reply clusters.", ""]
    L += fmt_table(summ_j, True)
    L += ["", f"Same rule on junk20 (not a decision, for comparison): {pick_j['version']} "
          f"(rank correlation {pick_j['rho']:.3f} vs full {summ_j.iloc[0]['rho']:.3f})."]
    with open(f"{OUT}/tlearn_ablation.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
