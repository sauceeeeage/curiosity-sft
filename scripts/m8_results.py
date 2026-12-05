"""M8 joint experiments J1 and J2 (PLAN §15; STATUS decisions 31.2, 32.5-32.10, 35): tables from
the runs in ../nanoGPT-joint/out_m8 and the teammate's L4 logs (out_l4_comparison, commit
e9c9bd6). Descriptive: J1 and J2 have no pre-set decision rules. Writes results/joint/:

- runs.csv                 final (step 1500) metrics of every run, with the teammate's L4 runs
- replication.json         J1(a) seed 1337 vs their pg run, and the J2 control (natural without
                           noise, seed 1337) vs their natural run: step-0 loss, final losses
                           (unrounded), same-batch training-loss differences by step range
- replication_drift.csv    the same pairs: macro val loss difference at every evaluation
- j1.csv                   J1 per seed: pg's order (a), the same counts shuffled (b), and natural
                           without noise (the J2 control, decision 35.3): "which domains" = b minus
                           natural, "which order" = a minus b
- j1_sequences.csv         J1 sequences: domain mix of the last 100 and 200 steps, same-domain runs
- j1_per_domain_curves.csv J1 per-domain val loss every 100 steps (with the natural control)
- j1_gaps_by_step.csv      J1 macro gaps (which order, which domains) at every evaluation
- j2_noise_cost.csv        J2 noise cost, same seed (natural vs natural + noise; pg + noise vs J1(a))
- j2_noise_cost_by_step.csv  the noise cost on natural at every evaluation, macro and per domain
- j2.csv                   J2 (noise domain at 5% natural weight): primary metrics over the 7 real
                           domains, share of steps on noise, noise val loss, their original metrics,
                           and the gap to natural without noise (same seed, our GPU)
- noise_share_windows.csv  J2: share of steps on noise and pg's noise probability per 100 steps
- cross_part_noise.csv     observation (decision 35.4): pg's noise picks over training next to
                           LP-abs's and LP-rel's NOISE share per round in Exp 1a and the junk test
- curves.csv               val losses every 100 steps, every run
- diagnostics.json         post hoc: long revisit gaps, domain shares per third; J2 training-loss
                           jump on the step after a noise step
- provenance.json          commit hashes of the teammate's code and of our branch
- tables.md

Usage: uv run python scripts/m8_results.py [--joint-dir ../nanoGPT-joint]
"""

import argparse
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

OUT = "results/joint"
REAL = ["commoncrawl", "c4", "github", "books", "arxiv", "wikipedia", "stackexchange"]
FINAL_STEP = 1500  # max_iters 1501: the last evaluation is at step 1500, before that step's update
TEAM = {m: f"teammate L4 {m} (s1337)" for m in ("natural", "uniform", "pg")}
DRIFT_RANGES = [(0, 3), (4, 9), (10, 99), (100, 499), (500, 999), (1000, 1499)]


def load_run(d: str) -> dict | None:
    hp, cp = os.path.join(d, "loss_history.json"), os.path.join(d, "curriculum_log.jsonl")
    if not (os.path.exists(hp) and os.path.exists(cp)):
        return None
    hist = json.load(open(hp))
    if not hist or hist[-1]["step"] < FINAL_STEP:  # still running (histories are written at every eval)
        print(f"skipped (unfinished): {d}")
        return None
    log = [json.loads(line) for line in open(cp)]
    return {"dir": d, "hist": hist, "log": log}


def real_metrics(h: dict, natural_real: dict) -> dict:
    v = h["val_per_domain"]
    tot = sum(natural_real.values())
    return {"val_real_macro": float(np.mean([v[d] for d in REAL])),
            "val_real_natural": float(sum(natural_real[d] / tot * v[d] for d in REAL))}


def row(name: str, r: dict, natural_real: dict) -> dict:
    last = r["hist"][-1]
    doms = [x["domain"] for x in r["log"]]
    out = {"run": name, "final_step": last["step"], "steps_logged": len(r["log"]),
           "val_macro_original": last["val"], "val_natural_original": last["val_natural"],
           **real_metrics(last, natural_real),
           "noise_val_loss": last["val_per_domain"].get("noise", np.nan),
           "noise_step_share": float(np.mean([d == "noise" for d in doms])),
           "step0_train_loss": r["log"][0]["train_loss"], "step0_domain": r["log"][0]["domain"]}
    for d in REAL:
        out[f"val_{d}"] = last["val_per_domain"][d]
        out[f"share_{d}"] = float(np.mean([x == d for x in doms]))
    return out


def seeds_of(names, prefix: str) -> list[int]:
    return sorted(int(k.rsplit("_s", 1)[1]) for k in names if k.rsplit("_s", 1)[0] == prefix)


def drift(ours: dict, theirs: dict, natural_real: dict) -> tuple[dict, pd.DataFrame]:
    """Ours vs theirs on the same data: step-0 loss, final losses (unrounded), the training-loss
    difference on the same batches (only if the domain sequences are identical) by step range, and
    the macro val difference at every evaluation."""
    lo, lt = pd.DataFrame(ours["log"]).set_index("step"), pd.DataFrame(theirs["log"]).set_index("step")
    same_seq = bool(len(lo) == len(lt) and (lo["domain"] == lt["domain"]).all())
    fo, ft = ours["hist"][-1], theirs["hist"][-1]
    out = {"step0_domain": [lo["domain"].iloc[0], lt["domain"].iloc[0]],
           "step0_train_loss": [float(lo["train_loss"].iloc[0]), float(lt["train_loss"].iloc[0])],
           "step0_diff": float(lo["train_loss"].iloc[0] - lt["train_loss"].iloc[0]),
           "final_macro": [fo["val"], ft["val"]], "final_macro_diff": fo["val"] - ft["val"],
           "final_natural": [fo["val_natural"], ft["val_natural"]],
           "final_natural_diff": fo["val_natural"] - ft["val_natural"],
           "identical_domain_sequence": same_seq}
    if same_seq:
        d = lo["train_loss"] - lt["train_loss"]
        out["same_batch_train_loss_diff"] = [
            {"steps": f"{a}-{b}", "mean": float(d.loc[a:b].mean()), "mean_abs": float(d.loc[a:b].abs().mean()),
             "max_abs": float(d.loc[a:b].abs().max())}
            for a, b in DRIFT_RANGES]
        big = d[d.abs() > 0.01]
        out["first_step_abs_diff_over_0.01"] = int(big.index[0]) if len(big) else None
    ev = pd.DataFrame([{"step": ho["step"],
                        "ours": real_metrics(ho, natural_real)["val_real_macro"],
                        "theirs": real_metrics(ht, natural_real)["val_real_macro"]}
                       for ho, ht in zip(ours["hist"], theirs["hist"])])
    ev["diff"] = ev["ours"] - ev["theirs"]
    return out, ev


def run_lengths(domains: np.ndarray) -> np.ndarray:
    return np.diff(np.r_[0, np.flatnonzero(domains[1:] != domains[:-1]) + 1, len(domains)])


def sequence_row(name: str, log: list[dict]) -> dict:
    """J1 (decision 35.4, descriptive): domain mix of the last 100 and 200 trained steps before the
    final evaluation (steps 1400-1499 and 1300-1499), and the same-domain runs."""
    d = pd.DataFrame(log)
    d = d[d["step"] < FINAL_STEP]
    s = d["domain"].to_numpy()
    rl = run_lengths(s)
    out = {"run": name, "mean_run_length": float(rl.mean()), "max_run_length": int(rl.max()),
           "runs_of_3_or_more": int((rl >= 3).sum()),
           "steps_in_runs_of_2_or_more": float(rl[rl >= 2].sum() / len(s))}
    for n in (100, 200):
        last = d[d["step"] >= FINAL_STEP - n]["domain"]
        for dom in REAL:
            out[f"last{n}_{dom}"] = float((last == dom).mean())
    for dom in REAL:
        out[f"all_{dom}"] = float((d["domain"] == dom).mean())
    return out


def sequence_stats(log: list[dict]) -> dict:
    """Post hoc (J1): long revisit gaps and domain shares per third of training."""
    d = pd.DataFrame(log)
    gaps = np.concatenate([np.diff(g["step"].to_numpy()) for _, g in d.groupby("domain")])
    third = pd.cut(d["step"], [-1, 499, 999, FINAL_STEP], labels=["0-499", "500-999", "1000-1500"])
    shares = d.groupby(third, observed=True)["domain"].value_counts(normalize=True).unstack().fillna(0)
    return {"revisits_after_more_than_30_steps": int((gaps > 30).sum()),
            "shares_by_third": {k: {c: round(float(v), 4) for c, v in r.items()} for k, r in shares.iterrows()}}


def after_noise_jump(log: list[dict]) -> dict:
    """Post hoc (J2): training loss on a real-domain step right after a noise step, minus the median
    of the same domain's 5 previous and 5 next real steps; compared with all other real steps.
    Steps from 100 on (after warmup); the step-1500 update is after the last evaluation, so excluded."""
    d = pd.DataFrame(log)
    d = d[d["step"] < FINAL_STEP]
    prev_noise = d["domain"].shift(1).eq("noise")
    real = d[d["domain"] != "noise"]
    resid = pd.Series(index=real.index, dtype=float)
    for _, g in real.groupby("domain"):
        L = g["train_loss"].to_numpy()
        for i, ix in enumerate(g.index):
            resid[ix] = L[i] - np.median(np.r_[L[max(0, i - 5):i], L[i + 1:i + 6]])
    keep = real["step"] >= 100
    a, b = resid[keep & prev_noise[real.index]], resid[keep & ~prev_noise[real.index]]
    return {"after_noise_n": int(len(a)), "after_noise_mean": float(a.mean()), "after_noise_median": float(a.median()),
            "other_real_n": int(len(b)), "other_real_mean": float(b.mean())}


def cross_part_noise(runs: dict) -> pd.DataFrame:
    """Decision 35.4 (observation): pg's share of steps on noise per 100 steps (and its noise-arm
    probability; Exp3.S starts uniform, 1/8), next to the NOISE share per round of LP-abs and LP-rel
    in Exp 1a and of LP-rel in the junk test (LP-abs wasn't in the junk test), with RAND. In our
    runs, round 0 is the uniform warmup before any score exists."""
    rows = []
    for k, v in runs.items():
        if k.startswith("j2_pg"):
            d = pd.DataFrame(v["log"])
            d = d[d["step"] < FINAL_STEP]
            for w, g in d.groupby(d["step"] // 100 * 100):
                rows.append({"source": f"M8 {k}", "method": "pg", "period": f"steps {w}-{w + 99}",
                             "share": float((g["domain"] == "noise").mean()),
                             "pg_noise_prob": float(g["probs"].map(lambda p: p[-1]).mean())})
    p = pd.read_csv("results/exp1a/planted_share.csv")
    p = p[(p["cluster"] == "noise") & p["method"].isin(["lp-abs", "lp-rel", "rand"])]
    for (m, w), g in p.groupby(["method", "window"]):
        rows.append({"source": "Exp 1a (mean over seeds)", "method": m, "period": f"round {w}", "share": g["share"].mean()})
    j = pd.read_csv("results/junk20/junk_share_windows.csv")
    j = j[j["method"].isin(["lp-rel", "rand"])]
    for (m, w), g in j.groupby(["method", "window"]):
        rows.append({"source": "junk test, random-token junk (mean over seeds)", "method": m,
                     "period": f"round {w}", "share": g["noise"].mean()})
    return pd.DataFrame(rows)


def git_head(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-dir", default="../nanoGPT-joint")
    args = ap.parse_args()
    J = args.joint_dir
    os.makedirs(OUT, exist_ok=True)
    natural = json.loads(open(os.path.join(J, "out_l4_comparison/natural/curriculum_log.jsonl")).readline())["probs"]
    natural_real = dict(zip(REAL, natural))
    runs = {TEAM[m]: load_run(os.path.join(J, "out_l4_comparison", m)) for m in TEAM}
    for d in sorted(glob.glob(os.path.join(J, "out_m8", "*_s*"))):
        runs[os.path.basename(d)] = load_run(d)
    runs = {k: v for k, v in runs.items() if v is not None}
    df = pd.DataFrame([row(k, v, natural_real) for k, v in runs.items()])
    df.to_csv(f"{OUT}/runs.csv", index=False)
    ix = df.set_index("run")

    curves = []
    for k, v in runs.items():
        for h in v["hist"]:
            curves.append({"run": k, "step": h["step"], "val_macro_original": h["val"],
                           "val_natural_original": h["val_natural"], **real_metrics(h, natural_real),
                           "noise_val_loss": h["val_per_domain"].get("noise", np.nan),
                           **{f"val_{d}": h["val_per_domain"][d] for d in REAL}})
    curves = pd.DataFrame(curves)
    curves.to_csv(f"{OUT}/curves.csv", index=False)

    L = ["<!-- Generated by scripts/m8_results.py -->", ""]

    # --- Replication (J1(a) gate) and the natural control vs their natural run ---
    rep, drifts = {}, []
    for ours, theirs, label in [("j1a_s1337", TEAM["pg"], "J1(a) gate: our replay of pg's sequence vs their pg run"),
                                ("natural_s1337", TEAM["natural"], "J2 control: our natural run vs theirs (not a gate)")]:
        if ours not in runs:
            continue
        r, ev = drift(runs[ours], runs[theirs], natural_real)
        rep[ours] = {"vs": theirs, **r}
        drifts.append(ev.assign(run=ours, vs=theirs))
        L += [f"### {label} (seed 1337; our RTX 4090 vs their L4)", "",
              "| | Ours | Theirs | Difference |", "|---|---|---|---|",
              f"| Step-0 domain | {r['step0_domain'][0]} | {r['step0_domain'][1]} | |",
              f"| Step-0 training loss | {r['step0_train_loss'][0]:.6f} | {r['step0_train_loss'][1]:.6f} | {r['step0_diff']:+.6f} |",
              f"| Final macro val loss (unrounded) | {r['final_macro'][0]!r} | {r['final_macro'][1]!r} | {r['final_macro_diff']:+.6f} |",
              f"| Final natural-weighted val loss | {r['final_natural'][0]:.6f} | {r['final_natural'][1]:.6f} | {r['final_natural_diff']:+.6f} |",
              "", f"- Identical domain sequence: {r['identical_domain_sequence']}."]
        if r["identical_domain_sequence"]:
            L += [f"- First step where the same-batch training losses differ by more than 0.01: {r['first_step_abs_diff_over_0.01']}.",
                  "", "Training loss on the same batches, ours minus theirs:", "",
                  "| Steps | Mean difference | Mean absolute difference | Largest absolute difference |", "|---|---|---|---|"]
            L += [f"| {x['steps']} | {x['mean']:+.2g} | {x['mean_abs']:.2g} | {x['max_abs']:.2g} |" for x in r["same_batch_train_loss_diff"]]
        L += ["", "Macro val loss, ours minus theirs, at each evaluation:", "",
              "| Step | " + " | ".join(str(s) for s in ev["step"]) + " |", "|---" * (len(ev) + 1) + "|",
              "| Diff | " + " | ".join(f"{x:+.3f}" for x in ev["diff"]) + " |", ""]
    json.dump(rep, open(f"{OUT}/replication.json", "w"), indent=2)
    if drifts:
        pd.concat(drifts).to_csv(f"{OUT}/replication_drift.csv", index=False)

    # --- Our own seed-to-seed variation on the same domain sequence ---
    if {"j1a_s1337", "j1a_s1338"} <= set(ix.index):
        a7, a8 = ix.loc["j1a_s1337"], ix.loc["j1a_s1338"]
        L += ["### Seed-to-seed variation on our GPU: pg's sequence replayed at seeds 1337 and 1338", "",
              "Same domain sequence; different training windows and initialization.", "",
              f"- Macro val loss: {a7['val_real_macro']:.4f} (1337) vs {a8['val_real_macro']:.4f} (1338), "
              f"difference {a8['val_real_macro'] - a7['val_real_macro']:+.4f}; natural-weighted "
              f"{a7['val_real_natural']:.4f} vs {a8['val_real_natural']:.4f}.", ""]

    # --- J1: what vs when, with the natural control ---
    j1 = []
    for seed in seeds_of(ix.index, "j1a"):
        if f"j1b_s{seed}" not in ix.index:
            continue
        a, b = ix.loc[f"j1a_s{seed}"], ix.loc[f"j1b_s{seed}"]
        nat = ix.loc[f"natural_s{seed}"] if f"natural_s{seed}" in ix.index else None
        r = {"seed": seed, "macro_a": a["val_real_macro"], "macro_b": b["val_real_macro"],
             "natural_a": a["val_real_natural"], "natural_b": b["val_real_natural"],
             "macro_order_a_minus_b": a["val_real_macro"] - b["val_real_macro"],
             "natural_order_a_minus_b": a["val_real_natural"] - b["val_real_natural"],
             **{f"{d}_a_minus_b": a[f"val_{d}"] - b[f"val_{d}"] for d in REAL}}
        if nat is not None:
            r.update({"macro_natural": nat["val_real_macro"], "natural_natural": nat["val_real_natural"],
                      "macro_domains_b_minus_natural": b["val_real_macro"] - nat["val_real_macro"],
                      "natural_domains_b_minus_natural": b["val_real_natural"] - nat["val_real_natural"],
                      "macro_total_a_minus_natural": a["val_real_macro"] - nat["val_real_macro"],
                      "natural_total_a_minus_natural": a["val_real_natural"] - nat["val_real_natural"],
                      **{f"{d}_b_minus_natural": b[f"val_{d}"] - nat[f"val_{d}"] for d in REAL}})
        j1.append(r)
    j1 = pd.DataFrame(j1)
    j1.to_csv(f"{OUT}/j1.csv", index=False)
    if len(j1):
        L += ["### J1: which domains vs which order (7 real domains; positive = worse)", "",
              "(a) = pg's exact sequence, (b) = the same domain counts in a random order (seeded by the run seed), "
              "natural = natural mix without noise (the J2 control). Which order = a − b; which domains = b − natural; "
              "total = a − natural = the sum of the two.", "",
              "| Seed | Metric | Natural | (b) shuffled | (a) pg's order | Which domains (b − natural) | Which order (a − b) | Total (a − natural) |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in j1.iterrows():
            for m, lab in (("macro", "macro"), ("natural", "natural-weighted")):
                has = f"{m}_natural" in r and pd.notna(r.get(f"{m}_natural"))
                L.append(f"| {int(r['seed'])} | {lab} | {r[f'{m}_natural']:.4f} | " if has else f"| {int(r['seed'])} | {lab} | – | ")
                L[-1] += (f"{r[f'{m}_b']:.4f} | {r[f'{m}_a']:.4f} | "
                          + (f"{r[f'{m}_domains_b_minus_natural']:+.4f} | " if has else "– | ")
                          + f"{r[f'{m}_order_a_minus_b']:+.4f} | "
                          + (f"{r[f'{m}_total_a_minus_natural']:+.4f} |" if has else "– |"))
        L += ["", "Which order (a − b), per domain:", "",
              "| Seed | " + " | ".join(REAL) + " |", "|---" * (len(REAL) + 1) + "|"]
        for _, r in j1.iterrows():
            L.append(f"| {int(r['seed'])} | " + " | ".join(f"{r[f'{d}_a_minus_b']:+.3f}" for d in REAL) + " |")
        if f"{REAL[0]}_b_minus_natural" in j1:
            L += ["", "Which domains (b − natural), per domain (pg's whole-run share vs the natural weight in brackets):", "",
                  "| Seed | " + " | ".join(REAL) + " |", "|---" * (len(REAL) + 1) + "|"]
            share = pd.DataFrame(runs[f"j1a_s{int(j1['seed'].iloc[0])}"]["log"])
            share = share[share["step"] < FINAL_STEP]["domain"].value_counts(normalize=True)
            for _, r in j1.dropna(subset=[f"{REAL[0]}_b_minus_natural"]).iterrows():
                L.append(f"| {int(r['seed'])} | " + " | ".join(f"{r[f'{d}_b_minus_natural']:+.3f}" for d in REAL) + " |")
            L.append("| (share) | " + " | ".join(f"({pct(share.get(d, 0))} vs {pct(w)})" for d, w in natural_real.items()) + " |")
        L.append("")
        # Over training (descriptive): the two gaps at every evaluation, macro over the 7 real domains.
        cv = curves.set_index(["run", "step"])["val_real_macro"]
        gaps = []
        for seed in j1["seed"].astype(int):
            a, b = cv.loc[f"j1a_s{seed}"], cv.loc[f"j1b_s{seed}"]
            g = pd.DataFrame({"seed": seed, "order_a_minus_b": a - b})
            if f"natural_s{seed}" in cv.index.get_level_values(0):
                g["domains_b_minus_natural"] = b - cv.loc[f"natural_s{seed}"]
            gaps.append(g.rename_axis("step").reset_index())
        gaps = pd.concat(gaps)
        gaps.to_csv(f"{OUT}/j1_gaps_by_step.csv", index=False)
        steps = sorted(gaps["step"].unique())
        L += ["Over training: macro val loss gaps at each evaluation.", "",
              "| Seed | Gap | " + " | ".join(str(s) for s in steps) + " |", "|---|---" + "|---" * len(steps) + "|"]
        for seed, g in gaps.groupby("seed"):
            g = g.set_index("step")
            for col, lab in (("order_a_minus_b", "which order (a − b)"), ("domains_b_minus_natural", "which domains (b − natural)")):
                if col in g:
                    L.append(f"| {seed} | {lab} | " + " | ".join(f"{g.loc[s, col]:+.3f}" for s in steps) + " |")
        L.append("")

    # --- J1 sequences: last steps, same-domain runs (descriptive) ---
    seqs = pd.DataFrame([sequence_row(k, v["log"]) for k, v in runs.items() if k.startswith("j1")])
    seqs.to_csv(f"{OUT}/j1_sequences.csv", index=False)
    if len(seqs):
        L += ["### J1 sequences (descriptive, decision 35.4)", "",
              "Domain mix of the last 100 and 200 trained steps before the final evaluation (steps 1400–1499, "
              "1300–1499), against the whole run. (a) replays the same sequence at every seed; (b)'s shuffle depends on the seed.", "",
              "| Run | Steps | " + " | ".join(REAL) + " |", "|---|---" + "|---" * len(REAL) + "|"]
        for _, r in seqs.iterrows():
            for n in ("last100", "last200", "all"):
                L.append(f"| {r['run']} | {n} | " + " | ".join(pct(r[f'{n}_{d}']) for d in REAL) + " |")
        L += ["", "| Run | Mean same-domain run (steps) | Longest | Runs of 3+ | Steps in runs of 2+ |", "|---|---|---|---|---|"]
        for _, r in seqs.iterrows():
            L.append(f"| {r['run']} | {r['mean_run_length']:.2f} | {r['max_run_length']} | {r['runs_of_3_or_more']} | "
                     f"{pct(r['steps_in_runs_of_2_or_more'])} |")
        L.append("")
        pdc = curves[curves["run"].str.match(r"^(j1a|j1b|natural)_s") | (curves["run"] == TEAM["pg"])]
        pdc.melt(id_vars=["run", "step"], value_vars=[f"val_{d}" for d in REAL], var_name="domain",
                 value_name="val_loss").assign(domain=lambda x: x["domain"].str[4:]).to_csv(
            f"{OUT}/j1_per_domain_curves.csv", index=False)

    # --- J2 ---
    j2 = df[df["run"].str.startswith("j2_")].copy()
    j2["natural_no_noise_same_seed"] = [ix.loc[f"natural_s{k.rsplit('_s', 1)[1]}", "val_real_macro"]
                                        if f"natural_s{k.rsplit('_s', 1)[1]}" in ix.index else np.nan for k in j2["run"]]
    j2["natural_no_noise_same_seed_nw"] = [ix.loc[f"natural_s{k.rsplit('_s', 1)[1]}", "val_real_natural"]
                                           if f"natural_s{k.rsplit('_s', 1)[1]}" in ix.index else np.nan for k in j2["run"]]
    j2.to_csv(f"{OUT}/j2.csv", index=False)
    win = []
    for k, v in runs.items():
        if k.startswith("j2_"):
            d = pd.DataFrame(v["log"])
            d = d[d["step"] < FINAL_STEP]
            for w, g in d.groupby(d["step"] // 100 * 100):
                win.append({"run": k, "window_start": w, "noise_share": float((g["domain"] == "noise").mean()),
                            "noise_prob": float(g["probs"].map(lambda p: p[-1]).mean())})
    win = pd.DataFrame(win)
    win.to_csv(f"{OUT}/noise_share_windows.csv", index=False)
    if len(j2):
        L += ["### J2: an 8th random-token domain at 5% natural weight (primary: the 7 real domains)", "",
              "| Run | Macro, 7 real | Natural-weighted, 7 real | Natural without noise, same seed (macro / nat.-w.) | Steps on noise | Noise val loss | Their macro (8 domains) | Their natural-weighted |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in j2.iterrows():
            ctrl = (f"{r['natural_no_noise_same_seed']:.4f} / {r['natural_no_noise_same_seed_nw']:.4f}"
                    if pd.notna(r["natural_no_noise_same_seed"]) else "–")
            L.append(f"| {r['run']} | {r['val_real_macro']:.4f} | {r['val_real_natural']:.4f} | {ctrl} | "
                     f"{100 * r['noise_step_share']:.1f}% | {r['noise_val_loss']:.3f} | {r['val_macro_original']:.4f} | "
                     f"{r['val_natural_original']:.4f} |")
        # The noise cost, same seed, our GPU: natural + noise vs natural; pg + noise vs pg's sequence without
        # noise (J1(a), a replay of their pg run, not a live 7-arm pg run on our GPU).
        cost, over = [], []
        for seed in sorted({k.rsplit("_s", 1)[1] for k in j2["run"]}):
            n, nn, pn, a = (f"natural_s{seed}", f"j2_natural_s{seed}", f"j2_pg_s{seed}", f"j1a_s{seed}")
            if not {n, nn, pn, a} <= set(ix.index):
                continue
            for m in ("val_real_macro", "val_real_natural"):
                cost.append({"seed": int(seed), "metric": m, "natural": ix.loc[n, m], "natural_noise": ix.loc[nn, m],
                             "noise_cost_natural": ix.loc[nn, m] - ix.loc[n, m], "pg_sequence_no_noise": ix.loc[a, m],
                             "pg_noise": ix.loc[pn, m], "noise_cost_pg": ix.loc[pn, m] - ix.loc[a, m],
                             "pg_noise_minus_natural_noise": ix.loc[pn, m] - ix.loc[nn, m],
                             "pg_sequence_minus_natural_no_noise": ix.loc[a, m] - ix.loc[n, m]})
            cn, cnn = curves[curves["run"] == n].set_index("step"), curves[curves["run"] == nn].set_index("step")
            over.append((cnn[["val_real_macro"] + [f"val_{d}" for d in REAL]]
                         - cn[["val_real_macro"] + [f"val_{d}" for d in REAL]]).assign(seed=int(seed)).reset_index())
        if cost:
            cost, over = pd.DataFrame(cost), pd.concat(over)
            cost.to_csv(f"{OUT}/j2_noise_cost.csv", index=False)
            over.to_csv(f"{OUT}/j2_noise_cost_by_step.csv", index=False)
            L += ["The noise cost, same seed, our GPU (7 real domains; positive = worse). pg's no-noise reference is "
                  "J1(a), the replay of the teammate's pg sequence, not a live pg run.", "",
                  "| Seed | Metric | Natural | Natural + noise | Noise cost, natural | pg's sequence (J1(a)) | pg + noise | "
                  "Noise cost, pg | pg − natural, with noise | pg − natural, without noise (J1 total) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in cost.iterrows():
                L.append(f"| {r['seed']} | {'macro' if r['metric'] == 'val_real_macro' else 'natural-weighted'} | "
                         f"{r['natural']:.4f} | {r['natural_noise']:.4f} | {r['noise_cost_natural']:+.4f} | "
                         f"{r['pg_sequence_no_noise']:.4f} | {r['pg_noise']:.4f} | {r['noise_cost_pg']:+.4f} | "
                         f"{r['pg_noise_minus_natural_noise']:+.4f} | {r['pg_sequence_minus_natural_no_noise']:+.4f} |")
            steps = sorted(over["step"].unique())
            L += ["", "Noise cost on natural over training (macro, natural + noise minus natural, same seed):", "",
                  "| Seed | " + " | ".join(str(x) for x in steps) + " |", "|---" * (len(steps) + 1) + "|"]
            for seed, g in over.groupby("seed"):
                L.append(f"| {seed} | " + " | ".join(f"{x:+.3f}" for x in g.set_index("step").loc[steps, "val_real_macro"]) + " |")
            L += ["", "Noise cost on natural at step 1500, per domain:", "",
                  "| Seed | " + " | ".join(REAL) + " |", "|---" * (len(REAL) + 1) + "|"]
            for seed, g in over.groupby("seed"):
                last = g.set_index("step").loc[max(steps)]
                L.append(f"| {seed} | " + " | ".join(f"{last[f'val_{d}']:+.3f}" for d in REAL) + " |")
            L.append("")
        L += ["References without noise: " + "; ".join(
            f"{k}: macro {ix.loc[k, 'val_real_macro']:.4f}" for k in [TEAM["natural"], TEAM["pg"]] + [
                f"j1a_s{s}" for s in seeds_of(ix.index, "j1a")] if k in ix.index) + ".", ""]

    # --- Cross-part observation: when the noise is picked ---
    cp = cross_part_noise(runs)
    cp.to_csv(f"{OUT}/cross_part_noise.csv", index=False)
    pgw = cp[cp["method"] == "pg"]
    if len(pgw):
        L += ["### Observation (decision 35.4): when the noise is picked", "",
              "pg + noise: share of steps on noise per 100 steps (pg's mean noise-arm probability in brackets; "
              "Exp3.S starts uniform over the 8 arms, 12.5%; the noise domain's natural weight is 5%).", "",
              "| Run | " + " | ".join(p.split(" ")[1].split("-")[0] for p in pgw["period"].unique()) + " |",
              "|---" * (pgw["period"].nunique() + 1) + "|"]
        for src, g in pgw.groupby("source"):
            L.append(f"| {src[3:]} | " + " | ".join(f"{pct(s)} ({pct(q)})" for s, q in zip(g["share"], g["pg_noise_prob"])) + " |")
        L += ["", "NOISE share per round in our runs (round 0 = the uniform warmup before any score exists):", "",
              "| Source | Method | " + " | ".join(str(i) for i in range(8)) + " |", "|---|---" + "|---" * 8 + "|"]
        for (src, m), g in cp[cp["method"] != "pg"].groupby(["source", "method"], sort=False):
            L.append(f"| {src} | {m} | " + " | ".join(f"{100 * s:.1f}%" for s in g["share"]) + " |")
        L.append("")

    # --- Post hoc diagnostics ---
    diag = {"note": "post hoc diagnostics, not pre-set",
            "j1_sequence": {k: sequence_stats(v["log"]) for k, v in runs.items() if k.startswith("j1")},
            "j2_after_noise": {k: after_noise_jump(v["log"]) for k, v in runs.items() if k.startswith("j2_")}}
    json.dump(diag, open(f"{OUT}/diagnostics.json", "w"), indent=2)
    L += ["### Post hoc diagnostics (`diagnostics.json`)", "",
          "| J1 run | Revisits after > 30 steps away | github share, last third |", "|---|---|---|"]
    for k, v in diag["j1_sequence"].items():
        L.append(f"| {k} | {v['revisits_after_more_than_30_steps']} | "
                 f"{pct(v['shares_by_third']['1000-1500'].get('github', 0))} |")
    L += ["", "| J2 run | Steps right after noise: loss jump (mean, median, n) | Other real steps: mean (n) |", "|---|---|---|"]
    for k, v in diag["j2_after_noise"].items():
        L.append(f"| {k} | {v['after_noise_mean']:+.3f}, {v['after_noise_median']:+.3f} ({v['after_noise_n']}) | "
                 f"{v['other_real_mean']:+.3f} ({v['other_real_n']}) |")

    L += ["", "### All runs at step 1500", "",
          "| Run | Macro (original) | Natural-weighted (original) | Macro, 7 real | Natural-weighted, 7 real |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['run']} | {r['val_macro_original']:.4f} | {r['val_natural_original']:.4f} | "
                 f"{r['val_real_macro']:.4f} | {r['val_real_natural']:.4f} |")
    prov = {"teammate_commit": "e9c9bd6", "joint_branch_commit": git_head(J), "joint_dir": J}
    json.dump(prov, open(f"{OUT}/provenance.json", "w"), indent=2)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
