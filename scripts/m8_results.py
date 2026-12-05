"""M8 joint experiments J1 and J2 (PLAN §15; STATUS decisions 31.2, 32.5-32.10): tables from
the runs in ../nanoGPT-joint/out_m8 and the teammate's L4 logs (out_l4_comparison, commit
e9c9bd6). Writes results/joint/:

- runs.csv             final (step 1500) metrics of every run, with the teammate's L4 runs
- replication.json     J1(a) seed 1337 vs their pg run (step-0 training loss, final losses)
- j1.csv               J1: pg's exact sequence (a) vs the same counts shuffled (b), per seed
- j2.csv               J2 (noise domain at 5% natural weight): primary metrics over the 7 real
                       domains, share of steps on noise, noise val loss, their original metrics
- noise_share_windows.csv  J2: share of steps on noise per 100-step window
- curves.csv           val losses every 100 steps, every run
- diagnostics.json     post hoc: J1 sequence structure (runs of one domain, long revisit gaps,
                       domain shares per third); J2 training-loss jump on the step after a noise step
- provenance.json      commit hashes of the teammate's code and of our branch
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
FINAL_STEP = 1500  # max_iters 1501: the last evaluation is at step 1500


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


def sequence_stats(log: list[dict]) -> dict:
    """Post hoc (J1): how bunched the domain sequence is and how it shifts over training."""
    d = pd.DataFrame(log)
    s = d["domain"].to_numpy()
    runs = np.diff(np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)])
    gaps = np.concatenate([np.diff(g["step"].to_numpy()) for _, g in d.groupby("domain")])
    third = pd.cut(d["step"], [-1, 499, 999, FINAL_STEP], labels=["0-499", "500-999", "1000-1500"])
    shares = d.groupby(third, observed=True)["domain"].value_counts(normalize=True).unstack().fillna(0)
    return {"mean_run_length": float(runs.mean()), "max_run_length": int(runs.max()),
            "revisits_after_more_than_30_steps": int((gaps > 30).sum()),
            "shares_by_third": {k: {c: round(float(v), 4) for c, v in row.items()} for k, row in shares.iterrows()}}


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


def git_head(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-dir", default="../nanoGPT-joint")
    args = ap.parse_args()
    J = args.joint_dir
    os.makedirs(OUT, exist_ok=True)
    natural = json.loads(open(os.path.join(J, "out_l4_comparison/natural/curriculum_log.jsonl")).readline())["probs"]
    natural_real = dict(zip(REAL, natural))
    runs = {f"teammate L4 {m} (s1337)": load_run(os.path.join(J, "out_l4_comparison", m))
            for m in ("natural", "uniform", "pg")}
    for d in sorted(glob.glob(os.path.join(J, "out_m8", "*_s*"))):
        runs[os.path.basename(d)] = load_run(d)
    runs = {k: v for k, v in runs.items() if v is not None}
    df = pd.DataFrame([row(k, v, natural_real) for k, v in runs.items()])
    df.to_csv(f"{OUT}/runs.csv", index=False)

    curves = []
    for k, v in runs.items():
        for h in v["hist"]:
            curves.append({"run": k, "step": h["step"], "val_macro_original": h["val"],
                           "val_natural_original": h["val_natural"], **real_metrics(h, natural_real),
                           "noise_val_loss": h["val_per_domain"].get("noise", np.nan)})
    pd.DataFrame(curves).to_csv(f"{OUT}/curves.csv", index=False)

    L = ["<!-- Generated by scripts/m8_results.py -->", ""]
    pg = df.set_index("run").loc["teammate L4 pg (s1337)"]
    rep = {}
    if "j1a_s1337" in set(df["run"]):
        a = df.set_index("run").loc["j1a_s1337"]
        rep = {"step0_train_loss": [a["step0_train_loss"], pg["step0_train_loss"]],
               "final_macro": [a["val_macro_original"], pg["val_macro_original"]],
               "final_natural": [a["val_natural_original"], pg["val_natural_original"]],
               "macro_diff": a["val_macro_original"] - pg["val_macro_original"],
               "within_0.05": bool(abs(a["val_macro_original"] - pg["val_macro_original"]) <= 0.05)}
        L += ["### J1(a) replication: our replay of pg's sequence (seed 1337, 4090) vs their pg run (L4)", "",
              "| | Ours | Theirs | Difference |", "|---|---|---|---|",
              f"| Step-0 training loss | {a['step0_train_loss']:.6f} | {pg['step0_train_loss']:.6f} | {a['step0_train_loss'] - pg['step0_train_loss']:+.6f} |",
              f"| Final macro val loss | {a['val_macro_original']:.4f} | {pg['val_macro_original']:.4f} | {rep['macro_diff']:+.4f} |",
              f"| Final natural-weighted val loss | {a['val_natural_original']:.4f} | {pg['val_natural_original']:.4f} | {a['val_natural_original'] - pg['val_natural_original']:+.4f} |", ""]
    json.dump(rep, open(f"{OUT}/replication.json", "w"), indent=2)

    j1 = []
    for seed in sorted({k.split("_s")[-1] for k in df["run"] if k.startswith("j1")}):
        ix = df.set_index("run")
        if f"j1a_s{seed}" in ix.index and f"j1b_s{seed}" in ix.index:
            a, b = ix.loc[f"j1a_s{seed}"], ix.loc[f"j1b_s{seed}"]
            j1.append({"seed": int(seed), "macro_a": a["val_macro_original"], "macro_b": b["val_macro_original"],
                       "natural_a": a["val_natural_original"], "natural_b": b["val_natural_original"],
                       "macro_b_minus_a": b["val_macro_original"] - a["val_macro_original"],
                       "natural_b_minus_a": b["val_natural_original"] - a["val_natural_original"],
                       **{f"{d}_b_minus_a": b[f"val_{d}"] - a[f"val_{d}"] for d in REAL}})
    j1 = pd.DataFrame(j1)
    j1.to_csv(f"{OUT}/j1.csv", index=False)
    if len(j1):
        L += ["### J1: what vs when (pg's domain counts; (a) pg's order, (b) shuffled). b − a: positive = shuffled worse", "",
              "| Seed | Macro (a) | Macro (b) | b − a | Natural-weighted (a) | (b) | b − a |", "|---|---|---|---|---|---|---|"]
        for _, r in j1.iterrows():
            L.append(f"| {r['seed']} | {r['macro_a']:.4f} | {r['macro_b']:.4f} | {r['macro_b_minus_a']:+.4f} | "
                     f"{r['natural_a']:.4f} | {r['natural_b']:.4f} | {r['natural_b_minus_a']:+.4f} |")
        L.append("")

    j2 = df[df["run"].str.startswith("j2_")].copy()
    j2.to_csv(f"{OUT}/j2.csv", index=False)
    win = []
    for k, v in runs.items():
        if k.startswith("j2_"):
            doms = np.array([x["domain"] == "noise" for x in v["log"]])
            for w in range(0, len(doms), 100):
                win.append({"run": k, "window_start": w, "noise_share": float(doms[w:w + 100].mean())})
    pd.DataFrame(win).to_csv(f"{OUT}/noise_share_windows.csv", index=False)
    if len(j2):
        ref = df.set_index("run")
        L += ["### J2: an 8th random-token domain at 5% natural weight (primary: the 7 real domains)", "",
              "| Run | Macro, 7 real | Natural-weighted, 7 real | Steps on noise | Noise val loss | Their macro (8 domains) | Their natural-weighted |",
              "|---|---|---|---|---|---|---|"]
        for _, r in j2.iterrows():
            L.append(f"| {r['run']} | {r['val_real_macro']:.4f} | {r['val_real_natural']:.4f} | {100 * r['noise_step_share']:.1f}% | "
                     f"{r['noise_val_loss']:.3f} | {r['val_macro_original']:.4f} | {r['val_natural_original']:.4f} |")
        L += ["", "No-noise references (7 real domains): " + "; ".join(
            f"{k}: macro {ref.loc[k, 'val_real_macro']:.4f}, natural-weighted {ref.loc[k, 'val_real_natural']:.4f}"
            for k in ["teammate L4 natural (s1337)", "teammate L4 pg (s1337)", "j1a_s1337"] if k in ref.index) + ".", ""]
    L += ["### All runs at step 1500", "",
          "| Run | Macro (original) | Natural-weighted (original) | Macro, 7 real | Natural-weighted, 7 real |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['run']} | {r['val_macro_original']:.4f} | {r['val_natural_original']:.4f} | "
                 f"{r['val_real_macro']:.4f} | {r['val_real_natural']:.4f} |")
    diag = {"note": "post hoc diagnostics, not pre-set",
            "j1_sequence": {k: sequence_stats(v["log"]) for k, v in runs.items() if k.startswith("j1")},
            "j2_after_noise": {k: after_noise_jump(v["log"]) for k, v in runs.items() if k.startswith("j2_")}}
    json.dump(diag, open(f"{OUT}/diagnostics.json", "w"), indent=2)
    L += ["", "### Post hoc diagnostics (`diagnostics.json`)", "",
          "| J1 run | Mean run of one domain (steps) | Revisits after > 30 steps away | github share, last third |",
          "|---|---|---|---|"]
    for k, v in diag["j1_sequence"].items():
        L.append(f"| {k} | {v['mean_run_length']:.2f} | {v['revisits_after_more_than_30_steps']} | "
                 f"{100 * v['shares_by_third']['1000-1500'].get('github', 0):.0f}% |")
    L += ["", "| J2 run | Steps right after noise: loss jump (mean, median, n) | Other real steps: mean (n) |", "|---|---|---|"]
    for k, v in diag["j2_after_noise"].items():
        L.append(f"| {k} | {v['after_noise_mean']:+.3f}, {v['after_noise_median']:+.3f} ({v['after_noise_n']}) | "
                 f"{v['other_real_mean']:+.3f} ({v['other_real_n']}) |")
    prov = {"teammate_commit": "e9c9bd6", "joint_branch_commit": git_head(J), "joint_dir": J}
    json.dump(prov, open(f"{OUT}/provenance.json", "w"), indent=2)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
