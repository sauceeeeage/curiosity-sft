"""Generate the markdown tables for docs/reports/M0.md from results/m0/*, the MVP pool
and the M0 timing run. Writes results/m0/tables.md.

Usage: uv run python scripts/m0_report_tables.py [--timing-run runs/<dir>]
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

R = "results/m0"


def md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def short(s: str) -> str:
    return s.replace("ai2-adapt-dev/", "").replace("allenai/", "")


def tulu_table() -> str:
    d = pd.read_csv(f"{R}/tulu_sources.csv")
    d["source"] = d["source"].map(short)
    d["strict_answer"] = d["ans_boxed"] + d["ans_hash"]
    out = d[["source", "n_total", "dropped_by_plan", "share_of_kept_mixture", "tok_mean",
             "tok_median", "lost_at_1024", "lost_at_1536", "lost_at_2048", "strict_answer"]]
    out = out.rename(columns={"share_of_kept_mixture": "share", "tok_mean": "mean_tok",
                              "tok_median": "median_tok", "dropped_by_plan": "dropped"})
    out["mean_tok"] = out["mean_tok"].round(0).astype(int)
    out["median_tok"] = out["median_tok"].round(0).astype(int)
    return md(out)


def kodcode_tables() -> str:
    parts = []
    counts = pd.read_csv(f"{R}/kodcode_counts.csv")
    parts.append("Counts by style and difficulty (train split):\n\n" + md(
        counts.groupby("style")[["easy", "medium", "hard"]].sum().reset_index()
        .query("style != 'All'")))
    f = pd.read_csv(f"{R}/kodcode_funnel.csv")
    parts.append("Filter funnel, instruct style, all difficulties:\n\n" + md(f))
    tp = pd.read_csv(f"{R}/kodcode_third_party_modules.csv").head(10)
    tp.columns = ["module", "n_problems"]
    parts.append("Most common third-party modules among dropped problems:\n\n" + md(tp))
    ln = pd.read_csv(f"{R}/kodcode_lengths.csv")
    parts.append("Token lengths after formatting (kept problems):\n\n" + md(ln))
    with open(f"{R}/kodcode_summary.json") as fh:
        s = json.load(fh)
    rc = s["reference_solution_check"]
    parts.append(f"Kept problems by difficulty: {s['kept_instruct_by_difficulty']}.\n\n"
                 f"Reference solutions passing their own tests in our sandbox: "
                 f"{rc['pass_rate']:.3f} of {rc['n']} ({rc['status']}).")
    with open(f"{R}/kodcode_learnability.json") as fh:
        L = json.load(fh)
    rows = [{"difficulty": d, "n": L[d]["n"], "solve_rate": L[d]["solve_rate"],
             "pass": L[d]["status"].get("pass", 0), "fail": L[d]["status"].get("fail", 0),
             "error": L[d]["status"].get("error", 0), "timeout": L[d]["status"].get("timeout", 0),
             "skipped_ref_fail": L[d]["reference_failed_and_skipped"],
             "no_code_block": L[d]["no_code_block"]} for d in ["easy", "medium"]]
    parts.append(f"Learnability check ({L['model']}, greedy, max {L['max_new_tokens']} new "
                 f"tokens):\n\n" + md(pd.DataFrame(rows)) + f"\n\nDecision rule result: **{L['decision']}**.")
    return "\n\n".join(parts)


def projection_table() -> str:
    d = pd.read_csv(f"{R}/pool_projection.csv")
    rows = []
    for rule, g in d.groupby("rule"):
        mean = (g["pool_share"] * g["mean_tokens_fit"]).sum() / g["pool_share"].sum()
        rows.append({"length_rule": rule, "projected_pool_mean_tokens": mean})
    d2 = d[d["source"].str.contains("personahub_math")].copy()
    d2["source"] = d2["source"].map(short)
    return md(pd.DataFrame(rows), ".1f") + "\n\n" + md(
        d2[["rule", "source", "limit", "fit_rate", "mean_tokens_fit"]], ".3f")


def pool_tables(pool_dir="data/pools/mvp") -> str:
    with open(f"{pool_dir}/manifest.json") as fh:
        man = json.load(fh)
    pool = pd.read_parquet(f"{pool_dir}/pool.parquet")
    comp = pool.groupby("source").agg(n=("id", "size"), mean_tok=("n_tokens", "mean"),
                                      verifiable=("verifiable", "mean")).reset_index()
    comp["share"] = comp["n"] / len(pool)
    comp["source"] = comp["source"].map(short)
    comp = comp.sort_values("n", ascending=False)[["source", "n", "share", "mean_tok", "verifiable"]]
    pur = pd.read_csv(f"results/{man['spec']['name']}_purity.csv")
    probes = pd.read_parquet(f"{pool_dir}/probes.parquet")
    pv = probes.groupby("cluster")["verifiable"].mean().rename("probe_verifiable_share")
    pur = pur.merge(pv, left_on="cluster", right_index=True, how="left")
    weighted = (pur["top_share"] * pur["size"]).sum() / pur["size"].sum()
    n_verif = int((pur["probe_verifiable_share"] >= 0.8).sum())
    sizes = man["sizes"]
    return (f"Sizes: {sizes}. Mean tokens per pool example: {man['pool_mean_tokens']:.1f}. "
            f"Uniform-guessing loss for NOISE: ln({man['noise_vocab_size']}) = "
            f"{man['uniform_guess_loss']:.3f}. Probes borrowed from the pool: "
            f"{man['probes_borrowed_from_pool']}.\n\nComposition by source:\n\n" + md(comp)
            + f"\n\nCluster purity (size-weighted top-source share {weighted:.3f}; clusters "
            f"with ≥80% verifiable probes: {n_verif}):\n\n" + md(pur))


def benchmark_table() -> str:
    with open(f"{R}/benchmark.json") as fh:
        b = json.load(fh)
    rows = []
    for r in b["runs"]:
        best = r["best"]
        rows.append({"mode": r["mode"], "optimizer": r["optimizer"], "max_len": r["seqlen"],
                     "grad_ckpt": r["grad_checkpointing"],
                     "max_micro_batch": best["micro_batch"] if best else "does not fit",
                     "tok_per_s_at_max": best["tokens_per_s"] if best else float("nan"),
                     "peak_gb_at_max": best["peak_mem_gb"] if best else float("nan")})
    t = md(pd.DataFrame(rows), ".1f")
    fw = "; ".join(f"len {k}: {v['tokens_per_s']:.0f} tok/s (micro-batch {v['micro_batch']})"
                   for k, v in b["forward_only"].items())
    gen = md(pd.DataFrame(b["generation_hf"])[["batch_size", "max_new_tokens", "n",
                                                "generated_tokens", "seconds",
                                                "gen_tokens_per_s", "peak_mem_gb"]], ".1f")
    return (f"GPU: {b['gpu']}; memory cap {b['mem_cap_gb']} GB; other processes were using "
            f"{b['other_gpu_mem_mb_at_start']} MB at start.\n\n" + t
            + f"\n\nForward only (probing / eval): {fw}.\n\nHF greedy generation (AI2-SFT, "
            f"128 GSM8K train questions):\n\n" + gen)


def timing(run_dir: str | None) -> str:
    if not run_dir:
        hits = sorted(glob.glob("runs/*_m0timing_rand_s0"))
        run_dir = hits[-1] if hits else None
    if not run_dir or not os.path.exists(f"{run_dir}/summary.json"):
        return "(timing run not found)"
    with open(f"{run_dir}/summary.json") as fh:
        s = json.load(fh)
    c = s["compute"]
    rows = []
    for cat in ["train", "logging", "one_time"]:
        tok = c["tokens"].get(cat, 0)
        sec = c["gpu_s"].get(cat, 0.0)
        rows.append({"category": cat, "tokens": tok, "gpu_s": sec,
                     "tok_per_s": tok / sec if sec else float("nan")})
    return (f"Run `{run_dir}`: {s['steps']} steps, {s['examples_trained']} examples, "
            f"charged/F = {s['charged_over_budget']:.4f}, wall clock {s['wall_clock_s']:.0f} s, "
            f"peak memory {s['peak_mem_gb']}.\n\n" + md(pd.DataFrame(rows), ".1f"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing-run", default=None)
    args = ap.parse_args()
    sections = [("Tulu sources", tulu_table()), ("KodCode", kodcode_tables()),
                ("Length-rule projection", projection_table()), ("MVP pool", pool_tables()),
                ("GPU benchmark", benchmark_table()), ("Timing run", timing(args.timing_run))]
    text = "\n\n".join(f"## {t}\n\n{b}" for t, b in sections) + "\n"
    with open(f"{R}/tables.md", "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
