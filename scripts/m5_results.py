"""M5: the full-FT repeat (PLAN §0.1: RAND, LP-rel and WC-Count x seeds 0-1). Do the LoRA
findings hold under full fine-tuning? Tables from runs/ only.

LoRA rows are the Exp 1a runs (seeds 0-1), full-FT rows the m5-full runs (LR 2e-5, decision
32.3; wc_count_x1, decision 32.4). Full-FT WC numbers use fp32 gradients, LoRA's bf16
(decision 33.1; LoRA's were checked against fp32: results/diagnostics/bf16_grad_check.csv).

Writes results/m5/:
- per_run.csv                     every run (both modes)
- table.csv                       mean and std per mode and method
- vs_rand.csv                     method minus RAND, same seed, within each mode
- full_minus_lora.csv             full FT minus LoRA, same method and seed
- wc_levels.csv                   full-FT WC-Count runs: share of weights counted per round
- compute.csv                     GPU seconds per category (charged and logging) per run
- a2_round_curves.csv             target loss at rounds 0-7 (500-example subset) for A2
- a2_gap_by_round.csv             method minus RAND at each round (mean over seeds), per mode
- natwarm.csv                     decision 34.4 ablation: WC-Count with a natural-mix warmup (full FT)
- natwarm_by_round.csv            the same, gap to RAND after each round (500-example subset), per seed
- tables.md                       markdown for the report (incl. the small F4 table)
Usage: uv run python scripts/m5_results.py
"""

import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, finished_runs, target_loss_curve
from curiosity.analysis.style import METHOD_STYLE
from curiosity.analysis.tables import paired_vs, run_rows

OUT = "results/m5"
SEEDS = [0, 1]
METHODS = ["rand", "lp-rel", "wc-count"]
MODES = {"lora": "exp1a", "full": "m5-full"}
BENCH = ["gsm8k", "genmath", "ifeval", "kodcode"]
MODE_LABEL = {"lora": "LoRA", "full": "Full FT"}


def runs_of(mode):
    return [r for r in finished_runs(MODES[mode]) if r["method"] in METHODS and r["seed"] in SEEDS]


def fmt_ms(r, c, nd):
    m, s = r.get(f"{c}_mean"), r.get(f"{c}_std")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def fmt_d(r, c, nd):
    m = r.get(f"{c}_diff_mean")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def first_mix(run: dict, n_steps: int = 16) -> np.ndarray:
    """Cluster shares of the first n_steps batches (16 x 64 = 1,024 examples, inside round 1)."""
    c = [x for e in _jsonl(os.path.join(run["dir"], "selection.jsonl"))[:n_steps] for x in e["clusters"]]
    return np.bincount(c, minlength=64)[:64] / len(c)


def natwarm(L: list[str]) -> None:
    """Decision 34.4 (post hoc): WC-Count with a natural-mix warmup, full FT, seeds 0-1, vs the
    full-FT RAND and WC-Count (uniform warmup) runs on the same seed. Pre-set reading on the mean
    gap to RAND: within +/-0.0005 -> the deficit is mostly the uniform warmup; +0.0010 or more ->
    the warmup isn't the explanation; in between -> partly."""
    L += ["", "### Ablation (decision 34.4, post hoc): WC-Count with a natural-mix warmup, full FT", ""]
    nat = {r["seed"]: r for r in finished_runs("m5-natwarm") if r["method"] == "wc-count" and r["seed"] in SEEDS}
    full = {(r["method"], r["seed"]): r for r in runs_of("full")}
    if sorted(nat) != SEEDS:
        L += [f"(Waiting: the ablation has seeds {sorted(nat)}; the reading needs seeds {SEEDS}.)"]
        return
    df = run_rows(["m5-natwarm", "m5-full"]).set_index(["exp", "method", "seed"])
    rows = []
    for sd in SEEDS:
        rand = df.loc[("m5-full", "rand", sd)]
        uni = df.loc[("m5-full", "wc-count", sd)]
        nw = df.loc[("m5-natwarm", "wc-count", sd)]
        ref = first_mix(full[("rand", sd)], 10 ** 6)  # RAND's whole run = the pool's natural mix
        cur_n = target_loss_curve(nat[sd])
        cur_r = target_loss_curve(full[("rand", sd)])
        r1 = lambda c: float(c[(c["round"] == 1) & ~c["final"]]["target_loss"].iloc[0])  # noqa: E731
        rows.append({"seed": sd, "target_loss": nw["target_loss"], "gap_vs_rand": nw["target_loss"] - rand["target_loss"],
                     "uniform_warmup_gap_vs_rand": uni["target_loss"] - rand["target_loss"],
                     "macro_gap_vs_rand": nw["target_loss_macro"] - rand["target_loss_macro"],
                     "round1_subset_gap_vs_rand": r1(cur_n) - r1(cur_r),
                     "examples": nw["examples"], "noise_share": nw["noise_share"], "repeat_share": nw["repeat_share"],
                     "first1024_tv_to_natural": 0.5 * np.abs(first_mix(nat[sd]) - ref).sum(),
                     "uniform_first1024_tv_to_natural": 0.5 * np.abs(first_mix(full[("wc-count", sd)]) - ref).sum(),
                     "rand_first1024_tv_to_natural": 0.5 * np.abs(first_mix(full[("rand", sd)]) - ref).sum()})
    t = pd.DataFrame(rows).set_index("seed")
    t.to_csv(f"{OUT}/natwarm.csv")
    g = t["gap_vs_rand"].mean()
    verdict = ("mostly the uniform warmup" if abs(g) <= 0.0005 else
               "the warmup isn't the explanation" if g >= 0.0010 else
               "below RAND by more than 0.0005 (not covered by the rule; reported as it is)" if g < -0.0005 else
               "partly the warmup")
    L += ["Gaps are this run minus full-FT RAND, same seed (negative = better). The uniform-warmup gap is "
          "the M5 WC-Count run's. TV = total-variation distance between the cluster mix of the first 1,024 "
          "examples and the pool's natural mix (0 = identical; RAND's own first 1,024 examples give the "
          "sampling-noise floor).", "",
          "| Seed | Target loss | Gap vs RAND | Uniform-warmup gap | Macro gap | Round-1 subset gap | Examples | "
          "NOISE | REPEAT | TV, natural warmup | TV, uniform warmup | TV, RAND |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sd, r in t.iterrows():
        L.append(f"| {sd} | {r['target_loss']:.4f} | {r['gap_vs_rand']:+.4f} | {r['uniform_warmup_gap_vs_rand']:+.4f} | "
                 f"{r['macro_gap_vs_rand']:+.4f} | {r['round1_subset_gap_vs_rand']:+.4f} | {r['examples']:,.0f} | "
                 f"{100 * r['noise_share']:.1f}% | {100 * r['repeat_share']:.1f}% | "
                 f"{r['first1024_tv_to_natural']:.3f} | {r['uniform_first1024_tv_to_natural']:.3f} | "
                 f"{r['rand_first1024_tv_to_natural']:.3f} |")
    L += ["", f"- Mean gap vs RAND: {g:+.4f} (uniform warmup: {t['uniform_warmup_gap_vs_rand'].mean():+.4f}).",
          f"- Pre-set reading (decision 34.4; post hoc): **{verdict}**."]

    def curve(run):  # held-out subset (500 examples) after each round, 0 = before training
        c = target_loss_curve(run)
        return c[~c["final"]].set_index("round")["target_loss"]
    by = []
    for sd in SEEDS:
        r = curve(full[("rand", sd)])
        by.append(pd.DataFrame({"seed": sd, "natural_warmup_gap": curve(nat[sd]) - r,
                                "uniform_warmup_gap": curve(full[("wc-count", sd)]) - r}))
    by = pd.concat(by).rename_axis("round").reset_index()
    by.to_csv(f"{OUT}/natwarm_by_round.csv", index=False)
    L += ["", "Exploratory: WC-Count minus RAND on the held-out subset after each round, by warmup "
          "(full FT; per seed and mean).", "",
          "| Round | Natural, s0 | Natural, s1 | Natural, mean | Uniform, s0 | Uniform, s1 | Uniform, mean |",
          "|---|---|---|---|---|---|---|"]
    for rd, g_ in by.groupby("round"):
        n_, u_ = g_["natural_warmup_gap"].tolist(), g_["uniform_warmup_gap"].tolist()
        L.append(f"| {rd} | " + " | ".join(f"{v:+.4f}" for v in [*n_, np.mean(n_), *u_, np.mean(u_)]) + " |")


def main():
    os.makedirs(OUT, exist_ok=True)
    df = run_rows(list(MODES.values()))
    df["mode"] = df["exp"].map({v: k for k, v in MODES.items()})
    df = df[df["mode"].notna() & df["method"].isin(METHODS) & df["seed"].isin(SEEDS)].copy()
    df.to_csv(f"{OUT}/per_run.csv", index=False)
    cols = ["target_loss", "target_loss_macro"] + BENCH + ["examples", "overhead_share", "noise_share", "repeat_share"]
    g = df.groupby(["mode", "method"])
    t = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std"))
    t.insert(0, "n_seeds", g.size())
    t.to_csv(f"{OUT}/table.csv")

    vs = []
    for mode in MODES:
        sub = df[df["mode"] == mode]
        if (sub["method"] == "rand").any() and sub["method"].nunique() > 1:
            p = paired_vs(sub, ref="rand")
            p.insert(0, "mode", mode)
            vs.append(p)
    vs = pd.concat(vs) if vs else pd.DataFrame()
    vs.to_csv(f"{OUT}/vs_rand.csv")

    fl = []
    for m in METHODS:
        a = df[(df["method"] == m) & (df["mode"] == "lora")].set_index("seed")
        b = df[(df["method"] == m) & (df["mode"] == "full")].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        if seeds:
            row = {"method": m, "n_seeds": len(seeds)}
            for c in ["target_loss", "target_loss_macro"] + BENCH + ["examples"]:
                d = b.loc[seeds, c] - a.loc[seeds, c]
                row[f"{c}_diff_mean"] = d.mean()
                row[f"{c}_seeds_better"] = int(((d < 0) if c.startswith("target_loss") else (d > 0)).sum())
            fl.append(row)
    fl = pd.DataFrame(fl).set_index("method") if fl else pd.DataFrame()
    fl.to_csv(f"{OUT}/full_minus_lora.csv")

    wcl, comp, curves = [], [], []
    for mode in MODES:
        for r in runs_of(mode):
            c = target_loss_curve(r)
            c = c[~c["final"]].assign(mode=mode, method=r["method"], seed=r["seed"])
            curves.append(c)
            s = r["summary"]["compute"]["gpu_s"]
            comp.append({"mode": mode, "method": r["method"], "seed": r["seed"],
                         "wall_clock_min": r["summary"]["wall_clock_s"] / 60,
                         **{f"gpu_s_{k}": v for k, v in s.items()}})
            if mode == "full" and r["method"] == "wc-count":
                for e in _jsonl(os.path.join(r["dir"], "scores.jsonl")):
                    if e.get("wc_count_x1") is not None:
                        wcl.append({"seed": r["seed"], "round": e["round"], "cluster": e.get("cluster"),
                                    "wc_count_x1": e["wc_count_x1"]})
    gap = pd.DataFrame()
    if curves:
        cv = pd.concat(curves)
        cv.to_csv(f"{OUT}/a2_round_curves.csv", index=False)
        gm = cv.groupby(["mode", "method", "round"])["target_loss"].mean().unstack("method")
        if "rand" in gm:
            gap = gm[[m for m in METHODS[1:] if m in gm]].sub(gm["rand"], axis=0)
            gap.to_csv(f"{OUT}/a2_gap_by_round.csv")
    comp = pd.DataFrame(comp)
    comp.to_csv(f"{OUT}/compute.csv", index=False)
    wcl = pd.DataFrame(wcl)
    wcl.to_csv(f"{OUT}/wc_levels.csv", index=False)

    L = ["<!-- Generated by scripts/m5_results.py -->", "",
         "### M5: full fine-tuning vs LoRA, seeds 0–1 (mean ± std)", "",
         "| Mode | Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples | Overhead | NOISE | REPEAT |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        for m in METHODS:
            if (mode, m) not in t.index:
                continue
            r = t.loc[(mode, m)]
            L.append(f"| {MODE_LABEL[mode]} | {METHOD_STYLE[m]['label']} | {fmt_ms(r, 'target_loss', 4)} | "
                     f"{fmt_ms(r, 'target_loss_macro', 4)} | " + " | ".join(fmt_ms(r, b, 1) for b in BENCH)
                     + f" | {r['examples_mean']:,.0f} | {100 * r['overhead_share_mean']:.1f}% | "
                       f"{100 * r['noise_share_mean']:.1f}% | {100 * r['repeat_share_mean']:.1f}% |")
    if len(vs):
        L += ["", "### Method minus RAND, same seed, within each mode", "",
              "Loss: negative = better. Benchmarks: positive = better. (k/n) = seeds on which the method beats RAND.", "",
              "| Mode | Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in vs.iterrows():
            L.append(f"| {MODE_LABEL[r['mode']]} | {METHOD_STYLE[m]['label']} | " + " | ".join(
                [fmt_d(r, c, 4) for c in ("target_loss", "target_loss_macro")] + [fmt_d(r, b, 1) for b in BENCH]) + " |")
    if len(fl):
        L += ["", "### Full FT minus LoRA, same method and seed", "",
              "(k/n) = seeds on which full FT is better.", "",
              "| Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples |",
              "|---|---|---|---|---|---|---|---|"]
        for m, r in fl.iterrows():
            L.append(f"| {METHOD_STYLE[m]['label']} | " + " | ".join(
                [fmt_d(r, c, 4) for c in ("target_loss", "target_loss_macro")] + [fmt_d(r, b, 1) for b in BENCH])
                + f" | {r['examples_diff_mean']:+,.0f} |")
    if len(vs) and set(vs["mode"]) == set(MODES):
        L += ["", "### F4 table (small): target loss minus RAND in each mode (seeds 0–1)", "",
              "| Method | LoRA | Full FT |", "|---|---|---|"]
        for m in METHODS[1:]:
            cells = []
            for mode in MODES:
                hit = vs[(vs.index == m) & (vs["mode"] == mode)]
                cells.append(fmt_d(hit.iloc[0], "target_loss", 4) if len(hit) else "–")
            L.append(f"| {METHOD_STYLE[m]['label']} | " + " | ".join(cells) + " |")
    if len(gap) and set(gap.index.get_level_values("mode")) == set(MODES):
        cols = [(mo, m) for mo in MODES for m in gap.columns]
        L += ["", "### A2 curves: method minus RAND on the held-out subset (500 examples) after each round "
              "(mean over seeds 0–1)", "",
              "Round 0 = before training. In round 1 every adaptive method samples clusters uniformly "
              "(no scores yet).", "",
              "| Round | " + " | ".join(f"{MODE_LABEL[mo]} {METHOD_STYLE[m]['label']}" for mo, m in cols) + " |",
              "|---|" + "---|" * len(cols)]
        for rd in sorted(set(gap.index.get_level_values("round"))):
            L.append(f"| {rd} | " + " | ".join(f"{gap.loc[(mo, rd), m]:+.4f}" for mo, m in cols) + " |")
    if len(wcl):
        w = wcl.groupby("round")["wc_count_x1"].agg(["median", "max"])
        L += ["", "### Full-FT WC-Count runs: share of weights counted (wc_count_x1, fp32 gradients)", "",
              "| Round | Median over clusters and seeds | Max |", "|---|---|---|"]
        for rd, r in w.iterrows():
            L.append(f"| {rd} | {100 * r['median']:.1f}% | {100 * r['max']:.1f}% |")
    if len(comp):
        c = comp.groupby(["mode", "method"]).mean(numeric_only=True)
        c = c.reindex([(mo, m) for mo in MODES for m in METHODS if (mo, m) in c.index])
        keys = [k for k in ("gpu_s_train", "gpu_s_probe", "gpu_s_wc_backward", "gpu_s_logging") if k in c.columns]
        L += ["", "### GPU time per run (mean over seeds; seconds)", "",
              "| Mode | Method | Wall clock (min) | " + " | ".join(k[6:] for k in keys) + " |",
              "|---|---|---|" + "---|" * len(keys)]
        for (mode, m), r in c.iterrows():
            L.append(f"| {MODE_LABEL[mode]} | {METHOD_STYLE[m]['label']} | {r['wall_clock_min']:.1f} | "
                     + " | ".join("–" if pd.isna(r[k]) else f"{r[k]:.0f}" for k in keys) + " |")
    natwarm(L)
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
