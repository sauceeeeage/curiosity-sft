"""M4 tables from runs/ and results/ only (PLAN §11 Exp 1b, §14 M4).

Exp 1b asks whether correctness-based curiosity (solve rates on verifiable math and code
clusters) beats the loss-based version of the same measure. Each new method is compared
with its loss-based parent from Exp 1a on the same seed (LP-solve vs LP-rel, GOLD-solve vs
GOLD-ref) and with RAND. Seeds 0-2 everywhere.

Writes to results/exp1b/:
- per_run.csv          the Exp 1b runs and the Exp 1a runs they are compared with
- table.csv            mean, std over seeds
- paired.csv           LP-solve minus LP-rel, GOLD-solve minus GOLD-ref, each minus RAND
- cost_breakdown.csv   charged FLOPs and GPU time by category (the generation cost)
- solve_rates.csv      solve rate on the verifiable probes per run and round (math, code, all)
- verifiable_share.csv share of trained examples from the 9 verifiable clusters, by window
- solve_churn.csv      answers that flip wrong->right / right->wrong between scoring rounds
- measures_across_exp1.csv, level_vs_change.csv  every curiosity measure of Exp 1a/1b ranked
                       by target loss; level-based minus change-based (decision 30.3)
- tables.md            markdown for docs/reports/M4.md
and results/tables/exp1b_table.tex (booktabs).

Usage: uv run python scripts/m4_results.py
"""

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, finished_runs, selection, window_shares
from curiosity.analysis.style import METHOD_STYLE
from curiosity.analysis.tables import mean_std, paired_vs, run_rows

OUT = "results/exp1b"
SEEDS = [0, 1, 2]
ORDER = ["rand", "lp-rel", "lp-solve", "gold-ref", "gold-solve"]
PAIRS = [("lp-solve", "lp-rel"), ("gold-solve", "gold-ref"), ("lp-solve", "rand"), ("gold-solve", "rand")]
CATS = ["train", "probe", "generation"]
N_WINDOWS = 8


def solve_meta():
    with open("results/main/solve_probes.json") as f:
        sp = json.load(f)
    ver = [int(c) for c in sp["verifiable_clusters"]]
    kind = {int(c): ("math" if v["math"] else "code") for c, v in sp["per_cluster_report"].items()}
    return ver, kind


def runs_used():
    out = []
    for exp, methods in [("exp1a", ["rand", "lp-rel", "gold-ref"]), ("exp1b", ["lp-solve", "gold-solve"])]:
        out += [r for r in finished_runs(exp) if r["method"] in methods and r["seed"] in SEEDS]
    return out


def costs(r: dict) -> dict:
    """Charged FLOPs by category as a share of F, GPU-seconds by category, wall clock."""
    c, s = r["summary"]["compute"], r["summary"]
    F = s["budget_flops"]
    row = {f"flops_{k}_share": c["flops"].get(k, 0.0) / F for k in CATS}
    row.update({f"gpu_s_{k}": c["gpu_s"].get(k, 0.0) for k in CATS + ["logging"]})
    row["gen_tokens"] = c["tokens"].get("generation", 0)
    gpu_charged = sum(c["gpu_s"].get(k, 0.0) for k in CATS)
    row["gpu_generation_share"] = c["gpu_s"].get("generation", 0.0) / gpu_charged if gpu_charged else 0.0
    row["wall_clock_min"] = s["wall_clock_s"] / 60
    return row


def solve_rates(r: dict, kind: dict) -> pd.DataFrame:
    sc = pd.DataFrame([x for x in _jsonl(os.path.join(r["dir"], "scores.jsonl")) if "solve_rate" in x])
    if sc.empty:
        return sc
    sc["kind"] = sc["cluster"].map(kind)
    rows = []
    for (rnd, fin), g in sc.groupby(["round", "final"]):
        row = {"method": r["method"], "seed": r["seed"], "round": int(rnd), "final": bool(fin),
               "charged_flops": g["charged_flops"].iloc[0], "solve_all": g["solve_rate"].mean()}
        for k in ("math", "code"):
            row[f"solve_{k}"] = g.loc[g["kind"] == k, "solve_rate"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def solve_churn(r: dict) -> pd.DataFrame:
    """Between consecutive solve measurements (fixed probes, greedy decoding): how many
    answers go from wrong to right (gain) and right to wrong (loss). LP-solve scores the
    net change per cluster, so churn in both directions is noise in its signal."""
    by: dict = {}
    for x in _jsonl(os.path.join(r["dir"], "solve.jsonl")):
        by.setdefault((x["round"], x["final"]), {})[x["id"]] = x["passed"]
    keys = sorted(by)
    rows = []
    for a, b in zip(keys, keys[1:]):
        A, B = by[a], by[b]
        gain = sum(1 for i in A if not A[i] and B[i])
        loss = sum(1 for i in A if A[i] and not B[i])
        rows.append({"method": r["method"], "seed": r["seed"], "from_round": a[0], "to_round": b[0],
                     "to_final": b[1], "n": len(A), "gain": gain, "loss": loss, "net": gain - loss})
    return pd.DataFrame(rows)


def verifiable_share(r: dict, ver: list[int], n_clusters: int) -> np.ndarray:
    sh = window_shares(selection(r), N_WINDOWS, n_clusters)
    return sh[:, ver].sum(axis=1)


def _label(m):
    return METHOD_STYLE.get(m, {"label": m})["label"]


def _ms(r, c, nd, k=1.0):
    m, s = r.get(f"{c}_mean"), r.get(f"{c}_std")
    if m is None or pd.isna(m):
        return "–"
    return f"{k * m:.{nd}f}" if s is None or pd.isna(s) else f"{k * m:.{nd}f} ± {k * s:.{nd}f}"


def write_markdown(t, pv, cost, solve, vshare, path, churn=None):
    L = ["<!-- Generated by scripts/m4_results.py -->", "",
         "### Exp 1b with its Exp 1a comparisons, seeds 0–2 (mean ± std)", "",
         "| Method | Target loss | Macro target loss (exploratory) | GSM8K | Gen. math | IFEval | KodCode | Examples | Verifiable share |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        L.append(f"| {_label(m)} | {_ms(r, 'target_loss', 4)} | {_ms(r, 'target_loss_macro', 4)} | "
                 + " | ".join(_ms(r, c, 1) for c in ["gsm8k", "genmath", "ifeval", "kodcode"])
                 + f" | {r['examples_mean']:,.0f} | {100 * vshare.loc[m, 'whole_run']:.1f}% |")
    L += ["", "### Paired differences (same seed)", "",
          "Loss: negative = better. Benchmarks: positive = better. (k/3) = seeds on which the first method is better.", "",
          "| Comparison | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |",
          "|---|---|---|---|---|---|---|"]
    for (a, b), r in pv.iterrows():
        cells = []
        for c, nd in [("target_loss", 4), ("target_loss_macro", 4), ("gsm8k", 1), ("genmath", 1),
                      ("ifeval", 1), ("kodcode", 1)]:
            cells.append(f"{r[f'{c}_diff_mean']:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})")
        L.append(f"| {_label(a)} − {_label(b)} | " + " | ".join(cells) + " |")
    L += ["", "### Compute by category (mean over seeds 0–2)", "",
          "Share of the FLOPs budget F, and GPU minutes. Generation = greedy solve-rate decoding at rounds 1–7 "
          "(charged); round 0 is one-time, and the end-of-run measurement is logging.", "",
          "| Method | Train (F) | Probe (F) | Generation (F) | Train (GPU min) | Probe (GPU min) | Generation (GPU min) | Generation share of charged GPU time | Wall clock (min) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m, r in cost.iterrows():
        L.append(f"| {_label(m)} | {100 * r['flops_train_share']:.1f}% | {100 * r['flops_probe_share']:.1f}% | "
                 f"{100 * r['flops_generation_share']:.2f}% | {r['gpu_s_train'] / 60:.1f} | {r['gpu_s_probe'] / 60:.1f} | "
                 f"{r['gpu_s_generation'] / 60:.1f} | {100 * r['gpu_generation_share']:.0f}% | {r['wall_clock_min']:.1f} |")
    if not solve.empty:
        last = solve[solve["final"]]
        first = solve[solve["round"] == 0]
        L += ["", "### Solve rate on the 144 verifiable probes (greedy; mean over seeds 0–2)", "",
              "| Method | Round 0 (base) | End of run | Math clusters, end | Code clusters, end |", "|---|---|---|---|---|"]
        for m in [m for m in ORDER if m in set(solve["method"])]:
            f0, f1 = first[first["method"] == m], last[last["method"] == m]
            L.append(f"| {_label(m)} | {100 * f0['solve_all'].mean():.1f}% | {100 * f1['solve_all'].mean():.1f}% "
                     f"± {100 * f1['solve_all'].std(ddof=1):.1f} | {100 * f1['solve_math'].mean():.1f}% | "
                     f"{100 * f1['solve_code'].mean():.1f}% |")
    if churn is not None and not churn.empty:
        c = churn[~churn["to_final"]]
        L += ["", "### Answer churn between consecutive scoring rounds (rounds 0→1 … 6→7; all Exp 1b runs)", "",
              "| Method | Probes | Wrong → right per round | Right → wrong per round | Flipped (either way) | Net change (mean of absolute) |",
              "|---|---|---|---|---|---|"]
        for m in [m for m in ORDER if m in set(c["method"])]:
            g = c[c["method"] == m]
            L.append(f"| {_label(m)} | {int(g['n'].iloc[0])} | {g['gain'].mean():.1f} | {g['loss'].mean():.1f} | "
                     f"{100 * ((g['gain'] + g['loss']) / g['n']).mean():.1f}% | {g['net'].abs().mean():.1f} |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


SIGNAL = {"lp-rel": "change in loss", "lp-abs": "change in loss", "lp-solve": "change in solve rate",
          "gold-ref": "level (loss vs reference)", "gold-solve": "level (solve rate)",
          "wc-adam": "weight change", "wc-count": "weight change"}


def measures_across(path_csv: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pattern across experiments (decision 30.3; noticed after the fact, not a pre-set
    test): every curiosity measure of Exp 1a and 1b, seeds 0-2, ranked by target loss, with
    the kind of signal it scores; plus level-based minus change-based on the same seed."""
    df = run_rows(["exp1a", "exp1b"])
    df = df[df["method"].isin(list(SIGNAL)) & df["seed"].isin(SEEDS)]
    t = mean_std(df).sort_values("target_loss_mean")
    t.insert(0, "signal", [SIGNAL[m] for m in t.index])
    t.to_csv(path_csv)
    rows = []
    for a, b in [("gold-ref", "lp-rel"), ("gold-solve", "lp-solve")]:
        p = paired_vs(df[df["method"].isin([a, b])], ref=b).loc[[a]]
        p.index = pd.MultiIndex.from_tuples([(a, b)], names=["method", "vs"])
        rows.append(p)
    return t, pd.concat(rows)


def measures_markdown(t: pd.DataFrame, lv: pd.DataFrame) -> list[str]:
    L = ["", "### Pattern across Exp 1a and 1b: curiosity measures ranked by target loss (seeds 0–2; noticed after the fact, not a pre-set test)", "",
         "| Rank | Measure | Scores | Target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|---|---|"]
    for i, (m, r) in enumerate(t.iterrows(), 1):
        L.append(f"| {i} | {_label(m)} | {r['signal']} | {_ms(r, 'target_loss', 4)} | "
                 + " | ".join(_ms(r, c, 1) for c in ["gsm8k", "genmath", "ifeval", "kodcode"]) + " |")
    L += ["", "| Level-based minus change-based (same seed) | Target loss | GSM8K | Gen. math | IFEval | KodCode |",
          "|---|---|---|---|---|---|"]
    for (a, b), r in lv.iterrows():
        L.append(f"| {_label(a)} − {_label(b)} | " + " | ".join(
            f"{r[f'{c}_diff_mean']:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"
            for c, nd in [("target_loss", 4), ("gsm8k", 1), ("genmath", 1), ("ifeval", 1), ("kodcode", 1)]) + " |")
    return L


def latex_table(t, path):
    cols = [("target_loss", "Target loss", 4), ("gsm8k", "GSM8K", 1), ("genmath", "Gen.\\ math", 1),
            ("ifeval", "IFEval", 1), ("kodcode", "KodCode", 1)]
    fmt = (lambda m, s, nd: "--" if pd.isna(m) else
           (f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} $\\pm$ {s:.{nd}f}"))
    lines = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
             "Method & " + " & ".join(c[1] for c in cols) + " \\\\", "\\midrule"]
    for m, r in t.iterrows():
        lines.append(_label(m) + " & " + " & ".join(fmt(r.get(f"{c}_mean"), r.get(f"{c}_std"), nd)
                                                    for c, _, nd in cols) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("% Generated by scripts/m4_results.py; mean +- std over seeds 0-2.\n" + "\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = runs_used()
    ver, kind = solve_meta()
    n_clusters = 34
    df = run_rows(["exp1a", "exp1b"])
    df = df[df["dir"].isin([r["dir"] for r in runs])]
    extra = pd.DataFrame([{"dir": r["dir"], **costs(r)} for r in runs])
    df = df.merge(extra, on="dir")
    df.to_csv(f"{OUT}/per_run.csv", index=False)
    t = mean_std(df).reindex([m for m in ORDER if m in set(df["method"])])
    t.to_csv(f"{OUT}/table.csv")
    pv = []
    for a, b in PAIRS:
        sub = df[df["method"].isin([a, b])]
        if {a, b} <= set(sub["method"]):
            p = paired_vs(sub, ref=b).loc[[a]]
            p.index = pd.MultiIndex.from_tuples([(a, b)], names=["method", "vs"])
            pv.append(p)
    pv = pd.concat(pv)
    pv.to_csv(f"{OUT}/paired.csv")
    cost_cols = [c for c in extra.columns if c != "dir"]
    cost = df.groupby("method")[cost_cols].mean().reindex(t.index)
    cost.to_csv(f"{OUT}/cost_breakdown.csv")
    solve = pd.concat([solve_rates(r, kind) for r in runs if r["method"].endswith("solve")] or [pd.DataFrame()])
    solve.to_csv(f"{OUT}/solve_rates.csv", index=False)
    vs_rows = []
    for r in runs:
        v = verifiable_share(r, ver, n_clusters)
        vs_rows += [{"method": r["method"], "seed": r["seed"], "window": w, "share": v[w]} for w in range(N_WINDOWS)]
        sel = selection(r)
        vs_rows.append({"method": r["method"], "seed": r["seed"], "window": "whole_run",
                        "share": float(np.isin(sel["cluster"], ver).mean())})
    vsh = pd.DataFrame(vs_rows)
    vsh.to_csv(f"{OUT}/verifiable_share.csv", index=False)
    vshare = vsh[vsh["window"] == "whole_run"].groupby("method")["share"].mean().to_frame("whole_run")
    churn = pd.concat([solve_churn(r) for r in runs if r["method"].endswith("solve")] or [pd.DataFrame()])
    churn.to_csv(f"{OUT}/solve_churn.csv", index=False)
    write_markdown(t, pv, cost, solve, vshare, f"{OUT}/tables.md", churn)
    mt, lv = measures_across(f"{OUT}/measures_across_exp1.csv")
    lv.to_csv(f"{OUT}/level_vs_change.csv")
    with open(f"{OUT}/tables.md", "a") as f:
        f.write("\n".join(measures_markdown(mt, lv)) + "\n")
    latex_table(t, "results/tables/exp1b_table.tex")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(open(f"{OUT}/tables.md").read())


if __name__ == "__main__":
    main()
