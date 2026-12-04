"""M6 tables from runs/ and cache/ only (PLAN §11 Exp 2, §14 M6).

Exp 2 retrains from the base model on exactly the examples the Exp 1a WC-Count run of the
same seed trained on, in four orders (original, shuffled, reversed, easy-to-hard by the
base model's per-example loss), with the source run's per-step learning rates. The
constant-LR arm (decision 27.1, LR per decision 29.7) repeats original and shuffled with
one learning rate after the same warmup.

Writes to results/exp2/:
- per_run.csv          every Exp 2 run (+ the source WC-Count runs)
- table.csv            mean, std over seeds per arm
- replication.csv      original replay minus its source run (should be ~0)
- vs_original.csv      each order minus the original replay, same seed
- constlr.csv          constant-LR arm: LR effect and order effect under constant LR
- difficulty.csv       mean base-model loss of the examples trained in each eighth of training
- tables.md            markdown for docs/reports/M6.md

Usage: uv run python scripts/m6_results.py
"""

import glob
import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, finished_runs
from curiosity.analysis.style import METHOD_STYLE
from curiosity.analysis.tables import mean_std, paired_vs, run_rows

OUT = "results/exp2"
ORDERS = ["order-original", "order-shuffled", "order-reversed", "order-easy-to-hard"]
N_WINDOWS = 8
BENCH = ["gsm8k", "genmath", "ifeval", "kodcode"]


def base_loss_by_id() -> dict[str, float]:
    """Per-example base-model loss on the main pool (MID-PPL's one-time scores)."""
    path = sorted(glob.glob("cache/one_time/pool_loss_base__allenai__OLMo-2-0425-1B__*.json"),
                  key=os.path.getsize)[-1]  # the main pool's (50k examples)
    with open(path) as f:
        d = json.load(f)
    loss = np.array(d["sums"]) / np.maximum(np.array(d["counts"]), 1)
    return dict(zip(d["ids"], loss))


def difficulty(r: dict, base: dict) -> np.ndarray:
    """Mean base-model loss of the examples trained in each eighth of the steps."""
    sel = _jsonl(os.path.join(r["dir"], "selection.jsonl"))
    n = len(sel)
    out = np.zeros(N_WINDOWS)
    for w in range(N_WINDOWS):
        ids = [i for s in sel[w * n // N_WINDOWS:(w + 1) * n // N_WINDOWS] for i in s["ids"]]
        out[w] = np.mean([base[i] for i in ids])
    return out


def _paired(sub: pd.DataFrame, ref: str) -> pd.DataFrame:
    """paired_vs when both `ref` and at least one other arm are present, else empty."""
    if ref not in set(sub["method"]) or sub["method"].nunique() < 2:
        return pd.DataFrame()
    return paired_vs(sub, ref=ref)


def arm(r) -> str:
    return r["method"] + ("+const-lr" if r["cfg"]["exp"] == "exp2-constlr" else "")


def _label(a: str) -> str:
    base, const = a.replace("+const-lr", ""), a.endswith("+const-lr")
    name = {"order-original": "original", "order-shuffled": "shuffled", "order-reversed": "reversed",
            "order-easy-to-hard": "easy-to-hard", "wc-count": "WC-Count (source)"}.get(base, base)
    return name + (", constant LR" if const else "")


def _ms(r, c, nd):
    m, s = r.get(f"{c}_mean"), r.get(f"{c}_std")
    if m is None or pd.isna(m):
        return "–"
    return f"{m:.{nd}f}" if pd.isna(s) else f"{m:.{nd}f} ± {s:.{nd}f}"


def _d(r, c, nd):
    return f"{r[f'{c}_diff_mean']:+.{nd}f} ({int(r[f'{c}_seeds_better'])}/{int(r['n_seeds'])})"


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = finished_runs("exp2") + finished_runs("exp2-constlr")
    if not runs:
        raise SystemExit("no finished Exp 2 runs")
    src = [r for r in finished_runs("exp1a") if r["method"] == "wc-count" and r["seed"] in (0, 1, 2)]
    df = run_rows(["exp2", "exp2-constlr"])
    df["arm"] = df["method"] + df["exp"].map({"exp2": "", "exp2-constlr": "+const-lr"})
    s = run_rows(["exp1a"])
    s = s[(s["method"] == "wc-count") & s["seed"].isin([0, 1, 2])].assign(arm="wc-count")
    allr = pd.concat([df, s], ignore_index=True)
    allr.to_csv(f"{OUT}/per_run.csv", index=False)
    arms = [a for a in ["wc-count"] + ORDERS + [o + "+const-lr" for o in ORDERS[:2]] if a in set(allr["arm"])]
    t = mean_std(allr, by="arm").reindex(arms)
    t.to_csv(f"{OUT}/table.csv")

    # replication: original replay minus the source run, same seed
    rep = allr[allr["arm"].isin(["order-original", "wc-count"])].assign(method=lambda d: d["arm"])
    repl = _paired(rep, "wc-count")
    repl.to_csv(f"{OUT}/replication.csv")

    # each order minus the original replay (source LR), same seed
    so = df[df["exp"] == "exp2"].assign(method=lambda d: d["arm"])
    vs = _paired(so, "order-original")
    if len(vs):
        vs = vs.reindex([o for o in ORDERS[1:] if o in vs.index])
    vs.to_csv(f"{OUT}/vs_original.csv")

    # constant-LR arm (seeds 0-1): LR effect (const original - source original) and the
    # order effect under each LR (shuffled - original)
    cl_rows = []
    pairs = [("order-original+const-lr", "order-original", "LR schedule: constant minus source (original order)"),
             ("order-shuffled+const-lr", "order-original+const-lr", "order under constant LR: shuffled minus original"),
             ("order-shuffled", "order-original", "order under source LR: shuffled minus original (same seeds)")]
    for a, b, what in pairs:
        sub = df[df["arm"].isin([a, b])].assign(method=lambda d: d["arm"])
        seeds = set(sub.loc[sub["arm"] == a, "seed"]) & set(sub.loc[sub["arm"] == b, "seed"])
        sub = sub[sub["seed"].isin(seeds & set(df.loc[df["exp"] == "exp2-constlr", "seed"]))]
        if {a, b} <= set(sub["arm"]):
            p = paired_vs(sub, ref=b).loc[[a]]
            p.insert(0, "comparison", what)
            cl_rows.append(p)
    cl = pd.concat(cl_rows) if cl_rows else pd.DataFrame()
    cl.to_csv(f"{OUT}/constlr.csv")

    base = base_loss_by_id()
    drow = []
    for r in runs + src:
        a = "wc-count" if r["cfg"]["exp"] == "exp1a" else arm(r)
        for w, v in enumerate(difficulty(r, base)):
            drow.append({"arm": a, "seed": r["seed"], "window": w, "base_loss": v})
    diff = pd.DataFrame(drow)
    diff.to_csv(f"{OUT}/difficulty.csv", index=False)

    L = ["<!-- Generated by scripts/m6_results.py -->", "",
         "### Exp 2: WC-Count's training data replayed in four orders (mean ± std over seeds)", "",
         "| Arm | Seeds | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a, r in t.iterrows():
        L.append(f"| {_label(a)} | {r['seeds']} | {_ms(r, 'target_loss', 4)} | {_ms(r, 'target_loss_macro', 4)} | "
                 + " | ".join(_ms(r, c, 1) for c in BENCH) + f" | {r['examples_mean']:,.0f} |")
    if len(repl):
        r = repl.iloc[0]
        L += ["", "### Replication check: original replay minus its source run (same seed)", "",
              "| Target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|",
              "| " + " | ".join(f"{r[f'{c}_diff_mean']:+.{nd}f}" for c, nd in [("target_loss", 5)] + [(b, 1) for b in BENCH]) + " |"]
    if len(vs):
        L += ["", "### Each order minus the original replay (same seed; source LR)", "",
              "Loss: negative = better. Benchmarks: positive = better. (k/n) = seeds on which the order is better.", "",
              "| Order | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|---|"]
        for o, r in vs.iterrows():
            L.append(f"| {_label(o)} | " + " | ".join(_d(r, c, nd) for c, nd in
                                                     [("target_loss", 4), ("target_loss_macro", 4)] + [(b, 1) for b in BENCH]) + " |")
    if len(cl):
        L += ["", "### Constant-LR arm (seeds 0–1)", "",
              "| Comparison | Target loss | GSM8K | Gen. math | IFEval | KodCode |", "|---|---|---|---|---|---|"]
        for _, r in cl.iterrows():
            L.append(f"| {r['comparison']} | " + " | ".join(_d(r, c, nd) for c, nd in
                                                           [("target_loss", 4)] + [(b, 1) for b in BENCH]) + " |")
    dm = diff.groupby(["arm", "window"])["base_loss"].mean().unstack()
    dm = dm.reindex([a for a in arms if a in dm.index])
    L += ["", "### Difficulty of the trained examples: mean base-model loss per eighth of training (mean over seeds)", "",
          "| Arm | " + " | ".join(str(w + 1) for w in range(N_WINDOWS)) + " |", "|---|" + "---|" * N_WINDOWS]
    for a, row in dm.iterrows():
        L.append(f"| {_label(a)} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    with open(f"{OUT}/tables.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
