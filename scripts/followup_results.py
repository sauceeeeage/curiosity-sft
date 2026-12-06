"""Results of the follow-up queue (follow-ups after Exp 3, Dec 6 afternoon; exploratory).

Scoring, fixed before any fresh-test score was seen:
- Main loss: primary = fresh natural-mix set ("main_fresh"); secondary = old held-out set ("main_old").
- Cluster-balanced loss (mean of the 32 real clusters' losses): primary = balanced companion set
  ("cb_bal"); also on the fresh natural-mix set ("cb_nat") and the old set ("cb_old").
- Junk-pool runs: primary = the clean held-out loss of last night's junk test (old held-out set,
  "main_old"); secondary = the fresh sets.

Pre-set rules (from the plan; "lower" = the method's loss minus the reference's, same seed, < 0):
1. T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds (5-9). Seeds 0-4 are
   reported too, labeled as already seen.
2. PRETRAIN-T (main, seeds 5-9) beats RAND on the main loss if lower on all 5 seeds; the same rule
   for the cluster-balanced loss. Also compared with T-LEARN 5-9.
3. PRETRAIN-T (junk20, seeds 0-4) beats RAND if its clean held-out loss is lower on all 5 seeds. Also
   compared with T-LEARN and UNIF; training share per junk type.
4. MIX-T (main, seeds 5-9): the rules of item 2. Also: if MIX-T is within +-0.0005 of T-LEARN on the
   cluster-balanced loss, T-LEARN's gain is reported as explained by its mix alone.
5. RAND-short (main, seeds 5-9): if it is within +-0.0005 of T-LEARN on both losses, T-LEARN's edge is
   reported as explained by length.
   "Within +-0.0005" is read as: the mean over seeds 5-9 of the paired difference (method minus
   T-LEARN, same seed) on the primary set lies in [-0.0005, +0.0005] (fixed before scoring).
With fewer than 5 paired seeds a rule reports k/n and declares nothing.
7. Every other saved main-pool adapter on the fresh sets: gap to RAND (paired seeds), no rule.

Outputs: results/followups/per_run.csv, results.md (+ item tables as CSV)
Usage: uv run python scripts/followup_results.py
"""

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs, selection

OUT = "results/followups"
SCORES = f"{OUT}/scores"
WITHIN = 0.0005
NAMES = {"rand": "RAND", "t-learn": "T-LEARN", "pretrain-t": "PRETRAIN-T", "mix-t": "MIX-T",
         "rand-short": "RAND-short", "unif": "UNIF", "wc-count": "WC-Count", "rand-half": "RAND at 0.5F"}
METRICS = {"main_fresh": "main loss, fresh natural-mix set (primary)",
           "main_old": "main loss, old held-out set",
           "cb_bal": "cluster-balanced loss, balanced set (primary)",
           "cb_nat": "cluster-balanced loss, fresh natural-mix set",
           "cb_old": "cluster-balanced loss, old held-out set"}


def f(v, nd=4):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{nd}f}".replace("-", "−")


def row(r, label=None):
    ev = [e for e in _jsonl(os.path.join(r["dir"], "eval.jsonl")) if e.get("task") == "target_loss" and e["final"]][0]
    real = cluster_ids(r["cfg"])["real"][:32]
    s = r["summary"]
    out = {"exp": r["cfg"]["exp"], "method": label or r["method"], "seed": r["seed"], "dir": r["dir"],
           "main_old": s["final_target_loss"], "cb_old": float(np.mean([ev["per_cluster"][str(c)] for c in real])),
           "overhead": 1 - s["compute"]["flops"]["train"] / s["charged_flops"],
           "examples": s["examples_trained"], "mean_tokens": s["compute"]["tokens"]["train"] / s["examples_trained"],
           "main_fresh": np.nan, "cb_bal": np.nan, "cb_nat": np.nan}
    p = f"{SCORES}/{r['cfg']['exp']}_{r['method']}_s{r['seed']}.json"
    if os.path.exists(p):
        with open(p) as fh:
            sets = json.load(fh)["sets"]
        out.update(main_fresh=sets["fresh_natural"]["loss"], cb_nat=sets["fresh_natural"]["macro"],
                   cb_bal=sets["fresh_balanced"]["macro"])
    return out


def load_all():
    rows = []
    pick = {"exp1a": None, "exp1b": None, "exp2": None, "exp2-followup": None, "exp2-lpabs": None,
            "exp2-constlr": None, "exp2-followup-constlr": None, "exp3": None, "full": None, "secondary": None,
            "tau-sens0.25": None, "tau-sens1.0": None, "fu-main": None, "fu-half": "rand-half",
            "junk20": None, "fu-junk20": None}
    for exp, lab in pick.items():
        for r in finished_runs(exp):
            rows.append({**row(r, lab), "pool": "junk20" if "junk20" in exp else "main"})
    return pd.DataFrame(rows)


def sub(df, pool, method, exps=None):
    d = df[(df["pool"] == pool) & (df["method"] == method)]
    if exps:
        d = d[d["exp"].isin(exps)]
    return d.set_index("seed")


def paired(a, b, col, seeds):
    s = [x for x in seeds if x in a.index and x in b.index and not np.isnan(a.loc[x, col]) and not np.isnan(b.loc[x, col])]
    return s, (a.loc[s, col] - b.loc[s, col]) if s else pd.Series(dtype=float)


def rule(a, b, col, seeds, name_a, name_b):
    s, d = paired(a, b, col, seeds)
    k = int((d < 0).sum())
    if len(s) < len(list(seeds)):
        verdict = f"only {len(s)}/{len(list(seeds))} seeds scored: nothing declared"
    else:
        verdict = f"**{name_a} beats {name_b}**" if k == len(s) else f"does not beat {name_b} (lower on {k}/{len(s)})"
    return s, d, k, verdict


def cmp_rows(L, a, refs, cols, seeds, name_a, rules=()):
    """One table row per (reference, metric): k lower, mean and per-seed differences, reading."""
    L += ["| Comparison | Metric | Seeds | Lower on | Mean difference | Per seed | Reading |", "|---|---|---|---|---|---|---|"]
    out = {}
    for ref_name, b in refs:
        for col in cols:
            s, d, k, verdict = rule(a, b, col, seeds, name_a, ref_name)
            reading = verdict if (ref_name, col) in rules else "comparison only"
            out[(ref_name, col)] = (s, d, k, reading)
            L.append(f"| {name_a} − {ref_name} | {METRICS[col]} | {','.join(map(str, s)) or '–'} | {k}/{len(s)} | "
                     f"{f(d.mean()) if len(d) else '–'} | {', '.join(f(v) for v in d)} | {reading} |")
    L.append("")
    return out


def within(a, b, col, seeds):
    s, d = paired(a, b, col, seeds)
    if len(s) < len(list(seeds)):
        return None, d
    return abs(d.mean()) <= WITHIN, d


def junk_shares(dirs_runs, kind):
    out = []
    for r in dirs_runs:
        cl = selection(r)["cluster"].to_numpy()
        out.append({"method": r["method"], "exp": r["cfg"]["exp"], "seed": r["seed"],
                    "junk": float(np.isin(cl, list(kind)).mean()),
                    "noise": float(np.isin(cl, [c for c, k in kind.items() if k == "noise"]).mean()),
                    "mismatch": float(np.isin(cl, [c for c, k in kind.items() if k == "mismatch"]).mean())})
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_all()
    df.to_csv(f"{OUT}/per_run.csv", index=False)
    rand, tl = sub(df, "main", "rand", ["exp1a"]), sub(df, "main", "t-learn", ["exp3"])
    new, seen = range(5, 10), range(5)
    L = ["# Results of the follow-up queue (generated by scripts/followup_results.py)", ""]

    # ---- item 1
    L += ["## Item 1. RAND and T-LEARN, main pool, seeds 0–9, on the fresh sets", "",
          "Pre-set rule: T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds (5–9), "
          "scored on the balanced companion set. Seeds 0–4 are listed separately: their old-set scores were "
          "already seen when the rule was set.", ""]
    L.append("**New seeds 5–9**")
    L.append("")
    r1 = cmp_rows(L, tl, [("RAND", rand)], list(METRICS), new, "T-LEARN", rules={("RAND", "cb_bal")})
    L.append("**Seeds 0–4 (already seen)**")
    L.append("")
    cmp_rows(L, tl, [("RAND", rand)], list(METRICS), seen, "T-LEARN")
    t1 = pd.concat([rand.assign(method="rand"), tl.assign(method="t-learn")]).reset_index()
    t1 = t1[["method", "seed"] + list(METRICS)].sort_values(["seed", "method"])
    t1.to_csv(f"{OUT}/item1_per_seed.csv", index=False)

    # ---- items 2, 4, 5
    verdicts = {"item1": r1[("RAND", "cb_bal")][3]}
    for item, m in ((2, "pretrain-t"), (4, "mix-t"), (5, "rand-short")):
        a = sub(df, "main", m, ["fu-main"])
        L += [f"## Item {item}. {NAMES[m]}, main pool, seeds 5–9", ""]
        if a.empty:
            L += ["No finished runs.", ""]
            continue
        L.append(f"Runs: {len(a)} (seeds {','.join(map(str, sorted(a.index)))}); charged overhead "
                 f"{a['overhead'].mean():.2%}; examples trained {a['examples'].mean():.0f} (RAND {rand.loc[list(new), 'examples'].mean():.0f}, "
                 f"T-LEARN {tl.loc[list(new), 'examples'].mean():.0f}); mean tokens per example {a['mean_tokens'].mean():.1f} "
                 f"(RAND {rand.loc[list(new), 'mean_tokens'].mean():.1f}, T-LEARN {tl.loc[list(new), 'mean_tokens'].mean():.1f}).")
        L.append("")
        rules = {("RAND", "main_fresh"), ("RAND", "cb_bal")} if item in (2, 4) else set()
        res = cmp_rows(L, a, [("RAND", rand), ("T-LEARN", tl)], list(METRICS), new, NAMES[m], rules=rules)
        if item in (2, 4):
            verdicts[f"item{item}_main"] = res[("RAND", "main_fresh")][3]
            verdicts[f"item{item}_cb"] = res[("RAND", "cb_bal")][3]
        if item == 4:
            ok, d = within(a, tl, "cb_bal", new)
            txt = ("not all seeds scored: nothing declared" if ok is None else
                   ("**within ±0.0005: T-LEARN's cluster-balanced gain is explained by its mix alone**" if ok else
                    f"not within ±0.0005 (mean difference {f(d.mean())}): its mix alone does not explain T-LEARN's gain"))
            verdicts["item4_mix"] = txt
            L += [f"Mix check (MIX-T − T-LEARN, cluster-balanced loss on the balanced set, mean of seeds 5–9): {txt}.", ""]
        if item == 5:
            ok1, d1 = within(a, tl, "main_fresh", new)
            ok2, d2 = within(a, tl, "cb_bal", new)
            if ok1 is None or ok2 is None:
                txt = "not all seeds scored: nothing declared"
            elif ok1 and ok2:
                txt = "**within ±0.0005 on both losses: T-LEARN's edge is explained by length**"
            else:
                txt = (f"not within ±0.0005 on both (main {f(d1.mean())}, cluster-balanced {f(d2.mean())}): "
                       "length alone does not explain T-LEARN's edge")
            verdicts["item5_length"] = txt
            L += [f"Length check (RAND-short − T-LEARN, mean of seeds 5–9, primary sets): {txt}.", ""]

    # ---- item 3
    man = json.load(open("data/pools/junk20/manifest.json"))
    kind = {int(c): k for c, k in man["cluster_ids"]["junk_kind"].items()}
    pt = sub(df, "junk20", "pretrain-t", ["fu-junk20"])
    jr, jt, ju = (sub(df, "junk20", m, ["junk20"]) for m in ("rand", "t-learn", "unif"))
    L += ["## Item 3. PRETRAIN-T on the junk20 pool, seeds 0–4", ""]
    if pt.empty:
        L += ["No finished runs.", ""]
    else:
        L += ["Pre-set rule: PRETRAIN-T beats RAND if its clean held-out loss (old held-out set, as in last night's "
              "junk test) is lower on all 5 seeds. T-LEARN and UNIF: comparison only.", ""]
        res = cmp_rows(L, pt, [("RAND", jr), ("T-LEARN", jt), ("UNIF", ju)], ["main_old", "cb_old"], range(5),
                       "PRETRAIN-T", rules={("RAND", "main_old")})
        verdicts["item3"] = res[("RAND", "main_old")][3]
        L += ["Secondary: the fresh sets.", ""]
        cmp_rows(L, pt, [("RAND", jr), ("T-LEARN", jt), ("UNIF", ju)], ["main_fresh", "cb_bal", "cb_nat"], range(5), "PRETRAIN-T")
        runs = [r for e in ("junk20", "fu-junk20") for r in finished_runs(e)
                if r["method"] in ("rand", "unif", "t-learn", "wc-count", "pretrain-t") and r["seed"] < 5]
        js = junk_shares(runs, kind)
        js.to_csv(f"{OUT}/item3_junk_shares.csv", index=False)
        g = js.groupby("method")[["junk", "noise", "mismatch"]].mean()
        n = js.groupby("method").size()
        L += ["Share of training on junk (pool: 10% random-token, 10% mismatched replies):", "",
              "| Method | Seeds | All junk | Random-token | Mismatched replies | Overhead |", "|---|---|---|---|---|---|"]
        ov = df[df["pool"] == "junk20"].groupby("method")["overhead"].mean()
        for m in ("rand", "unif", "wc-count", "t-learn", "pretrain-t"):
            if m in g.index:
                L.append(f"| {NAMES[m]} | {n[m]} | {g.loc[m, 'junk']:.1%} | {g.loc[m, 'noise']:.1%} | {g.loc[m, 'mismatch']:.1%} | {ov[m]:.1%} |")
        L.append("")

    # ---- item 6 (scores only; the equivalent-data analysis is scripts/followup_equiv_data.py)
    h = sub(df, "main", "rand-half", ["fu-half"])
    L += ["## Item 6. RAND at 0.5F, seeds 0–2 (scores; analysis B redone in equiv_data.md)", ""]
    if not h.empty:
        L += ["| Seed | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
        for s in sorted(h.index):
            L.append(f"| {s} | " + " | ".join(f"{h.loc[s, c]:.4f}" if not np.isnan(h.loc[s, c]) else "–" for c in METRICS)
                     + " |")
        L.append("")

    # ---- item 7
    other = df[(df["pool"] == "main") & ~df["exp"].isin(["fu-main", "fu-half"])
               & ~((df["exp"] == "exp1a") & (df["method"] == "rand"))]
    rows = []
    for (exp, m), d in other.groupby(["exp", "method"]):
        d = d.set_index("seed")
        rec = {"exp": exp, "method": m, "seeds": len(d)}
        for col in METRICS:
            s, dd = paired(d, rand, col, range(10))
            rec[f"{col}_gap"] = dd.mean() if len(dd) else np.nan
            rec[f"{col}_n"] = len(s)
            rec[f"{col}_k_lower"] = int((dd < 0).sum())
        rows.append(rec)
    t7 = pd.DataFrame(rows)
    t7.to_csv(f"{OUT}/item7_gaps.csv", index=False)
    sc = t7.dropna(subset=["main_fresh_gap"])
    L += ["## Item 7. Every saved main-pool adapter: gap to RAND (paired seeds), old vs fresh sets", "",
          f"{len(sc)} of {len(t7)} method groups scored on the fresh sets."]
    if len(sc) >= 3:
        rho_m = spearmanr(sc["main_old_gap"], sc["main_fresh_gap"])[0]
        rho_c = spearmanr(sc["cb_old_gap"], sc["cb_bal_gap"])[0]
        L.append(f"Rank agreement of the method gaps, old vs fresh (Spearman): main loss {rho_m:.2f}; "
                 f"cluster-balanced (old set vs balanced set) {rho_c:.2f}.")
    L += ["", "| Exp | Method | Seeds | Main, fresh | Main, old | Cluster-bal., balanced set | Cluster-bal., fresh natural | Cluster-bal., old |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in t7.sort_values(["exp", "method"]).iterrows():
        def c(col):
            return f"{f(r[col + '_gap'])} ({r[col + '_k_lower']}/{r[col + '_n']})" if r[col + "_n"] else "–"
        L.append(f"| {r.exp} | {r.method} | {r.seeds} | {c('main_fresh')} | {c('main_old')} | {c('cb_bal')} | {c('cb_nat')} | {c('cb_old')} |")
    L.append("")
    with open(f"{OUT}/results.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(f"{OUT}/verdicts.json", "w") as fh:
        json.dump(verdicts, fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
