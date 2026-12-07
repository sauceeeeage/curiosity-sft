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
WC. WC-ONCE (added later, post hoc; main pool, seeds 0-4): WC-Count measured only at round 1. Compared
   with WC-Count, T-LEARN and RAND (same seeds) on both losses, on the old held-out set and the fresh
   sets (k/n). Pre-set reading (fixed before any WC-ONCE score): if the mean paired difference WC-ONCE
   minus WC-Count over seeds 0-4 lies within +-0.0005 on both losses, on the primary sets (main: fresh
   natural-mix; cluster-balanced: balanced set), report that measuring once chooses as well as measuring
   every round. The same check on the old held-out set is reported alongside.
SN. SHORT-N (post hoc, seeds 5-9): RAND-short's sampler stopped at RAND's example count on the same seed.
   Readings fixed before its runs, on the main loss (fresh natural-mix set), gap = SHORT-N minus RAND:
   mean < -0.0005 and lower on >= 4/5 seeds: short examples are worth more each; mean > +0.0005 and higher
   on >= 4/5: long examples are worth more each, and RAND-short wins only by fitting more in; otherwise:
   the number of examples is what counts. The topic-balanced (balanced set) loss is reported too.
RS. RAND-STEPS (post hoc, seeds 5-9): RAND at F with the batch size set so its step count matches
   RAND-short's on the same seed. Reading fixed before its runs: if within +-0.0005 of RAND-short on the
   main loss (fresh natural-mix set, mean paired difference), RAND-short's gain is explained by more
   optimizer steps.
1R. Item 1's 20 adapters on the rebuilt fresh sets (robustness check, after the outage). Fixed before any
   rebuild score was seen: the original sets stay primary; item 1's rule is applied to the rebuild too, and
   if its verdict differs from the primary one, both are reported and the result is called fragile.
C. RAND-short on junk20 (post hoc, seeds 0-4), clean held-out loss (the junk test's metric). Readings fixed
   before its runs, d = T-LEARN minus RAND-short (same seed): T-LEARN lower on >= 4/5 seeds and mean d <
   -0.0005: T-LEARN's junk win goes beyond length; |mean d| <= 0.0005: T-LEARN's junk win is matched by length;
   mean d > +0.0005: length alone does better than T-LEARN. Also RAND-short vs RAND and UNIF, and its training
   share per junk type.
3., 4. Cancelled for scope (the user's decision, Dec 6 ~20:15): PRETRAIN-T on junk20 and MIX-T. Listed
   only; no analysis, no verdict.
5. RAND-short (main, seeds 5-9): if it is within +-0.0005 of T-LEARN on both losses, T-LEARN's edge is
   reported as explained by length.
   "Within +-0.0005" is read as: the mean over seeds 5-9 of the paired difference (method minus
   T-LEARN, same seed) on the primary set lies in [-0.0005, +0.0005] (fixed before scoring).
With fewer than 5 paired seeds a rule reports k/n and declares nothing.
7. Cancelled for scope (scoring the other saved adapters).

Outputs: results/followups/per_run.csv, results.md (+ item tables as CSV)
Usage: uv run python scripts/followup_results.py
"""

import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import _jsonl, cluster_ids, finished_runs

OUT = "results/followups"
SCORES = f"{OUT}/scores"
WITHIN = 0.0005
NAMES = {"rand": "RAND", "t-learn": "T-LEARN", "pretrain-t": "PRETRAIN-T", "mix-t": "MIX-T", "wc-once": "WC-ONCE",
         "rand-short": "RAND-short", "unif": "UNIF", "wc-count": "WC-Count", "rand-half": "RAND at 0.5F"}
METRICS = {"main_fresh": "main loss, fresh natural-mix set (primary)",
           "main_old": "main loss, old held-out set",
           "cb_bal": "cluster-balanced loss, balanced set (primary)",
           "cb_nat": "cluster-balanced loss, fresh natural-mix set",
           "cb_old": "cluster-balanced loss, old held-out set"}
METRICS_RB = {"cb_bal_rb": "cluster-balanced loss, REBUILT balanced set", "main_fresh_rb": "main loss, REBUILT natural-mix set",
              "cb_nat_rb": "cluster-balanced loss, REBUILT natural-mix set"}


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
           "steps": s["steps"], "train_frac_F": s["compute"]["flops"]["train"] / s["budget_flops"],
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
            "fu-shortn": "short-n", "fu-steps": "rand-steps",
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
            L.append(f"| {name_a} − {ref_name} | {METRICS.get(col) or METRICS_RB[col]} | {','.join(map(str, s)) or '–'} | {k}/{len(s)} | "
                     f"{f(d.mean()) if len(d) else '–'} | {', '.join(f(v) for v in d)} | {reading} |")
    L.append("")
    return out


def within(a, b, col, seeds):
    s, d = paired(a, b, col, seeds)
    if len(s) < len(list(seeds)):
        return None, d
    return abs(d.mean()) <= WITHIN, d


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
    for item, m in ((2, "pretrain-t"), (5, "rand-short")):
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
        rules = {("RAND", "main_fresh"), ("RAND", "cb_bal")} if item == 2 else set()
        res = cmp_rows(L, a, [("RAND", rand), ("T-LEARN", tl)], list(METRICS), new, NAMES[m], rules=rules)
        if item == 2:
            verdicts[f"item{item}_main"] = res[("RAND", "main_fresh")][3]
            verdicts[f"item{item}_cb"] = res[("RAND", "cb_bal")][3]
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

    # ---- WC-ONCE (post hoc)
    wo = sub(df, "main", "wc-once", ["fu-main"])
    wcc = sub(df, "main", "wc-count", ["exp1a"])
    L += ["## WC-ONCE (post hoc): WC-Count measured only at round 1, main pool, seeds 0–4", ""]
    if wo.empty:
        L += ["No finished runs.", ""]
    else:
        L.append(f"Runs: {len(wo)} (seeds {','.join(map(str, sorted(wo.index)))}); charged overhead {wo['overhead'].mean():.2%} "
                 f"(WC-Count {wcc.loc[list(seen), 'overhead'].mean():.2%}, T-LEARN {tl.loc[list(seen), 'overhead'].mean():.2%}); "
                 f"examples trained {wo['examples'].mean():.0f} (WC-Count {wcc.loc[list(seen), 'examples'].mean():.0f}, "
                 f"T-LEARN {tl.loc[list(seen), 'examples'].mean():.0f}, RAND {rand.loc[list(seen), 'examples'].mean():.0f}); "
                 f"mean tokens per example {wo['mean_tokens'].mean():.1f}.")
        L.append("")
        cmp_rows(L, wo, [("WC-Count", wcc), ("T-LEARN", tl), ("RAND", rand)], list(METRICS), seen, "WC-ONCE")
        reads = {}
        for label, cols in (("primary sets", ("main_fresh", "cb_bal")), ("old held-out set", ("main_old", "cb_old"))):
            r1, d1 = within(wo, wcc, cols[0], seen)
            r2, d2 = within(wo, wcc, cols[1], seen)
            if r1 is None or r2 is None:
                reads[label] = "not all seeds scored: nothing declared"
            elif r1 and r2:
                reads[label] = (f"**within ±0.0005 on both losses (main {f(d1.mean())}, cluster-balanced {f(d2.mean())}): "
                                "measuring once chooses as well as measuring every round**")
            else:
                reads[label] = (f"not within ±0.0005 on both losses (main {f(d1.mean())}, cluster-balanced {f(d2.mean())})")
        verdicts["wc_once_primary"] = reads["primary sets"]
        verdicts["wc_once_old"] = reads["old held-out set"]
        L += [f"Pre-set reading (WC-ONCE − WC-Count, mean of seeds 0–4), primary sets: {reads['primary sets']}. "
              f"Old held-out set: {reads['old held-out set']}.", ""]

    # ---- item 1R: the rebuilt fresh sets
    def rebuild(exp, m):
        out = {}
        for sd in range(10):
            pth = f"{OUT}/scores_rebuild/{exp}_{m}_s{sd}.json"
            if os.path.exists(pth):
                with open(pth) as fh:
                    st = json.load(fh)["sets"]
                out[sd] = {"main_fresh_rb": st["fresh_natural"]["loss"], "cb_bal_rb": st["fresh_balanced"]["macro"],
                           "cb_nat_rb": st["fresh_natural"]["macro"]}
        return pd.DataFrame(out).T

    rr, rt = rebuild("exp1a", "rand"), rebuild("exp3", "t-learn")
    L += ["## Item 1R. RAND and T-LEARN on the rebuilt fresh sets (robustness check)", ""]
    if rr.empty or rt.empty:
        L += ["No scores yet.", ""]
    else:
        L.append("Item 1's rule applied to the rebuild (T-LEARN lower than RAND on the cluster-balanced loss, balanced set, "
                 "on all 5 new seeds). The original sets stay primary.")
        L.append("")
        r1r = cmp_rows(L, rt, [("RAND", rr)], ["cb_bal_rb", "main_fresh_rb", "cb_nat_rb"], new, "T-LEARN",
                       rules={("RAND", "cb_bal_rb")})
        v_re, v_pr = r1r[("RAND", "cb_bal_rb")][3], verdicts["item1"]
        same = ("beats" in v_re) == ("beats" in v_pr) and "nothing declared" not in v_re
        txt = (f"same verdict as on the original sets ({v_pr.strip('*')})" if same else
               (f"only part of the rebuild is scored: nothing declared ({v_re})" if "nothing declared" in v_re else
                f"**the verdict differs: original sets {v_pr.strip('*')}, rebuild {v_re.strip('*')}; the result is fragile**"))
        verdicts["item1_rebuild"] = txt
        L += [f"Robustness: {txt}.", ""]
        cmp_rows(L, rt, [("RAND", rr)], ["cb_bal_rb", "main_fresh_rb"], seen, "T-LEARN")

    # ---- SHORT-N and RAND-STEPS (post hoc)
    sn, rs = sub(df, "main", "short-n", ["fu-shortn"]), sub(df, "main", "rand-steps", ["fu-steps"])
    rsh = sub(df, "main", "rand-short", ["fu-main"])
    L += ["## SHORT-N (post hoc): RAND-short stopped at RAND's example count, seeds 5–9", ""]
    if sn.empty:
        L += ["No finished runs.", ""]
    else:
        L.append(f"Runs: {len(sn)}; examples trained {sn['examples'].mean():.0f} (RAND {rand.loc[list(new), 'examples'].mean():.0f}); "
                 f"mean tokens per example {sn['mean_tokens'].mean():.1f}.")
        L.append("")
        cmp_rows(L, sn, [("RAND", rand), ("RAND-short", rsh)], list(METRICS), new, "SHORT-N")
        s_, d = paired(sn, rand, "main_fresh", new)
        if len(s_) < 5:
            txt = f"only {len(s_)}/5 seeds scored: nothing declared"
        elif d.mean() < -0.0005 and (d < 0).sum() >= 4:
            txt = f"**short examples are worth more each** (mean {f(d.mean())}, lower on {int((d < 0).sum())}/5)"
        elif d.mean() > 0.0005 and (d > 0).sum() >= 4:
            txt = (f"**long examples are worth more each, and RAND-short wins only by fitting more in** "
                   f"(mean {f(d.mean())}, higher on {int((d > 0).sum())}/5)")
        else:
            txt = f"**the number of examples is what counts** (mean {f(d.mean())}, lower on {int((d < 0).sum())}/5)"
        verdicts["short_n"] = txt
        L += [f"Pre-set reading (main loss, fresh natural-mix set, SHORT-N − RAND): {txt}.", ""]
    L += ["## RAND-STEPS (post hoc): RAND at F with RAND-short's step count, seeds 5–9", ""]
    if rs.empty:
        L += ["No finished runs.", ""]
    else:
        L.append(f"Runs: {len(rs)}; steps {rs['steps'].mean():.1f} (RAND-short {rsh['steps'].mean():.1f}, RAND "
                 f"{rand.loc[list(new), 'steps'].mean():.1f}); examples trained {rs['examples'].mean():.0f}.")
        L.append("")
        cmp_rows(L, rs, [("RAND-short", rsh), ("RAND", rand)], list(METRICS), new, "RAND-STEPS")
        ok, d = within(rs, rsh, "main_fresh", new)
        txt = ("not all seeds scored: nothing declared" if ok is None else
               (f"**within ±0.0005 of RAND-short (mean {f(d.mean())}): RAND-short's gain is explained by more optimizer steps**"
                if ok else f"not within ±0.0005 of RAND-short (mean {f(d.mean())}): more optimizer steps do not explain RAND-short's gain"))
        verdicts["rand_steps"] = txt
        L += [f"Pre-set reading (main loss, fresh natural-mix set, RAND-STEPS − RAND-short): {txt}.", ""]

    # ---- item C: RAND-short on junk20
    jrs = sub(df, "junk20", "rand-short", ["fu-junk20"])
    jr, jt, ju = (sub(df, "junk20", m_, ["junk20"]) for m_ in ("rand", "t-learn", "unif"))
    L += ["## Item C (post hoc). RAND-short on the junk20 pool, seeds 0–4 (clean held-out loss)", ""]
    if jrs.empty:
        L += ["No finished runs.", ""]
    else:
        cmp_rows(L, jt, [("RAND-short", jrs)], ["main_old", "cb_old"], range(5), "T-LEARN")
        s_, d = paired(jt, jrs, "main_old", range(5))
        if len(s_) < 5:
            txt = f"only {len(s_)}/5 seeds: nothing declared"
        elif (d < 0).sum() >= 4 and d.mean() < -0.0005:
            txt = f"**T-LEARN's junk win goes beyond length** (mean {f(d.mean())}, T-LEARN lower on {int((d < 0).sum())}/5)"
        elif abs(d.mean()) <= 0.0005:
            txt = f"**T-LEARN's junk win is matched by length** (mean {f(d.mean())})"
        elif d.mean() > 0.0005:
            txt = f"**length alone does better than T-LEARN** (mean {f(d.mean())}, RAND-short lower on {int((d > 0).sum())}/5)"
        else:
            txt = (f"none of the pre-set readings applies (mean {f(d.mean())}, T-LEARN lower on {int((d < 0).sum())}/5: "
                   "more than 0.0005 lower on average but on fewer than 4 seeds)")
        verdicts["item_c"] = txt
        L += [f"Pre-set reading (T-LEARN − RAND-short, clean held-out loss): {txt}.", ""]
        cmp_rows(L, jrs, [("RAND", jr), ("UNIF", ju)], ["main_old", "cb_old"], range(5), "RAND-short")
        man = json.load(open("data/pools/junk20/manifest.json"))
        kind = {int(c): k for c, k in man["cluster_ids"]["junk_kind"].items()}
        from curiosity.analysis.load import selection

        rows_ = []
        for e, m_ in (("fu-junk20", "rand-short"), ("junk20", "rand"), ("junk20", "unif"), ("junk20", "t-learn")):
            for r in finished_runs(e):
                if r["method"] == m_ and r["seed"] < 5:
                    cl = selection(r)["cluster"].to_numpy()
                    rows_.append({"method": m_, "noise": float(np.isin(cl, [c for c, k in kind.items() if k == "noise"]).mean()),
                                  "mismatch": float(np.isin(cl, [c for c, k in kind.items() if k == "mismatch"]).mean()),
                                  "tokens": r["summary"]["compute"]["tokens"]["train"] / r["summary"]["examples_trained"]})
        js = pd.DataFrame(rows_).groupby("method").mean()
        L += ["Training share per junk type (pool: 10% random-token, 10% mismatched replies) and mean trained length:", "",
              "| Method | Random-token | Mismatched replies | Tokens per example |", "|---|---|---|---|"]
        for m_ in ("rand", "unif", "t-learn", "rand-short"):
            if m_ in js.index:
                L.append(f"| {NAMES[m_]} | {js.loc[m_, 'noise']:.1%} | {js.loc[m_, 'mismatch']:.1%} | {js.loc[m_, 'tokens']:.1f} |")
        L.append("")

    # ---- items 3, 4 and 7: cancelled for scope (the user's decision, Dec 6 ~20:15; see the report)
    L += ["## Items 3, 4 and 7: cancelled for scope", "",
          "Cancelled by the user's scope decision at about 20:15 on Dec 6: PRETRAIN-T and MIX-T depend on logs or "
          "mixes from earlier runs on the same pool, so even a win would not generalize. No analysis and no verdict.",
          "- Item 3 (PRETRAIN-T, junk20): 3 of 5 runs finished (seeds 0-2); seed 3 was stopped 19 s in; seed 4 never started.",
          "- Item 4 (MIX-T): no run started; the code and the mix file are kept, unused.",
          "- Item 7 (scoring the other saved adapters): not started.", ""]

    # ---- item 6 (scores only; the equivalent-data analysis is scripts/followup_equiv_data.py)
    h = sub(df, "main", "rand-half", ["fu-half"])
    L += ["## Item 6. RAND at 0.5F, seeds 0–2 (scores; analysis B redone in equiv_data.md)", ""]
    if not h.empty:
        L += ["| Seed | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
        for s in sorted(h.index):
            L.append(f"| {s} | " + " | ".join(f"{h.loc[s, c]:.4f}" if not np.isnan(h.loc[s, c]) else "–" for c in METRICS)
                     + " |")
        L.append("")

    with open(f"{OUT}/results.md", "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(f"{OUT}/verdicts.json", "w") as fh:
        json.dump(verdicts, fh, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
