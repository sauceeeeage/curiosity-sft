## D. Cluster exhaustion

Checked 122 finished runs in 22 experiments (exp1a, exp1b, exp3, full, junk20, m5-full, m5-natwarm, mvp, mvp-diag, secondary, tau-sens0.25, tau-sens1.0, tune-full-lr1e-5, tune-full-lr2e-5, tune-full-lr4e-5, tune-lr1e-4, tune-lr2e-4, tune-lr4e-4, tune-lr5e-5, tune-tau0.25, tune-tau0.5, tune-tau1.0); Exp 2 replays repeat their source's examples and are left out; main-pool seeds 5–9 (tonight's confirmation pairs) are left out. Runs that trained an example twice: 0.

| Experiment | Method | Cluster | Size | Seeds where it ran out (of all) | Point in the budget (frac. of F): earliest, mean |
|---|---|---|---|---|---|
| mvp-diag | lp-rel | REPEAT | 200 | 0 (of 1) | 0.50, 0.50 |
| mvp-diag | lp-rel | NOISE | 200 | 0 (of 1) | 0.99, 0.99 |
| tau-sens0.25 | wc-count | real 7 | 875 | 0,1 (of 2) | 0.93, 0.94 |

No cluster ran out in: exp1a/gold-ref, exp1a/high-loss, exp1a/lp-abs, exp1a/lp-rel, exp1a/mid-ppl, exp1a/rand, exp1a/static-e2h, exp1a/unif, exp1a/wc-adam, exp1a/wc-count, exp1b/gold-solve, exp1b/lp-solve, exp3/t-excess, exp3/t-learn, exp3/t-llm, exp3/t-llm-blind, exp3/t-llm-shuffled, junk20/gold-ref, junk20/high-loss, junk20/lp-rel, junk20/rand, junk20/t-learn, junk20/unif, junk20/wc-count, m5-full/lp-rel, m5-full/rand, m5-full/wc-count, m5-natwarm/wc-count, mvp/high-loss, mvp/lp-rel, mvp/rand, secondary/wc-count, tau-sens1.0/wc-count, tune-full-lr1e-5/rand, tune-full-lr2e-5/rand, tune-full-lr4e-5/rand, tune-lr1e-4/rand, tune-lr2e-4/rand, tune-lr4e-4/rand, tune-lr5e-5/rand, tune-tau0.25/lp-rel, tune-tau0.5/lp-rel, tune-tau1.0/lp-rel.

FULL (5× data, the whole pool): 34 clusters used up, the first at 1.00 of its budget (expected: it trains on every example).
