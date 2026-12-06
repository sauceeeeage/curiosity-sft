# Could the sandbox timeout have rejected correct code? (CPU, read-only)

**KodCode held-out pass-rate eval.** 222 timed-out item results across the runs (16 distinct problems); 220 with the reply found and re-run 3 times at 10 s. Pass on at least one re-run: 0; on all three: 0. Re-run statuses: {'timeout': 660}.

**Exp 1b solve-rate checks (code).** 2253 failed code replies re-run once at 10 s. Statuses now: {'fail': 1526, 'error': 726, 'timeout': 1}. Pass now: 0. Slowest re-run: 10.1 s; re-runs over 5 s: 1.

**Follow-up at a 60-s limit** (`results/followups/sandbox_timeouts_eval_60s.csv`; up to 3 timed-out replies per problem, 32 replies covering 14 problems): 30 still time out, and 2 finish in 11.4 s and 20 s but fail their tests. None passes. The 2 timed-out items whose replies weren't found are from MVP runs (Dec 2, `20261202_mvp_high-loss_s0`, `20261202_mvp_lp-rel_s0`), which kept no generations file; they are not in any main comparison.
