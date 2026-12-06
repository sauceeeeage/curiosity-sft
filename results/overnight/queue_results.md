## Queue outcome (from `logs/overnight/status.json`)

| # | Run | Attempt | Start | End | Wall time (min) | Outcome | Run directory |
|---|---|---|---|---|---|---|---|
| 1 | junk20 T-LEARN s0 | 1 | 05:17 | 05:30 | 13.0 | ok | `runs/20261206_junk20_t-learn_s0` |
| 2 | junk20 T-LEARN s1 | 1 | 05:30 | 05:43 | 12.8 | ok | `runs/20261206_junk20_t-learn_s1` |
| 3 | junk20 T-LEARN s2 | 1 | 05:43 | 05:56 | 12.7 | ok | `runs/20261206_junk20_t-learn_s2` |
| 4 | junk20 RAND s3 | 1 | 05:56 | 06:09 | 13.4 | ok | `runs/20261206_junk20_rand_s3` |
| 5 | junk20 UNIF s3 | 1 | 06:09 | 06:23 | 13.5 | ok | `runs/20261206_junk20_unif_s3` |
| 6 | junk20 T-LEARN s3 | 1 | 06:23 | 06:36 | 12.9 | ok | `runs/20261206_junk20_t-learn_s3` |
| 7 | junk20 RAND s4 | 1 | 06:36 | 06:49 | 13.4 | ok | `runs/20261206_junk20_rand_s4` |
| 8 | junk20 UNIF s4 | 1 | 06:49 | 07:03 | 13.5 | ok | `runs/20261206_junk20_unif_s4` |
| 9 | junk20 T-LEARN s4 | 1 | 07:03 | 07:16 | 13.0 | ok | `runs/20261206_junk20_t-learn_s4` |
| 10 | main RAND s5 | 1 | 07:16 | 07:29 | 13.5 | ok | `runs/20261206_exp1a_rand_s5` |
| 11 | main T-LEARN s5 | 1 | 07:29 | 07:42 | 12.9 | ok | `runs/20261206_exp3_t-learn_s5` |
| 12 | main RAND s6 | 1 | 07:42 | 07:56 | 13.4 | ok | `runs/20261206_exp1a_rand_s6` |
| 13 | main T-LEARN s6 | 1 | 07:56 | 08:08 | 12.9 | ok | `runs/20261206_exp3_t-learn_s6` |
| 14 | main RAND s7 | 1 | 08:08 | 08:22 | 13.5 | ok | `runs/20261206_exp1a_rand_s7` |
| 15 | main T-LEARN s7 | 1 | 08:22 | 08:35 | 12.7 | ok | `runs/20261206_exp3_t-learn_s7` |
| 16 | main RAND s8 | 1 | 08:35 | 08:48 | 13.4 | ok | `runs/20261206_exp1a_rand_s8` |
| 17 | main T-LEARN s8 | 1 | 08:48 | 09:01 | 12.9 | ok | `runs/20261206_exp3_t-learn_s8` |
| 18 | main RAND s9 | 1 | 09:01 | 09:14 | 13.4 | ok | `runs/20261206_exp1a_rand_s9` |
| 19 | main T-LEARN s9 | 1 | 09:14 | 09:27 | 13.0 | ok | `runs/20261206_exp3_t-learn_s9` |
| 20 | junk20 WC-Count s3 | 1 | 09:27 | 09:41 | 13.3 | ok | `runs/20261206_junk20_wc-count_s3` |
| 21 | junk20 WC-Count s4 | 1 | 09:41 | 09:54 | 13.2 | ok | `runs/20261206_junk20_wc-count_s4` |

21 of 21 runs finished; GPU time used by the queue ≈ 4.61 h.

## Part 1. T-LEARN on the junk20 pool

Pre-set rule: T-LEARN beats RAND if its clean held-out loss is lower on all 5 seeds (0–4); the same rule against UNIF; with fewer than 5 paired seeds, report k/n and declare nothing.

| Comparison | Paired seeds | T-LEARN lower on | Mean difference (T-LEARN − ref) | Per seed | Reading |
|---|---|---|---|---|---|
| T-LEARN vs RAND | 0,1,2,3,4 | 5/5 | −0.0032 | −0.0032, −0.0041, −0.0028, −0.0033, −0.0026 | **T-LEARN beats RAND** |
| T-LEARN vs UNIF | 0,1,2,3,4 | 5/5 | −0.0017 | −0.0014, −0.0023, −0.0017, −0.0010, −0.0023 | **T-LEARN beats UNIF** |
| T-LEARN vs WC-Count | 0,1,2,3,4 | 5/5 | −0.0026 | −0.0029, −0.0025, −0.0030, −0.0019, −0.0028 | comparison only (no pre-set rule) |

Cluster-balanced loss (exploratory, no rule):

| Comparison | Paired seeds | T-LEARN lower on | Mean difference |
|---|---|---|---|
| T-LEARN vs RAND | 5 | 5/5 | −0.0078 |
| T-LEARN vs UNIF | 5 | 5/5 | −0.0045 |
| T-LEARN vs WC-Count | 5 | 5/5 | −0.0035 |

All junk20 methods (mean over the seeds listed; seeds 3–4 exist only for RAND, UNIF, T-LEARN and, if part 3 ran, WC-Count, so compare paired rows above rather than these means):

| Method | Seeds | Clean held-out loss (sd) | Cluster-bal. | Junk share of training | random-token | mismatched | Overhead |
|---|---|---|---|---|---|---|---|
| RAND | 0,1,2,3,4 | 0.8622 (0.0007) | 0.9422 | 19.8% | 9.8% | 10.0% | 0.0% |
| UNIF | 0,1,2,3,4 | 0.8608 (0.0004) | 0.9389 | 10.9% | 5.3% | 5.5% | 0.0% |
| WC-Count | 0,1,2,3,4 | 0.8616 (0.0004) | 0.9379 | 9.4% | 2.6% | 6.8% | 16.2% |
| T-LEARN | 0,1,2,3,4 | 0.8590 (0.0004) | 0.9344 | 7.1% | 3.1% | 4.0% | 5.3% |
| GOLD-ref | 0,1,2 | 0.8619 (0.0004) | 0.9410 | 11.9% | 2.7% | 9.2% | 10.8% |
| LP-rel | 0,1,2 | 0.8646 (0.0007) | 0.9427 | 9.2% | 4.2% | 5.0% | 10.8% |
| HIGH-LOSS | 0,1,2 | 0.8625 (0.0003) | 0.9401 | 16.0% | 10.5% | 5.6% | 10.8% |

Share of training on junk by eighth of the charged budget (mean over seeds; random-token / mismatched; the pool has 10% / 10%):

| Method | 1/8 | 2/8 | 3/8 | 4/8 | 5/8 | 6/8 | 7/8 | 8/8 |
|---|---|---|---|---|---|---|---|---|
| RAND | 10.2 / 9.8 | 10.4 / 10.1 | 9.6 / 10.3 | 9.1 / 10.4 | 9.7 / 9.6 | 9.4 / 9.7 | 10.2 / 10.0 | 9.9 / 9.9 |
| UNIF | 5.3 / 5.3 | 5.1 / 5.7 | 5.2 / 5.8 | 5.7 / 5.3 | 5.5 / 5.9 | 5.5 / 5.2 | 5.2 / 5.6 | 5.2 / 5.2 |
| WC-Count | 5.3 / 5.3 | 2.1 / 7.2 | 2.3 / 6.9 | 2.2 / 7.0 | 2.1 / 7.2 | 1.9 / 7.0 | 2.1 / 6.9 | 2.2 / 7.1 |
| T-LEARN | 5.3 / 5.3 | 2.1 / 7.2 | 3.4 / 3.8 | 3.0 / 3.3 | 3.0 / 3.1 | 2.4 / 2.9 | 2.7 / 3.4 | 2.7 / 3.4 |
| GOLD-ref | 5.4 / 5.4 | 2.3 / 6.7 | 2.3 / 8.5 | 2.0 / 9.1 | 2.2 / 11.3 | 2.4 / 10.7 | 2.7 / 11.1 | 2.1 / 11.0 |
| LP-rel | 5.4 / 5.4 | 9.1 / 3.4 | 4.4 / 4.5 | 3.0 / 4.4 | 2.7 / 5.1 | 3.0 / 6.0 | 3.2 / 6.5 | 2.4 / 4.8 |
| HIGH-LOSS | 5.4 / 5.4 | 10.9 / 5.6 | 10.8 / 5.7 | 11.7 / 5.0 | 11.3 / 6.3 | 11.2 / 5.9 | 11.8 / 5.3 | 11.2 / 5.2 |

**Diagnostic (post hoc): how the mismatched-reply clusters were scored.** Rank among the active clusters (0 = lowest score, 1 = highest), mean over seeds and the two clusters:

| Method | Round 1 | Rounds 2–7: measured | Rounds 2–7: predicted (T-LEARN) | Re-measured in rounds 2–7 |
|---|---|---|---|---|
| WC-Count (5 seeds) | 0.72 | 0.73 (range 0.64–0.86) | – | 60 of 60 cluster-rounds |
| T-LEARN (5 seeds) | 0.72 | 0.59 (range 0.42–0.75) | 0.21 (range 0.00–0.47) | 5 of 60 cluster-rounds |

Figure: `figures/appendix/overnight_junk_share.pdf`.

## Part 2. Main pool, RAND and T-LEARN seeds 5–9 (secondary scores only)

Pre-set rule (for tomorrow's fresh test set): T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds; the main loss is reported too. **The numbers below are on the old held-out set, are secondary, and no conclusion is drawn from them.**

| Seed | RAND main loss | T-LEARN main loss | RAND cluster-bal. | T-LEARN cluster-bal. | Adapters kept |
|---|---|---|---|---|---|
| 5 | 0.8572 | 0.8574 | 0.9350 | 0.9323 | yes / yes |
| 6 | 0.8570 | 0.8583 | 0.9346 | 0.9334 | yes / yes |
| 7 | 0.8575 | 0.8572 | 0.9367 | 0.9318 | yes / yes |
| 8 | 0.8573 | 0.8575 | 0.9358 | 0.9325 | yes / yes |
| 9 | 0.8572 | 0.8570 | 0.9362 | 0.9320 | yes / yes |

Complete pairs: 5 (5, 6, 7, 8, 9). Adapters: `runs/<dir>/final/` (listed in `results/overnight/confirm_s5_9_secondary.csv`).
