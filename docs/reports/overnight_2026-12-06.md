# Overnight, Dec 6 2026: follow-ups after Exp 3

Everything here is a follow-up after Exp 3 and exploratory. The "Queue (written at launch)" section
was written at 05:18, before the first run finished; the rest was added when the night's work was
done. Numbers come from `results/overnight/` (scripts listed at the end); the full generated tables
are in the appendix of this report.

## Summary

- **Finished:** all 21 GPU runs, 05:17:55–09:54:30 (≈ 4.6 GPU-h; no crash, no retry, no timeout):
  part 1 (T-LEARN on junk20, seeds 0–4, plus RAND and UNIF seeds 3–4), part 2 (5 complete RAND/T-LEARN
  pairs on the main pool, seeds 5–9, all 10 final adapters kept) and part 3 (WC-Count on junk20, seeds
  3–4). All five CPU analyses (E, A, D, C, B) ran, niced and thread-limited, while the queue ran.
- **Skipped or failed:** nothing in the plan. Not done because they would need a GPU evaluation or a
  new run (listed under "For tomorrow"): the fresh-test-set scores of the seed 5–9 adapters, a RAND
  run at 0.5×F, the chosen T-LEARN variant, and cleaner mid-run or small-cluster measurements.
- **Junk test, pre-set rule:** **T-LEARN beats RAND** (clean held-out loss lower on 5/5 seeds, mean
  −0.0032) **and beats UNIF** (5/5, −0.0017). It is also lower than WC-Count on 5/5 seeds (−0.0026; no
  rule). It recovers about two thirds of what the junk costs RAND (0.0049). **Caveat, from a post-hoc
  look at its logs:** the gain comes from a prediction error, not from spotting junk. WC-Count itself
  rates the mismatched-reply clusters highly (mean rank 0.73 of 1). T-LEARN measured them in round 1,
  then predicted them low (rank 0.21) and re-measured them in only 5 of 60 cluster-rounds, so it
  trained on them less (4.0% of training vs WC-Count's 6.8%).
- **Ablation, pre-set choice rule:** the candidate is the **pretrained teacher**. It is a ridge
  regression fitted on the other seeds' WC-Count logs, using only inputs that cost nothing to get:
  topic, budget used and examples left. It measures nothing. Its rank correlation with the true
  WC-Count is 0.933, against full T-LEARN's 0.885, at 0% of F for measuring instead of 4.75%. It was
  named, not run. Along the way: WC-Count's ranking of clusters barely changes during training (the
  round-1 scores alone reach 0.956), and the topic summary is the input T-LEARN depends on most.
- **Main-pool pairs, seeds 5–9:** only the old held-out scores are listed, labeled secondary; no
  conclusion is drawn (the primary score comes from tomorrow's fresh test set).
- **GPU free, confirmed at 09:54:**
  - the queue logged no python or vllm process on the GPU after its last run, and exited;
  - the tmux session closed;
  - `nvidia-smi` lists only desktop apps (KWin, VS Code, Discord; 2.5 GB);
  - nothing of ours is running.

## Queue (written at launch)

Launched **05:17:55** in tmux session `overnight` (`scripts/overnight_queue.sh` →
`scripts/overnight_queue.py`). Queue process **PID 81563** (also in `logs/overnight/queue.pid`).
One GPU job at a time. Before the launch: `pytest` 142 passed, 24 skipped (the GPU tests skip by
default; no existing method's code changed tonight); a 2-minute fast-dev run of T-LEARN on junk20
passed (round 2 probed 10 of 37 clusters, as designed).

**How to stop everything**

- After the current run: `touch logs/overnight/STOP` (checked before every run).
- At once: `kill $(cat logs/overnight/queue.pid)`. The queue terminates the current run's whole
  process group (SIGTERM, then SIGKILL after 30 s), marks that run incomplete and exits.
- Check: `nvidia-smi` should then list no python or vllm process; `tmux ls` shows whether the
  session is still open (it closes when the queue exits).
- Progress: `logs/overnight/queue.log` (events), `logs/overnight/status.json` (one record per run),
  each run's own log in `logs/<exp>/<method>_s<seed>.log`.

**Expected schedule** (expected duration = longest measured wall time of the same kind of run in
the queue logs, plus 15%; times assume the 05:18 start; the queue re-checks the clock before
every run):

| # | Part | Run | Expected (min) | Start | Finish |
|---|---|---|---|---|---|
| 1 | 1 | junk20 T-LEARN s0 | 15.1 | 05:18 | 05:33 |
| 2 | 1 | junk20 T-LEARN s1 | 15.1 | 05:33 | 05:48 |
| 3 | 1 | junk20 T-LEARN s2 | 15.1 | 05:48 | 06:03 |
| 4 | 1 | junk20 RAND s3 | 15.8 | 06:03 | 06:19 |
| 5 | 1 | junk20 UNIF s3 | 15.4 | 06:19 | 06:34 |
| 6 | 1 | junk20 T-LEARN s3 | 15.1 | 06:34 | 06:49 |
| 7 | 1 | junk20 RAND s4 | 15.8 | 06:49 | 07:05 |
| 8 | 1 | junk20 UNIF s4 | 15.4 | 07:05 | 07:20 |
| 9 | 1 | junk20 T-LEARN s4 | 15.1 | 07:20 | 07:35 |
| 10 | 2 | main RAND s5 (`exp1a`) | 15.5 | 07:35 | 07:51 |
| 11 | 2 | main T-LEARN s5 (`exp3`) | 15.1 | 07:51 | 08:06 |
| 12 | 2 | main RAND s6 | 15.5 | 08:06 | 08:22 |
| 13 | 2 | main T-LEARN s6 | 15.1 | 08:22 | 08:37 |
| 14 | 2 | main RAND s7 | 15.5 | 08:37 | 08:52 |
| 15 | 2 | main T-LEARN s7 | 15.1 | 08:52 | 09:07 |
| 16 | 2 | main RAND s8 | 15.5 | 09:07 | 09:23 |
| 17 | 2 | main T-LEARN s8 | 15.1 | 09:23 | 09:38 |
| 18 | 2 | main RAND s9 | 15.5 | 09:38 | 09:53 |
| 19 | 2 | main T-LEARN s9 | 15.1 | 09:53 | 10:08 |
| 20 | 3 | junk20 WC-Count s3 | 15.1 | 10:08 | 10:24 |
| 21 | 3 | junk20 WC-Count s4 | 15.1 | 10:24 | 10:39 |

Measured wall times used (s, from `logs/junk_queue.log`, `logs/m3_queue.log`, `logs/m7_queue.log`,
`logs/exp3_tlearn_s34.log`): junk20 RAND 822 (max of 822, 798, 796), UNIF 801, WC-Count 787; main
RAND 807; T-LEARN 790 (main pool, 5 runs; no junk20 T-LEARN existed, and junk20 and main-pool runs of
the same method take the same time). Tonight's own finished runs raise an estimate if they take
longer.

**Clock rules.** A run starts only if its expected finish is before 11:45; the first run that fails
this is skipped with everything after it. In part 2 the check covers the whole pair before its RAND
run starts, so a cutoff leaves only complete pairs (and if a pair's RAND run is incomplete, its
T-LEARN run is skipped). Each run has a hard timeout of min(2 × its measured time, time left until
11:50), so nothing of ours can run past about 11:51. A killed or crashed run is marked incomplete,
its directory is moved to `runs/_failed/` (so no analysis reads it), and a crash is retried once from
scratch if the clock allows.

**Prep needed for part 1 (noted as a deviation).** T-LEARN had never run on junk20, and its
features need a per-cluster topic summary (`cluster_features.npz`), which junk20 lacked. Built on
CPU by `scripts/overnight_junk_features.py` with the same rule as the main pool's one-time script:
the 32 real clusters use their k-means centroids (identical to main's), and every planted cluster
(NOISE, REPEAT, the second random-token cluster, both mismatched-reply clusters) uses the mean bge
embedding of its prompts; PCA to 32 dimensions over the 37 rows. The config
`configs/junk20/t-learn.yaml` comes from `scripts/make_exp_configs.py` with the junk20 settings: it
differs from the junk20 RAND config only in `method` and the Exp 3 teacher block, which is identical
to `configs/exp3/t-learn.yaml`'s. T-LEARN's code is unchanged.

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


## Part 1. T-LEARN on the junk20 pool (pre-set rule)

Clean held-out loss (the 2,000-example held-out set, shared with the main pool), T-LEARN minus the
reference, same seed:

| Comparison | Seeds | T-LEARN lower on | Mean difference | Reading |
|---|---|---|---|---|
| vs RAND | 0–4 | 5/5 | −0.0032 (per seed −0.0026 to −0.0041) | **beats RAND** |
| vs UNIF | 0–4 | 5/5 | −0.0017 (−0.0010 to −0.0023) | **beats UNIF** |
| vs WC-Count | 0–4 | 5/5 | −0.0026 (−0.0019 to −0.0030) | comparison only |

The cluster-balanced loss (exploratory) agrees: −0.0078 vs RAND, −0.0045 vs UNIF, −0.0035 vs WC-Count,
5/5 each. For scale: the junk costs RAND 0.0049 (junk20 0.8622 vs main pool 0.8573, seeds 0–4).

**Junk share over the budget, by type** (share of trained examples; the pool has 10% random-token and
10% mismatched-reply junk):

| Method | All junk | Random-token | Mismatched replies | Over the budget |
|---|---|---|---|---|
| RAND | 19.8% | 9.8% | 10.0% | flat |
| UNIF | 10.9% | 5.3% | 5.5% | flat |
| WC-Count (5 seeds) | 9.4% | 2.6% | 6.8% | random-token about 2% and mismatched about 7% from the 2nd eighth on |
| **T-LEARN** | **7.1%** | 3.1% | 4.0% | like WC-Count in the 2nd eighth (2.1% / 7.2%), then mismatched falls to 2.9–3.8% for the rest |

Per-eighth table and figure (`figures/appendix/overnight_junk_share.pdf`) in the appendix. The first
eighth is the shared uniform warmup (5.3–5.4% per type for every score-based method).

**Why T-LEARN avoids the mismatched replies (post-hoc diagnostic, logged scores).** It doesn't
detect them; its teacher gets them wrong in a direction that happens to help:

| | Round 1 (measured) | Rounds 2–7 when measured | Rounds 2–7 when predicted | Measured in rounds 2–7 |
|---|---|---|---|---|
| WC-Count: rank of the 2 mismatched clusters | 0.72 | 0.73 (0.64–0.86) | – | 60 of 60 |
| T-LEARN: rank of the same clusters | 0.72 | 0.59 (0.42–0.75) | **0.21** (0.00–0.47) | **5 of 60** |

(Rank among the active clusters' selection scores, 0 = lowest, 1 = highest; mean over seeds and the
two clusters.) WC-Count keeps rating the mismatched-reply clusters in its top third, which is the
junk test's original finding. T-LEARN's teacher predicts them low, and because it re-measures mainly
its top predictions, it rarely checks them. When it does, they score high again. The same kind of
error could just as well have hit useful clusters, so this result says "T-LEARN's teacher
under-predicts these clusters", not "T-LEARN filters junk". T-LEARN also has a lower overhead than
WC-Count on this pool (5.3% vs 16.2% of the budget; junk20 has 37 clusters to measure), which is a
second, separate source of its edge over WC-Count.

Caveat specific to junk20: T-LEARN's topic input for the 5 planted clusters is the mean embedding of
their prompts, built tonight (see the launch section). For the mismatched-reply clusters those are
ordinary-looking prompts, so the topic summary carries no "junk" signal.

## Part 2. Main pool, RAND and T-LEARN seeds 5–9 (secondary scores only)

All 5 pairs finished, and all 10 final adapters are kept in `runs/<dir>/final/` (185 MB each; listed
in `results/overnight/confirm_s5_9_secondary.csv`). Pre-set rule for tomorrow: T-LEARN beats RAND on
the cluster-balanced loss if lower on all 5 new seeds, scored on the fresh test set; the main loss is
reported too. **The table below uses the old held-out set; it is secondary, and no conclusion is
drawn from it.**

| Seed | RAND main loss | T-LEARN main loss | RAND cluster-bal. | T-LEARN cluster-bal. | Adapters kept |
|---|---|---|---|---|---|
| 5 | 0.8572 | 0.8574 | 0.9350 | 0.9323 | yes / yes |
| 6 | 0.8570 | 0.8583 | 0.9346 | 0.9334 | yes / yes |
| 7 | 0.8575 | 0.8572 | 0.9367 | 0.9318 | yes / yes |
| 8 | 0.8573 | 0.8575 | 0.9358 | 0.9325 | yes / yes |
| 9 | 0.8572 | 0.8570 | 0.9362 | 0.9320 | yes / yes |

Complete pairs: 5 (5, 6, 7, 8, 9). Adapters: `runs/<dir>/final/` (listed in `results/overnight/confirm_s5_9_secondary.csv`).

## E. T-LEARN cost and input ablation (CPU, logged numbers)

**In words.** T-LEARN's 4.75% overhead is all measuring: probe forward passes 3.17% of its charged
FLOPs and WC backward passes 1.58%; the teacher (a ridge regression on the CPU) is about a millionth
of that. Round 1 alone, where it measures every cluster, is 2.14% of F; each later measurement costs
about 0.048% of F.

The offline replay re-runs T-LEARN's own teacher code on the 5 main-pool WC-Count runs, which
measured every cluster's true WC-Count score at every round, so each version's guesses can be checked
against the truth. A sanity check passed exactly: given the real T-LEARN runs' own probe choices and
measurements, the reconstructed inputs reproduce their logged predictions (difference 0).

What the replay shows:
- **WC-Count's ranking of clusters barely changes during training.** Using the round-1 scores for the
  whole run ranks the clusters almost as the true scores do (rank correlation 0.956, 0.94–0.95 in
  every round), better than full T-LEARN (0.885), for 2.14% of F instead of 4.75%.
- **The topic summary carries most of the information.** Removing it drops T-LEARN to 0.621; it is the
  only input whose removal hurts by more than 0.05 apart from budget used (0.804). Removing "rounds since
  last measured" *improves* the replay (0.928), and removing the last two scores changes nothing (0.890).
- **Mixing measurements from different rounds hurts unless the level drift is corrected.** "Last
  measured score" starts at 0.91 and falls to 0.37 by round 7: the scores' overall level drifts as the
  model trains, so fresh measurements and old ones are not comparable. Budget used is what lets the
  ridge correct for that drift.
- **A teacher fitted on other seeds' logs, which measures nothing, does as well:** 0.933 (0.97–0.98 from
  round 3 on; 0.73 in round 1), at 0% of F.

**Pre-set choice rule** (cheapest version within 0.03 of full T-LEARN's 0.885; ties to fewer inputs):
**the pretrained teacher** (leave-one-seed-out ridge on topic, budget used and examples left; no
measuring at all). Its mix would differ from full T-LEARN's by 9.8% and from WC-Count's own by 5.9%.
Named, not run. Two caveats: the replay follows WC-Count's trajectory, not the one each version
would produce; and the pretrained teacher needs WC-Count logs from earlier runs on the same pool,
which is a one-time cost outside the budget (like the reference and teacher scoring).

**junk20 (secondary).** The pretrained teacher is weaker there (0.759 vs full 0.843; it was fitted on
only 2 other seeds), so the same rule would pick "round-1 score forever" (0.988). Both cheaper
versions still steer away from the junk: the pretrained teacher puts 2.2% of its mix on random-token
and 2.5% on mismatched-reply clusters (pool: 10% each), less than full T-LEARN (2.7% / 4.1%); "round-1
forever" matches WC-Count's own mix (2.1% / 7.0%), so it inherits WC-Count's weakness for
mismatched replies.

## A. Mid-run gaps to RAND (CPU, logged evals)

**What the mid-run evals measure.** At rounds 1–7 every run measured the target loss on a fixed
500-example subset of the 2,000-example held-out set (stratified by cluster in proportion to the pool,
so 9–25 examples per real cluster); only the end point uses all 2,000. Per-cluster losses are logged
at every point, so the cluster-balanced loss can be computed mid-run, but there it rests on 9–25
examples per cluster and is noisy. There are no mid-run checkpoints, so a cleaner mid-run measurement
would need new runs.

**Answer (main pool, pre-set reading).** Several methods are further from RAND mid-run than at the
end: T-LEARN (rounds 1, 2, 4), T-EXCESS (1, 2), WC-Count and HIGH-LOSS (round 2) and STATIC-E2H
(rounds 1–4, +0.018 at 0.38 F, its easy-first ordering). For the measuring methods most of the early
gap is the measuring itself: their round-1 point comes after round 1's measurement of every cluster
(about 2% of F; T-LEARN and WC-Count are identical up to that point), so at equal charged compute
they have trained less. Without lining up by compute (same round), T-LEARN's round-1 gap is +0.0009 instead of +0.0029.
After that the gaps shrink while the learning rate decays: T-LEARN's main-loss gap goes +0.0029
(LR 3.7e-4) → +0.0017 (round 4, 2.3e-4) → +0.0002 (round 7, 0.9e-4) → +0.0000 at the end; WC-Count's
+0.0029 (round 1) and +0.0032 (round 2) → +0.0029 → +0.0018 → +0.0016. LP-rel is the exception: its gap grows until mid-run (+0.0071 at
0.52 F) and only then shrinks (+0.0047 at the end). The LR decays linearly while the data mix also
changes, so this can't separate the LR's effect from the mix's.
Figure: `figures/appendix/overnight_midrun_gaps.pdf` (main pool; UNIF, T-LEARN, WC-Count, GOLD-ref, LP-rel,
T-EXCESS; with the learning rate). On the cluster-balanced loss, T-LEARN's advantage appears from round 3 (0.38 F) and holds at about
−0.003 to −0.0036 from round 5 on (5/5 seeds below RAND at rounds 5, 6, 7 and the end).

**junk20.** Here the gaps go the other way for T-LEARN: its advantage over RAND grows through the run
(−0.0006 at round 1, −0.0018 at round 4, −0.0030 at round 7, −0.0032 at the end; 5/5 from round 4),
as its junk avoidance accumulates. UNIF's advantage is largest at round 1 (−0.0034, 5/5, which meets the
reading) and settles at −0.0011 to −0.0015; HIGH-LOSS meets it at round 3 (+0.0019 vs +0.0002 at the end).

## D. Cluster exhaustion (CPU, selection logs)

**No cluster ran out of unused examples in any main-pool or junk20 run** (Exp 1a, 1b, 3, M5, the
secondary budget, junk20; 122 runs checked, including tonight's junk20 runs; no run trained an example twice). The only cases are
outside the main comparisons: the τ = 0.25 sensitivity run of WC-Count used up real cluster 7 (875
examples) at 0.93–0.94 F on both seeds, and an MVP-scale debugging run used up REPEAT and NOISE (200
examples each). FULL uses the whole pool by design. So the frozen ε = 0.1 mix never forced a
cluster's share onto the others in the reported runs.

## C. Small clusters (CPU, logged numbers; post hoc)

Small clusters were fixed before looking at the gaps: the 11 real clusters with the smallest pool
share (1.7–2.6% each, 23.6% of the pool together), each with only 36–55 held-out test examples.

1. **Most of the cluster-balanced gain comes from the small clusters.** T-LEARN's −0.0030 splits into
   −0.0021 from the small third (5/5 seeds) and −0.0009 from the rest (71% from the small third).
   For WC-Count and T-EXCESS the small third gives more than the whole gain (−0.0012 and −0.0017),
   and the rest is slightly worse than RAND. UNIF gains a little on the small third (−0.0007) and
   loses more on the rest (+0.0017).
2. **T-LEARN gains about three times as much on the small clusters as UNIF for the same extra
   training.** Both give the small third about 1.4× RAND's examples (33.1% and 32.5% of training vs
   RAND's 23.3%), but T-LEARN's mean gap there is −0.0063 (seeds −0.0083 to −0.0050) vs UNIF's −0.0021
   (−0.0049 to +0.0010). Per doubling of examples: 0.013 for T-LEARN, WC-Count and T-EXCESS alike, 0.004
   for UNIF. The difference is where the extra training goes: T-LEARN concentrates it on a few small
   clusters (3, 7 and 12 get 1.5–3.5× RAND's examples and improve by 0.017–0.024) and gives others
   fewer, while UNIF spreads it evenly. Caveats: 36–55 test examples per cluster; post hoc; per-cluster
   seed noise is large.
3. **Yes, T-LEARN loses on the large clusters it starves, but less than UNIF.** It gives 7 of the 11
   large clusters fewer examples than RAND (0.59× on average); on those its loss is +0.0026 higher (5/5
   seeds), offset by gains on the large clusters it trains more, so all large clusters together come out
   at −0.0005. UNIF gives every large cluster fewer examples (0.75×) and loses +0.0045 there.

Across all four methods the per-cluster picture is one dose-response: a cluster trained on more than
under RAND gets a lower loss, less gets a higher one (`figures/appendix/overnight_small_clusters.pdf`).

## B. Gaps as equivalent data (CPU, logged numbers)

With RAND at F (0.8573, mean of 5 seeds) and FULL at 5×F (0.8256, one seed), the main loss falls by
b = 0.0137 per doubling of data (cluster-balanced: 0.0164). In those units:
- on the main loss no method is worth more data than RAND gets: T-LEARN and T-EXCESS come out at
  1.00×F, WC-Count 0.92×F, LP-rel 0.79×F, the LLM judges 0.61–0.75×F and MID-PPL 0.43×F (so the worst
  selectors throw away up to half of the budget's value);
- on the cluster-balanced loss T-LEARN is worth 1.14×F (seed range 1.09–1.22×F), WC-Count 1.04×F and
  T-EXCESS 1.05×F;
- one RAND seed standard deviation is worth about 3% of data (main) and 4% (cluster-balanced).
Every main-loss gap is at or above RAND, so all 16 conversions extrapolate below F, outside the two
anchors; on the cluster-balanced loss 12 of 16 do. No other existing run can serve as an anchor (the
half-budget tuning runs were scored on the dev split; mid-run points are not smaller-budget runs).
**Proposal (not run):** RAND at 0.5×F on the held-out set, seeds 0–2, ≈ 10 GPU-min each, ≈ 0.5 GPU-h:
a third anchor in the range where most conversions land.

## For tomorrow (not done tonight: needs a GPU evaluation, a new run or a decision)

1. **Score the 10 seed 5–9 adapters on the fresh test set**: the primary score for part 2's pre-set
   rule (cluster-balanced loss; main loss too).
2. **Proposal for B: RAND at 0.5×F**, held-out set, seeds 0–2 (≈ 10 GPU-min each, ≈ 0.5 GPU-h). It gives
   a third anchor below F, where 16 of 16 main-loss conversions land.
3. **The ablation's candidate, the pretrained teacher** (not run; needs your go-ahead). If it runs, it
   should also run on junk20: there it ranked clusters worse (0.759 vs full T-LEARN's 0.843; fitted on
   only 2 other seeds), although its mix still put only 2.2% / 2.5% on the junk types.
4. **Mid-run cluster-balanced loss on more examples**: the logged mid-run evals have only 9–25 examples
   per cluster and no mid-run checkpoints were kept, so a cleaner version needs new runs. Not proposed
   unless you want it.
5. **Small clusters on a bigger test set**: each small cluster has only 36–55 held-out examples. If the
   fresh test set has more per cluster, C can be redone on it.
6. The new runs' benchmark scores (GSM8K, generated math, IFEval, KodCode) were computed by every run
   as usual and are in their `summary.json`; they weren't analyzed tonight.

## Deviations and conservative choices (each noted where it applies)

- **New one-time input for part 1:** `data/pools/junk20/cluster_features.npz`, built by
  `scripts/overnight_junk_features.py` on the CPU (5.7 min). T-LEARN can't run without it, and the
  plan limited new code to the queue and analyses, so this is noted as a deviation. It uses the same
  rule as the main pool's one-time script. `configs/junk20/t-learn.yaml` comes from the existing
  config generator. No existing method's code changed.
- **Tests before launch:** the default suite (142 passed, 24 skipped). The GPU tests are opt-in and
  were not run, since no method code changed; a 2-minute fast-dev run of T-LEARN on junk20 was run
  instead.
- **Clock rule in part 2:** applied to the whole pair before its RAND run, so a cutoff would only ever
  leave complete pairs. It never triggered.
- **Crash retry:** would have restarted from scratch rather than resuming from a checkpoint. It never
  triggered.
- **The confirmation seeds stay out of the exploratory analyses:** main-pool seeds 5–9 were left out
  of A, B, C, D and E, so tomorrow's check stays clean. junk20 analyses use every finished seed.
- **Exp 2 replays** were left out of A (their charged budget excludes the source's selection cost) and
  of D (they reuse their source's examples).
- **Definitions fixed before looking**, as recorded in each script's docstring:
  - E: rank correlation over rounds 1–7 as the primary number; 20 replay draws; the pretrained teacher
    is leave-one-seed-out.
  - A: "clearly bigger mid-run".
  - C: small = the 11 smallest of 32 clusters; large = the 11 largest.
- **Two post-hoc additions, labeled so:** the T-LEARN junk diagnostic (Part 1) and, in C, the
  per-cluster dose-response slopes.

## Files

- **Queue:**
  - `scripts/overnight_queue.py` and `scripts/overnight_queue.sh`;
  - logs in `logs/overnight/` (not committed);
  - runs `runs/20261206_*` (not committed).
- **Junk20 T-LEARN input and config:** `scripts/overnight_junk_features.py`, `configs/junk20/t-learn.yaml`.
- **Analyses** (→ `results/overnight/`):
  - `scripts/overnight_queue_results.py` (parts 1–2);
  - `scripts/overnight_tlearn_ablation.py` (E);
  - `scripts/overnight_midrun_gaps.py` (A);
  - `scripts/overnight_exhaustion.py` (D);
  - `scripts/overnight_small_clusters.py` (C);
  - `scripts/overnight_equiv_data.py` (B).
- **Figures:** `figures/appendix/overnight_junk_share.*`, `overnight_midrun_gaps.*`,
  `overnight_small_clusters.*` (PDF + PNG, 7 in wide).
- **GPU time tonight:** ≈ 4.65 h (queue 4.61 h, plus the 2-minute smoke test).

# Appendix: full generated tables

Copied from `results/overnight/*.md` as the scripts wrote them.

### Part 1. T-LEARN on the junk20 pool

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

### Part 2. Main pool, RAND and T-LEARN seeds 5–9 (secondary scores only)

Pre-set rule (for tomorrow's fresh test set): T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds; the main loss is reported too. **The numbers below are on the old held-out set, are secondary, and no conclusion is drawn from them.**

| Seed | RAND main loss | T-LEARN main loss | RAND cluster-bal. | T-LEARN cluster-bal. | Adapters kept |
|---|---|---|---|---|---|
| 5 | 0.8572 | 0.8574 | 0.9350 | 0.9323 | yes / yes |
| 6 | 0.8570 | 0.8583 | 0.9346 | 0.9334 | yes / yes |
| 7 | 0.8575 | 0.8572 | 0.9367 | 0.9318 | yes / yes |
| 8 | 0.8573 | 0.8575 | 0.9358 | 0.9325 | yes / yes |
| 9 | 0.8572 | 0.8570 | 0.9362 | 0.9320 | yes / yes |

Complete pairs: 5 (5, 6, 7, 8, 9). Adapters: `runs/<dir>/final/` (listed in `results/overnight/confirm_s5_9_secondary.csv`).

### E. T-LEARN cost and input ablation

#### Cost breakdown (logged, main pool, seeds 0–4)

T-LEARN's charged overhead is 4.75% of its charged FLOPs (seed range 4.62–4.91%):

| Category | % of charged FLOPs (mean) | GPU seconds per run (mean) |
|---|---|---|
| Probe forward passes (loss probes and the forward half of the WC probes) | 3.17% | 17.8 |
| WC backward passes | 1.58% | 18.7 |
| Teacher (ridge fit and prediction) | 4.86e-09% (1.25e+06 FLOPs) | 0.0 (CPU, not timed on the GPU) |

So the overhead is all measuring; the teacher itself is negligible. For reference, training used 458 GPU-s per run.

#### Offline replay of the teacher (main pool, the 5 WC-Count runs)

Replay check: feeding the real T-LEARN runs' own probe sets and observations through the reconstructed inputs reproduces their logged predictions to within 0.0e+00 (largest difference, 30 rounds × seeds).

Measuring cost, from T-LEARN's own logs: round 1 (every cluster) costs 2.14% of F and each later cluster measurement 0.048% of F (rounds 2–7 cost ÷ clusters measured), so the full version reproduces T-LEARN's logged 4.75%. Real T-LEARN runs measured 88 clusters per run over rounds 1–7 (replay of the full version: 88). The WC-Count runs' mean cost per measurement is higher (0.063% of F; T-LEARN's top-predicted clusters have cheaper probes); with that rate the costs would be about 15% higher, which changes no ranking.

Rank correlation = Spearman between the scores a version selects with (measured where it measures, predicted elsewhere) and the true WC-Count, over the active clusters, averaged over rounds 1–7, seeds and 20 replay draws (the random probe picks). 'Mix differing' = total-variation distance between the training mixes (rank-normalize, softmax τ = 0.5, ε = 0.1), i.e. the share of the mix that would go elsewhere.

| Version | Inputs | Rank corr. (rounds 1–7) | seed range | Rounds 2–7 | Mix differing from full T-LEARN | Mix differing from WC-Count | Measuring cost (% of F) |
|---|---|---|---|---|---|---|---|
| full T-LEARN (all inputs) | 37 | 0.885 | 0.851 to 0.901 | 0.866 | 0.0% | 6.7% | 4.75 |
| without topic | 5 | 0.621 | 0.572 to 0.648 | 0.558 | 13.9% | 14.3% | 4.75 |
| without last2 | 35 | 0.890 | 0.856 to 0.906 | 0.872 | 0.8% | 6.4% | 4.75 |
| without since | 36 | 0.928 | 0.903 to 0.942 | 0.915 | 4.4% | 4.9% | 4.75 |
| without budget | 36 | 0.804 | 0.771 to 0.824 | 0.771 | 4.4% | 9.0% | 4.75 |
| without left | 36 | 0.842 | 0.813 to 0.869 | 0.816 | 4.2% | 7.7% | 4.75 |
| topic only | 32 | 0.744 | 0.691 to 0.778 | 0.701 | 11.2% | 10.6% | 4.75 |
| last2 only | 2 | 0.264 | 0.259 to 0.270 | 0.142 | 22.7% | 23.1% | 4.75 |
| since only | 1 | 0.386 | 0.377 to 0.401 | 0.284 | 16.5% | 18.5% | 4.75 |
| budget only | 1 | 0.409 | 0.385 to 0.423 | 0.311 | 16.8% | 17.5% | 4.75 |
| left only | 1 | 0.311 | 0.242 to 0.398 | 0.196 | 21.4% | 21.4% | 4.75 |
| last measured score | 2 | 0.701 | 0.649 to 0.734 | 0.651 | 12.2% | 12.2% | 4.75 |
| round-1 score forever | 0 | 0.956 | 0.915 to 0.990 | 0.948 | 6.7% | 2.9% | 2.14 |
| pretrained teacher (LOSO, free inputs) | 34 | 0.933 | 0.924 to 0.945 | 0.968 | 9.8% | 5.9% | 0.00 |

**Pre-set choice rule** (cheapest version within 0.03 of full T-LEARN's rank correlation, 0.885; ties to fewer inputs): **pretrained teacher (LOSO, free inputs)** (rank correlation 0.933, measuring cost 0.00% of F, 34 inputs, mix differing from full T-LEARN 9.8%). Named as the candidate; not run.

Caveat: the replay runs on WC-Count's trajectory, not on the trajectory each version would have produced; budget used and examples left would differ in a real run.

#### Secondary: the same replay on junk20 (WC-Count seeds 0–2)

Costs as above, from tonight's junk20 T-LEARN runs (round 1 2.31% of F, later 0.050% per measurement). The last two columns are the share of each version's mix on the junk clusters (2 random-token, 2 mismatched-reply; 10% + 10% of the pool), mean over rounds 1–7. For reference, WC-Count's own mix (true scores, every cluster measured every round) puts 2.1% on random-token and 7.0% on mismatched-reply clusters.

| Version | Inputs | Rank corr. (rounds 1–7) | seed range | Rounds 2–7 | Mix differing from full T-LEARN | Mix differing from WC-Count | Measuring cost (% of F) | Mix on random-token | Mix on mismatched |
|---|---|---|---|---|---|---|---|---|---|
| full T-LEARN (all inputs) | 37 | 0.843 | 0.817 to 0.858 | 0.817 | 0.0% | 7.9% | 5.32 | 2.7% | 4.1% |
| without topic | 5 | 0.679 | 0.643 to 0.716 | 0.626 | 11.4% | 12.7% | 5.32 | 2.3% | 4.2% |
| without last2 | 35 | 0.845 | 0.822 to 0.858 | 0.820 | 1.3% | 7.7% | 5.32 | 2.7% | 4.1% |
| without since | 36 | 0.876 | 0.853 to 0.890 | 0.855 | 4.2% | 6.9% | 5.32 | 2.6% | 4.0% |
| without budget | 36 | 0.763 | 0.743 to 0.778 | 0.723 | 5.1% | 10.1% | 5.32 | 3.1% | 4.2% |
| without left | 36 | 0.795 | 0.770 to 0.808 | 0.761 | 5.4% | 8.8% | 5.32 | 3.1% | 4.1% |
| topic only | 32 | 0.672 | 0.621 to 0.715 | 0.618 | 11.0% | 12.6% | 5.32 | 3.3% | 3.9% |
| last2 only | 2 | 0.311 | 0.232 to 0.442 | 0.196 | 22.0% | 21.7% | 5.32 | 4.0% | 5.7% |
| since only | 1 | 0.408 | 0.376 to 0.445 | 0.309 | 17.9% | 18.1% | 5.32 | 4.3% | 5.3% |
| budget only | 1 | 0.398 | 0.387 to 0.409 | 0.298 | 17.5% | 17.3% | 5.32 | 4.5% | 5.5% |
| left only | 1 | 0.543 | 0.518 to 0.582 | 0.467 | 14.7% | 15.6% | 5.32 | 2.5% | 4.3% |
| last measured score | 2 | 0.708 | 0.645 to 0.755 | 0.659 | 13.1% | 12.3% | 5.32 | 2.6% | 6.2% |
| round-1 score forever | 0 | 0.988 | 0.981 to 0.992 | 0.986 | 8.3% | 2.8% | 2.31 | 2.1% | 7.0% |
| pretrained teacher (LOSO, free inputs) | 34 | 0.759 | 0.733 to 0.773 | 0.818 | 11.4% | 10.4% | 0.00 | 2.2% | 2.5% |

Same rule on junk20 (not a decision, for comparison): round-1 score forever (rank correlation 0.988 vs full 0.843).

### A. Mid-run gaps to RAND

**What the mid-run evals measure.** Rounds 1–7: the target loss on a fixed 500-example subset of the 2,000-example held-out set (stratified by cluster in proportion to the pool; 9–25 examples per real cluster). End: the full 2,000. Per-cluster losses are logged at every point, so the cluster-balanced loss (mean over the 32 real clusters) can be computed mid-run, but it rests on 9–25 examples per cluster there. junk20 uses the same clean held-out set.

**Lining up.** Gap = method − RAND (same seed) at the method's own charged fraction of F; RAND's curve is interpolated between its eval points (its end-of-run loss on the same 500 examples is available for seeds 0–2 on the main pool). Where RAND has no later point the same-round value is used (95 of 1280 seed-points). Main pool: seeds 0–4 that existed before tonight (the confirmation seeds 5–9 are kept out). The LR is the run's LR at that point (the same schedule for every method).

**Pre-set reading:** 'clearly bigger mid-run than at the end' = at some mid-run point all seeds are on the same side of RAND and the mean gap is at least twice the final gap and at least 0.001 larger.

#### Per method: final gap vs the largest mid-run gap (main loss)

| Pool | Method | Seeds | Final gap (k/n below) | Largest mid-run gap: round (frac), gap (k/n below) | Round 4 | Round 7 | Clearly bigger mid-run? |
|---|---|---|---|---|---|---|---|
| junk20 | T-LEARN | 5 | −0.0032 (5/5) | 7 (0.88), −0.0030 (5/5) | −0.0018 | −0.0030 | no |
| junk20 | UNIF | 5 | −0.0015 (5/5) | 1 (0.13), −0.0034 (5/5) | −0.0007 | −0.0011 | yes, rounds 1 |
| junk20 | WC-Count | 5 | −0.0006 (3/5) | 3 (0.40), +0.0012 (0/5) | +0.0005 | −0.0005 | no |
| junk20 | GOLD-ref | 3 | −0.0004 (2/3) | 2 (0.27), +0.0013 (1/3) | +0.0007 | −0.0003 | no |
| junk20 | HIGH-LOSS | 3 | +0.0002 (1/3) | 3 (0.39), +0.0019 (0/3) | +0.0011 | −0.0004 | yes, rounds 3 |
| junk20 | LP-rel | 3 | +0.0022 (0/3) | 3 (0.39), +0.0036 (0/3) | +0.0032 | +0.0016 | no |
| main | T-EXCESS | 3 | +0.0000 (2/3) | 1 (0.14), +0.0023 (0/3) | +0.0007 | +0.0002 | yes, rounds 1,2 |
| main | T-LEARN | 5 | +0.0000 (3/5) | 1 (0.15), +0.0029 (0/5) | +0.0017 | +0.0002 | yes, rounds 1,2,4 |
| main | UNIF | 5 | +0.0012 (0/5) | 4 (0.50), +0.0017 (0/5) | +0.0017 | +0.0012 | no |
| main | HIGH-LOSS | 3 | +0.0014 (0/3) | 2 (0.27), +0.0029 (0/3) | +0.0018 | +0.0014 | yes, rounds 2 |
| main | WC-Count | 5 | +0.0016 (0/5) | 2 (0.27), +0.0032 (0/5) | +0.0029 | +0.0018 | yes, rounds 2 |
| main | WC-Adam | 3 | +0.0016 (0/3) | 1 (0.15), +0.0030 (0/3) | +0.0028 | +0.0021 | no |
| main | GOLD-ref | 3 | +0.0016 (0/3) | 2 (0.27), +0.0025 (0/3) | +0.0015 | +0.0024 | no |
| main | GOLD-solve | 3 | +0.0031 (0/3) | 2 (0.27), +0.0040 (0/3) | +0.0039 | +0.0037 | no |
| main | LP-abs | 3 | +0.0040 (0/3) | 5 (0.64), +0.0053 (0/3) | +0.0050 | +0.0044 | no |
| main | STATIC-E2H | 3 | +0.0043 (0/3) | 3 (0.38), +0.0182 (0/3) | +0.0133 | +0.0035 | yes, rounds 1,2,3,4 |
| main | LP-rel | 5 | +0.0047 (0/5) | 4 (0.52), +0.0071 (0/5) | +0.0071 | +0.0050 | no |
| main | LP-solve | 3 | +0.0053 (0/3) | 3 (0.40), +0.0062 (0/3) | +0.0060 | +0.0057 | no |
| main | T-LLM-BLIND | 3 | +0.0056 (0/3) | 3 (0.38), +0.0092 (0/3) | +0.0084 | +0.0071 | no |
| main | T-LLM-SHUFFLED | 3 | +0.0083 (0/3) | 3 (0.39), +0.0121 (0/3) | +0.0121 | +0.0091 | no |
| main | T-LLM | 3 | +0.0099 (0/3) | 4 (0.52), +0.0133 (0/3) | +0.0133 | +0.0107 | no |
| main | MID-PPL | 3 | +0.0167 (0/3) | 7 (0.88), +0.0177 (0/3) | +0.0158 | +0.0177 | no |

#### Every point (figure methods; full table for all methods in `results/overnight/midrun_gaps.csv`)

| Pool | Method | Round | Frac. of F | LR | Gap (main) | seed range | k/n below | Gap (cluster-bal.) | k/n below | Same-round gap |
|---|---|---|---|---|---|---|---|---|---|---|
| junk20 | GOLD-ref | 1 | 0.145 | 3.66e-04 | −0.0010 | −0.0037 to +0.0014 | 2/3 | −0.0001 | 2/3 | −0.0030 |
| junk20 | GOLD-ref | 2 | 0.268 | 3.20e-04 | +0.0013 | −0.0005 to +0.0036 | 1/3 | +0.0024 | 0/3 | +0.0004 |
| junk20 | GOLD-ref | 3 | 0.393 | 2.74e-04 | +0.0006 | −0.0003 to +0.0019 | 1/3 | +0.0005 | 1/3 | +0.0002 |
| junk20 | GOLD-ref | 4 | 0.520 | 2.26e-04 | +0.0007 | −0.0011 to +0.0025 | 1/3 | +0.0002 | 1/3 | +0.0002 |
| junk20 | GOLD-ref | 5 | 0.644 | 1.80e-04 | +0.0001 | −0.0009 to +0.0012 | 2/3 | +0.0005 | 1/3 | −0.0003 |
| junk20 | GOLD-ref | 6 | 0.767 | 1.35e-04 | +0.0001 | −0.0013 to +0.0018 | 2/3 | −0.0002 | 2/3 | −0.0002 |
| junk20 | GOLD-ref | 7 | 0.894 | 8.74e-05 | −0.0003 | −0.0017 to +0.0006 | 1/3 | −0.0015 | 3/3 | −0.0003 |
| junk20 | GOLD-ref | end | 1.000 | 4.01e-05 | −0.0004 | −0.0011 to +0.0002 | 2/3 | −0.0012 | 3/3 | −0.0004 |
| junk20 | LP-rel | 1 | 0.145 | 3.66e-04 | −0.0010 | −0.0037 to +0.0014 | 2/3 | −0.0001 | 2/3 | −0.0030 |
| junk20 | LP-rel | 2 | 0.269 | 3.19e-04 | +0.0020 | +0.0005 to +0.0034 | 0/3 | +0.0034 | 0/3 | +0.0010 |
| junk20 | LP-rel | 3 | 0.394 | 2.73e-04 | +0.0036 | +0.0012 to +0.0058 | 0/3 | +0.0026 | 1/3 | +0.0031 |
| junk20 | LP-rel | 4 | 0.520 | 2.26e-04 | +0.0032 | +0.0018 to +0.0049 | 0/3 | +0.0008 | 2/3 | +0.0027 |
| junk20 | LP-rel | 5 | 0.644 | 1.80e-04 | +0.0026 | +0.0010 to +0.0040 | 0/3 | +0.0009 | 1/3 | +0.0022 |
| junk20 | LP-rel | 6 | 0.768 | 1.34e-04 | +0.0023 | +0.0011 to +0.0034 | 0/3 | +0.0006 | 1/3 | +0.0020 |
| junk20 | LP-rel | 7 | 0.892 | 8.82e-05 | +0.0016 | +0.0003 to +0.0024 | 0/3 | −0.0012 | 2/3 | +0.0016 |
| junk20 | LP-rel | end | 1.000 | 4.04e-05 | +0.0022 | +0.0017 to +0.0028 | 0/3 | +0.0006 | 0/3 | +0.0022 |
| junk20 | T-LEARN | 1 | 0.152 | 3.66e-04 | −0.0006 | −0.0027 to +0.0021 | 4/5 | −0.0020 | 3/5 | −0.0034 |
| junk20 | T-LEARN | 2 | 0.259 | 3.19e-04 | −0.0012 | −0.0024 to −0.0003 | 5/5 | −0.0061 | 5/5 | −0.0015 |
| junk20 | T-LEARN | 3 | 0.383 | 2.73e-04 | −0.0008 | −0.0015 to +0.0009 | 4/5 | −0.0067 | 5/5 | −0.0009 |
| junk20 | T-LEARN | 4 | 0.509 | 2.26e-04 | −0.0018 | −0.0028 to −0.0010 | 5/5 | −0.0079 | 5/5 | −0.0020 |
| junk20 | T-LEARN | 5 | 0.632 | 1.81e-04 | −0.0023 | −0.0046 to −0.0011 | 5/5 | −0.0083 | 5/5 | −0.0023 |
| junk20 | T-LEARN | 6 | 0.757 | 1.34e-04 | −0.0023 | −0.0041 to −0.0012 | 5/5 | −0.0086 | 5/5 | −0.0024 |
| junk20 | T-LEARN | 7 | 0.882 | 8.78e-05 | −0.0030 | −0.0043 to −0.0023 | 5/5 | −0.0100 | 5/5 | −0.0030 |
| junk20 | T-LEARN | end | 1.000 | 4.06e-05 | −0.0032 | −0.0041 to −0.0026 | 5/5 | −0.0078 | 5/5 | −0.0032 |
| junk20 | UNIF | 1 | 0.129 | 3.66e-04 | −0.0034 | −0.0056 to −0.0001 | 5/5 | −0.0069 | 5/5 | −0.0034 |
| junk20 | UNIF | 2 | 0.254 | 3.19e-04 | −0.0022 | −0.0037 to −0.0012 | 5/5 | −0.0044 | 5/5 | −0.0023 |
| junk20 | UNIF | 3 | 0.380 | 2.73e-04 | −0.0003 | −0.0012 to +0.0013 | 4/5 | −0.0033 | 4/5 | −0.0003 |
| junk20 | UNIF | 4 | 0.503 | 2.27e-04 | −0.0007 | −0.0032 to +0.0007 | 3/5 | −0.0032 | 5/5 | −0.0007 |
| junk20 | UNIF | 5 | 0.629 | 1.80e-04 | −0.0011 | −0.0025 to −0.0002 | 5/5 | −0.0029 | 5/5 | −0.0011 |
| junk20 | UNIF | 6 | 0.752 | 1.35e-04 | −0.0010 | −0.0021 to +0.0007 | 4/5 | −0.0025 | 4/5 | −0.0010 |
| junk20 | UNIF | 7 | 0.877 | 8.81e-05 | −0.0011 | −0.0016 to −0.0001 | 5/5 | −0.0037 | 5/5 | −0.0010 |
| junk20 | UNIF | end | 1.000 | 4.05e-05 | −0.0015 | −0.0022 to −0.0003 | 5/5 | −0.0033 | 5/5 | −0.0015 |
| junk20 | WC-Count | 1 | 0.152 | 3.66e-04 | −0.0006 | −0.0027 to +0.0021 | 4/5 | −0.0020 | 3/5 | −0.0034 |
| junk20 | WC-Count | 2 | 0.277 | 3.19e-04 | −0.0001 | −0.0013 to +0.0008 | 2/5 | −0.0045 | 5/5 | −0.0015 |
| junk20 | WC-Count | 3 | 0.401 | 2.73e-04 | +0.0012 | +0.0004 to +0.0025 | 0/5 | −0.0036 | 4/5 | +0.0005 |
| junk20 | WC-Count | 4 | 0.527 | 2.26e-04 | +0.0005 | −0.0010 to +0.0020 | 2/5 | −0.0045 | 5/5 | −0.0002 |
| junk20 | WC-Count | 5 | 0.650 | 1.80e-04 | +0.0003 | −0.0012 to +0.0013 | 2/5 | −0.0049 | 5/5 | −0.0003 |
| junk20 | WC-Count | 6 | 0.776 | 1.34e-04 | +0.0004 | −0.0016 to +0.0017 | 2/5 | −0.0044 | 5/5 | −0.0001 |
| junk20 | WC-Count | 7 | 0.901 | 8.75e-05 | −0.0005 | −0.0024 to +0.0004 | 3/5 | −0.0063 | 5/5 | −0.0005 |
| junk20 | WC-Count | end | 1.000 | 4.05e-05 | −0.0006 | −0.0016 to +0.0002 | 3/5 | −0.0043 | 5/5 | −0.0006 |
| main | GOLD-ref | 1 | 0.142 | 3.66e-04 | +0.0023 | +0.0016 to +0.0030 | 0/3 | +0.0042 | 0/3 | +0.0012 |
| main | GOLD-ref | 2 | 0.267 | 3.19e-04 | +0.0025 | +0.0018 to +0.0038 | 0/3 | +0.0050 | 0/3 | +0.0018 |
| main | GOLD-ref | 3 | 0.391 | 2.74e-04 | +0.0018 | +0.0011 to +0.0022 | 0/3 | +0.0034 | 0/3 | +0.0013 |
| main | GOLD-ref | 4 | 0.518 | 2.26e-04 | +0.0015 | +0.0005 to +0.0025 | 0/3 | +0.0011 | 0/3 | +0.0011 |
| main | GOLD-ref | 5 | 0.642 | 1.81e-04 | +0.0020 | +0.0010 to +0.0034 | 0/3 | +0.0011 | 2/3 | +0.0017 |
| main | GOLD-ref | 6 | 0.768 | 1.34e-04 | +0.0015 | +0.0008 to +0.0023 | 0/3 | +0.0015 | 1/3 | +0.0011 |
| main | GOLD-ref | 7 | 0.892 | 8.76e-05 | +0.0024 | +0.0019 to +0.0030 | 0/3 | +0.0022 | 0/3 | +0.0022 |
| main | GOLD-ref | end | 1.000 | 4.11e-05 | +0.0016 | +0.0011 to +0.0023 | 0/3 | +0.0017 | 0/3 | +0.0016 |
| main | LP-rel | 1 | 0.143 | 3.66e-04 | +0.0023 | +0.0008 to +0.0035 | 0/5 | +0.0042 | 0/5 | +0.0009 |
| main | LP-rel | 2 | 0.267 | 3.20e-04 | +0.0045 | +0.0029 to +0.0073 | 0/5 | +0.0075 | 0/5 | +0.0038 |
| main | LP-rel | 3 | 0.394 | 2.73e-04 | +0.0059 | +0.0044 to +0.0097 | 0/5 | +0.0063 | 0/5 | +0.0054 |
| main | LP-rel | 4 | 0.517 | 2.27e-04 | +0.0071 | +0.0050 to +0.0109 | 0/5 | +0.0059 | 0/5 | +0.0067 |
| main | LP-rel | 5 | 0.642 | 1.81e-04 | +0.0062 | +0.0047 to +0.0080 | 0/5 | +0.0048 | 0/5 | +0.0059 |
| main | LP-rel | 6 | 0.767 | 1.34e-04 | +0.0054 | +0.0037 to +0.0064 | 0/5 | +0.0055 | 0/5 | +0.0051 |
| main | LP-rel | 7 | 0.892 | 8.76e-05 | +0.0050 | +0.0041 to +0.0056 | 0/5 | +0.0050 | 0/5 | +0.0049 |
| main | LP-rel | end | 1.000 | 4.05e-05 | +0.0047 | +0.0040 to +0.0053 | 0/5 | +0.0043 | 0/5 | +0.0047 |
| main | T-EXCESS | 1 | 0.142 | 3.66e-04 | +0.0023 | +0.0016 to +0.0030 | 0/3 | +0.0042 | 0/3 | +0.0012 |
| main | T-EXCESS | 2 | 0.267 | 3.19e-04 | +0.0012 | +0.0004 to +0.0025 | 0/3 | +0.0009 | 1/3 | +0.0005 |
| main | T-EXCESS | 3 | 0.393 | 2.73e-04 | +0.0004 | +0.0001 to +0.0007 | 0/3 | −0.0013 | 1/3 | −0.0002 |
| main | T-EXCESS | 4 | 0.517 | 2.27e-04 | +0.0007 | −0.0001 to +0.0012 | 1/3 | −0.0012 | 2/3 | +0.0003 |
| main | T-EXCESS | 5 | 0.642 | 1.80e-04 | −0.0004 | −0.0017 to +0.0004 | 1/3 | −0.0033 | 3/3 | −0.0007 |
| main | T-EXCESS | 6 | 0.769 | 1.33e-04 | −0.0002 | −0.0011 to +0.0009 | 2/3 | −0.0021 | 2/3 | −0.0006 |
| main | T-EXCESS | 7 | 0.892 | 8.74e-05 | +0.0002 | −0.0005 to +0.0011 | 1/3 | −0.0023 | 2/3 | −0.0000 |
| main | T-EXCESS | end | 1.000 | 4.14e-05 | +0.0000 | −0.0007 to +0.0007 | 2/3 | −0.0011 | 2/3 | +0.0000 |
| main | T-LEARN | 1 | 0.150 | 3.66e-04 | +0.0029 | +0.0015 to +0.0042 | 0/5 | +0.0054 | 0/5 | +0.0009 |
| main | T-LEARN | 2 | 0.256 | 3.20e-04 | +0.0023 | +0.0004 to +0.0059 | 0/5 | +0.0016 | 3/5 | +0.0021 |
| main | T-LEARN | 3 | 0.382 | 2.73e-04 | +0.0012 | −0.0005 to +0.0036 | 1/5 | −0.0018 | 3/5 | +0.0011 |
| main | T-LEARN | 4 | 0.506 | 2.27e-04 | +0.0017 | +0.0008 to +0.0032 | 0/5 | −0.0003 | 4/5 | +0.0016 |
| main | T-LEARN | 5 | 0.631 | 1.81e-04 | +0.0007 | +0.0002 to +0.0023 | 0/5 | −0.0036 | 5/5 | +0.0006 |
| main | T-LEARN | 6 | 0.757 | 1.34e-04 | +0.0002 | −0.0009 to +0.0013 | 2/5 | −0.0034 | 5/5 | +0.0001 |
| main | T-LEARN | 7 | 0.882 | 8.76e-05 | +0.0002 | −0.0011 to +0.0014 | 2/5 | −0.0034 | 5/5 | +0.0002 |
| main | T-LEARN | end | 1.000 | 4.11e-05 | +0.0000 | −0.0012 to +0.0010 | 3/5 | −0.0030 | 5/5 | +0.0000 |
| main | UNIF | 1 | 0.128 | 3.66e-04 | +0.0004 | −0.0004 to +0.0020 | 2/5 | +0.0009 | 1/5 | +0.0009 |
| main | UNIF | 2 | 0.254 | 3.19e-04 | +0.0013 | −0.0004 to +0.0045 | 2/5 | +0.0030 | 1/5 | +0.0013 |
| main | UNIF | 3 | 0.377 | 2.73e-04 | +0.0008 | −0.0012 to +0.0026 | 2/5 | +0.0018 | 1/5 | +0.0009 |
| main | UNIF | 4 | 0.502 | 2.27e-04 | +0.0017 | +0.0009 to +0.0032 | 0/5 | +0.0012 | 2/5 | +0.0017 |
| main | UNIF | 5 | 0.627 | 1.81e-04 | +0.0008 | −0.0005 to +0.0021 | 1/5 | +0.0003 | 3/5 | +0.0008 |
| main | UNIF | 6 | 0.754 | 1.34e-04 | +0.0008 | −0.0009 to +0.0024 | 1/5 | +0.0016 | 2/5 | +0.0008 |
| main | UNIF | 7 | 0.879 | 8.71e-05 | +0.0012 | −0.0000 to +0.0025 | 1/5 | +0.0012 | 2/5 | +0.0012 |
| main | UNIF | end | 1.000 | 4.16e-05 | +0.0012 | +0.0004 to +0.0021 | 0/5 | +0.0010 | 2/5 | +0.0012 |
| main | WC-Count | 1 | 0.150 | 3.66e-04 | +0.0029 | +0.0015 to +0.0042 | 0/5 | +0.0054 | 0/5 | +0.0009 |
| main | WC-Count | 2 | 0.273 | 3.20e-04 | +0.0032 | +0.0014 to +0.0066 | 0/5 | +0.0028 | 0/5 | +0.0021 |
| main | WC-Count | 3 | 0.399 | 2.73e-04 | +0.0023 | +0.0011 to +0.0046 | 0/5 | −0.0004 | 3/5 | +0.0015 |
| main | WC-Count | 4 | 0.526 | 2.26e-04 | +0.0029 | +0.0019 to +0.0049 | 0/5 | +0.0014 | 2/5 | +0.0023 |
| main | WC-Count | 5 | 0.651 | 1.80e-04 | +0.0024 | +0.0018 to +0.0035 | 0/5 | −0.0009 | 3/5 | +0.0018 |
| main | WC-Count | 6 | 0.775 | 1.34e-04 | +0.0020 | +0.0013 to +0.0028 | 0/5 | −0.0009 | 3/5 | +0.0015 |
| main | WC-Count | 7 | 0.899 | 8.75e-05 | +0.0018 | +0.0010 to +0.0029 | 0/5 | −0.0015 | 4/5 | +0.0016 |
| main | WC-Count | end | 1.000 | 4.04e-05 | +0.0016 | +0.0008 to +0.0026 | 0/5 | −0.0009 | 4/5 | +0.0016 |

Figure: `figures/appendix/overnight_midrun_gaps.pdf` (main pool; lines = seed means, ticks = seed range).

### D. Cluster exhaustion

Checked 122 finished runs in 22 experiments (exp1a, exp1b, exp3, full, junk20, m5-full, m5-natwarm, mvp, mvp-diag, secondary, tau-sens0.25, tau-sens1.0, tune-full-lr1e-5, tune-full-lr2e-5, tune-full-lr4e-5, tune-lr1e-4, tune-lr2e-4, tune-lr4e-4, tune-lr5e-5, tune-tau0.25, tune-tau0.5, tune-tau1.0); Exp 2 replays repeat their source's examples and are left out; main-pool seeds 5–9 (tonight's confirmation pairs) are left out. Runs that trained an example twice: 0.

| Experiment | Method | Cluster | Size | Seeds where it ran out (of all) | Point in the budget (frac. of F): earliest, mean |
|---|---|---|---|---|---|
| mvp-diag | lp-rel | REPEAT | 200 | 0 (of 1) | 0.50, 0.50 |
| mvp-diag | lp-rel | NOISE | 200 | 0 (of 1) | 0.99, 0.99 |
| tau-sens0.25 | wc-count | real 7 | 875 | 0,1 (of 2) | 0.93, 0.94 |

No cluster ran out in: exp1a/gold-ref, exp1a/high-loss, exp1a/lp-abs, exp1a/lp-rel, exp1a/mid-ppl, exp1a/rand, exp1a/static-e2h, exp1a/unif, exp1a/wc-adam, exp1a/wc-count, exp1b/gold-solve, exp1b/lp-solve, exp3/t-excess, exp3/t-learn, exp3/t-llm, exp3/t-llm-blind, exp3/t-llm-shuffled, junk20/gold-ref, junk20/high-loss, junk20/lp-rel, junk20/rand, junk20/t-learn, junk20/unif, junk20/wc-count, m5-full/lp-rel, m5-full/rand, m5-full/wc-count, m5-natwarm/wc-count, mvp/high-loss, mvp/lp-rel, mvp/rand, secondary/wc-count, tau-sens1.0/wc-count, tune-full-lr1e-5/rand, tune-full-lr2e-5/rand, tune-full-lr4e-5/rand, tune-lr1e-4/rand, tune-lr2e-4/rand, tune-lr4e-4/rand, tune-lr5e-5/rand, tune-tau0.25/lp-rel, tune-tau0.5/lp-rel, tune-tau1.0/lp-rel.

FULL (5× data, the whole pool): 34 clusters used up, the first at 1.00 of its budget (expected: it trains on every example).

### C. Small clusters

Small clusters (fixed before looking at the gaps) = the 11 real clusters with the smallest pool share (1.73–2.63% of the pool each, 23.6% together; 36–55 held-out test examples each). Large clusters = the 11 largest (3.43–4.84% each). Per-cluster gaps are the final full-set per-cluster losses minus RAND's (same seed); the cluster-balanced gap is their mean over the 32 real clusters.

#### (1) How much of the cluster-balanced gain comes from small clusters

| Method | Seeds | Cluster-balanced gap (k/n below RAND) | From the small third | From the other two thirds | Small third's part |
|---|---|---|---|---|---|
| T-LEARN | 5 | −0.0030 (5/5) | −0.0021 (5/5 below) | −0.0009 | 71% |
| WC-Count | 5 | −0.0009 (4/5) | −0.0012 (5/5 below) | +0.0003 | 130% |
| T-EXCESS | 3 | −0.0011 (2/3) | −0.0017 (3/3 below) | +0.0006 | 150% |
| UNIF | 5 | +0.0010 (2/5) | −0.0007 (4/5 below) | +0.0017 | -73% |

#### (2) Gain on small clusters vs extra training on them

| Method | Training share on the small third (RAND) | Examples vs RAND on a small cluster (mean of log2, as a ratio) | Mean gap on small clusters (seed range) | Gain per doubling (mean gap ÷ mean log2) | Per-cluster slope, small third | Per-cluster slope, all 32 |
|---|---|---|---|---|---|---|
| T-LEARN | 33.1% (23.3%) | 1.40× | −0.0063 (−0.0083 to −0.0050) | 0.0129 | 0.0133 | 0.0086 |
| WC-Count | 32.1% (23.3%) | 1.21× | −0.0035 (−0.0057 to −0.0018) | 0.0127 | 0.0124 | 0.0077 |
| T-EXCESS | 32.6% (23.3%) | 1.27× | −0.0049 (−0.0068 to −0.0021) | 0.0145 | 0.0131 | 0.0100 |
| UNIF | 32.5% (23.3%) | 1.40× | −0.0021 (−0.0049 to +0.0010) | 0.0043 | 0.0046 | 0.0070 |

#### (3) Large clusters given fewer examples than RAND

| Method | Large clusters with fewer examples | Examples vs RAND there | Mean gap there (k/n seeds above RAND) | Mean gap on all large clusters |
|---|---|---|---|---|
| T-LEARN | 7 of 11 | 0.59× | +0.0026 (5/5) | −0.0005 |
| WC-Count | 7 of 11 | 0.55× | +0.0038 (5/5) | +0.0007 |
| T-EXCESS | 7 of 11 | 0.51× | +0.0052 (3/3) | +0.0027 |
| UNIF | 11 of 11 | 0.75× | +0.0045 (5/5) | +0.0045 |

#### Per cluster (sorted by pool share; gap = method − RAND, mean over seeds)

| Cluster | Pool share | Test ex. | RAND share | T-LEARN share | WC-Count share | T-EXCESS share | UNIF share | T-LEARN gap | WC-Count gap | T-EXCESS gap | UNIF gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 19 (small) | 1.73% | 36 | 1.73% | 2.01% | 1.90% | 2.48% | 3.07% | −0.0004 | +0.0005 | −0.0023 | −0.0041 |
| 9 (small) | 1.75% | 36 | 1.71% | 2.99% | 2.74% | 3.88% | 2.93% | −0.0085 | −0.0049 | −0.0092 | −0.0055 |
| 7 (small) | 1.75% | 37 | 1.73% | 5.76% | 5.59% | 4.16% | 2.80% | −0.0241 | −0.0212 | −0.0180 | −0.0064 |
| 26 (small) | 1.88% | 39 | 1.83% | 1.76% | 1.57% | 2.30% | 2.94% | +0.0008 | +0.0014 | +0.0006 | −0.0009 |
| 1 (small) | 2.08% | 43 | 2.01% | 3.25% | 3.03% | 1.35% | 3.07% | +0.0005 | +0.0023 | +0.0046 | +0.0000 |
| 3 (small) | 2.15% | 45 | 2.15% | 4.86% | 4.83% | 2.62% | 3.01% | −0.0203 | −0.0167 | +0.0045 | +0.0012 |
| 6 (small) | 2.31% | 48 | 2.21% | 1.93% | 1.88% | 1.50% | 2.85% | +0.0022 | +0.0028 | +0.0044 | +0.0007 |
| 22 (small) | 2.31% | 48 | 2.27% | 3.13% | 3.24% | 4.75% | 3.05% | −0.0111 | −0.0077 | −0.0178 | −0.0029 |
| 25 (small) | 2.49% | 52 | 2.47% | 2.05% | 2.13% | 2.87% | 2.94% | +0.0028 | +0.0047 | +0.0011 | −0.0018 |
| 12 (small) | 2.56% | 53 | 2.55% | 3.65% | 3.49% | 4.32% | 2.99% | −0.0171 | −0.0089 | −0.0252 | −0.0015 |
| 16 (small) | 2.63% | 55 | 2.69% | 1.72% | 1.66% | 2.32% | 2.85% | +0.0064 | +0.0090 | +0.0030 | −0.0017 |
| 15 | 2.66% | 55 | 2.68% | 2.34% | 2.56% | 3.25% | 2.89% | −0.0011 | +0.0003 | +0.0007 | +0.0001 |
| 31 | 2.80% | 58 | 2.68% | 1.40% | 1.50% | 2.03% | 2.90% | +0.0038 | +0.0044 | +0.0024 | +0.0010 |
| 10 | 2.83% | 59 | 2.86% | 2.38% | 2.33% | 3.13% | 2.95% | +0.0002 | +0.0019 | −0.0005 | +0.0010 |
| 30 | 2.86% | 60 | 2.79% | 3.15% | 3.35% | 1.45% | 2.91% | −0.0045 | −0.0020 | +0.0096 | −0.0004 |
| 23 | 2.88% | 60 | 2.89% | 3.45% | 3.06% | 1.89% | 3.04% | −0.0014 | +0.0003 | +0.0073 | +0.0003 |
| 8 | 2.97% | 62 | 2.88% | 1.91% | 1.93% | 1.50% | 3.02% | +0.0012 | +0.0021 | +0.0036 | −0.0002 |
| 27 | 2.99% | 62 | 2.94% | 2.85% | 2.49% | 4.75% | 3.00% | −0.0115 | −0.0047 | −0.0251 | −0.0004 |
| 4 | 3.24% | 68 | 3.29% | 2.46% | 2.55% | 2.55% | 2.90% | +0.0010 | +0.0027 | +0.0041 | +0.0019 |
| 14 | 3.26% | 68 | 3.22% | 5.32% | 5.17% | 5.18% | 2.89% | −0.0085 | −0.0054 | −0.0111 | +0.0008 |
| 21 | 3.33% | 69 | 3.40% | 2.50% | 2.20% | 3.52% | 3.01% | −0.0012 | +0.0010 | −0.0026 | +0.0004 |
| 5 (large) | 3.43% | 71 | 3.49% | 4.30% | 4.89% | 5.06% | 2.79% | −0.0087 | −0.0057 | −0.0074 | +0.0049 |
| 2 (large) | 3.43% | 72 | 3.47% | 6.02% | 5.93% | 3.69% | 2.97% | −0.0079 | −0.0074 | +0.0143 | +0.0074 |
| 29 (large) | 3.56% | 74 | 3.41% | 3.83% | 4.05% | 5.81% | 3.01% | −0.0032 | −0.0021 | −0.0088 | +0.0021 |
| 11 (large) | 3.59% | 75 | 3.66% | 1.65% | 1.61% | 1.80% | 2.88% | +0.0029 | +0.0035 | +0.0026 | +0.0006 |
| 18 (large) | 3.71% | 77 | 3.82% | 1.53% | 1.46% | 1.74% | 2.95% | +0.0024 | +0.0026 | +0.0029 | +0.0007 |
| 0 (large) | 3.73% | 78 | 3.65% | 4.19% | 4.57% | 2.27% | 3.00% | −0.0043 | −0.0032 | +0.0090 | +0.0034 |
| 28 (large) | 3.94% | 82 | 3.95% | 3.07% | 3.41% | 1.81% | 2.92% | +0.0005 | +0.0021 | +0.0072 | +0.0005 |
| 20 (large) | 3.98% | 83 | 3.99% | 1.58% | 1.59% | 1.89% | 2.80% | +0.0018 | +0.0022 | +0.0017 | +0.0005 |
| 13 (large) | 4.16% | 87 | 4.12% | 3.26% | 4.02% | 5.12% | 2.96% | +0.0014 | +0.0007 | −0.0052 | +0.0098 |
| 17 (large) | 4.17% | 87 | 4.24% | 2.23% | 2.16% | 3.48% | 2.93% | +0.0086 | +0.0126 | +0.0026 | +0.0087 |
| 24 (large) | 4.84% | 101 | 5.04% | 3.84% | 4.08% | 2.64% | 2.89% | +0.0010 | +0.0028 | +0.0108 | +0.0105 |

Figure: `figures/appendix/overnight_small_clusters.pdf` (per-cluster gap vs examples relative to RAND).

### B. Gaps as equivalent data

Anchors: RAND at F (mean of 5 seeds) and FULL at 5×F (seed 0 only). Main loss: RAND 0.8573 (seed sd 0.0005), FULL 0.8256, so b = 0.0137 per doubling of data. Cluster-balanced loss: RAND 0.9355 (sd 0.0010), FULL 0.8975, b = 0.0164. Equivalent data = the amount RAND would need for the method's loss, as a multiple of F, assuming a fixed change per doubling between and beyond the anchors.

**Seed noise in the same units:** RAND's own seed sd is worth a factor of 1.026 in data (main loss) and 1.042 (cluster-balanced): one seed standard deviation of RAND is worth about 3% / 4% more or less data.

**Extrapolation:** every method at or above RAND maps to F or below, outside the two anchors (F and 5F); only better-than-RAND gaps are interpolated. On the main loss 16 of 16 methods are extrapolated; on the cluster-balanced loss 12 of 16. FULL is a single seed, so b itself carries RAND's and FULL's seed noise (one RAND sd moves b by about 2%).

| Method | Seeds | Main gap | Equivalent data (seed range) | Cluster-bal. gap | Equivalent data (seed range) |
|---|---|---|---|---|---|
| T-EXCESS | 3 | +0.0000 | 1.00×F (0.96–1.04) | −0.0011 | 1.05×F (0.97–1.11) (interp.) |
| T-LEARN | 5 | +0.0000 | 1.00×F (0.95–1.06) | −0.0030 | 1.14×F (1.09–1.22) (interp.) |
| UNIF | 5 | +0.0012 | 0.94×F (0.90–0.98) | +0.0010 | 0.96×F (0.88–1.04) |
| HIGH-LOSS | 3 | +0.0014 | 0.93×F (0.91–0.96) | +0.0002 | 0.99×F (0.92–1.05) |
| WC-Count | 5 | +0.0016 | 0.92×F (0.88–0.96) | −0.0009 | 1.04×F (1.00–1.10) (interp.) |
| WC-Adam | 3 | +0.0016 | 0.92×F (0.89–0.95) | −0.0008 | 1.03×F (0.96–1.09) (interp.) |
| GOLD-ref | 3 | +0.0016 | 0.92×F (0.89–0.95) | +0.0017 | 0.93×F (0.87–0.98) |
| GOLD-solve | 3 | +0.0031 | 0.85×F (0.85–0.86) | +0.0024 | 0.90×F (0.86–0.94) |
| LP-abs | 3 | +0.0040 | 0.82×F (0.79–0.83) | +0.0027 | 0.89×F (0.84–0.92) |
| STATIC-E2H | 3 | +0.0043 | 0.81×F (0.80–0.81) | +0.0031 | 0.88×F (0.84–0.92) |
| LP-rel | 5 | +0.0047 | 0.79×F (0.76–0.82) | +0.0043 | 0.83×F (0.79–0.88) |
| LP-solve | 3 | +0.0053 | 0.76×F (0.74–0.78) | +0.0051 | 0.81×F (0.76–0.84) |
| T-LLM-BLIND | 3 | +0.0056 | 0.75×F (0.72–0.81) | +0.0074 | 0.73×F (0.65–0.83) |
| T-LLM-SHUFFLED | 3 | +0.0083 | 0.66×F (0.57–0.84) | +0.0109 | 0.63×F (0.53–0.79) |
| T-LLM | 3 | +0.0099 | 0.61×F (0.57–0.67) | +0.0121 | 0.60×F (0.53–0.65) |
| MID-PPL | 3 | +0.0167 | 0.43×F (0.42–0.43) | +0.0213 | 0.41×F (0.39–0.42) |

**Other runs considered as anchors (none usable):** the M2 tuning runs at half budget (`tune-lr4e-4` etc., RAND at 0.5×F with the same LR) measured their loss on the dev split, not the held-out set, and no RAND run at F was measured on dev, so they can't be put on this scale; the mid-run evals of RAND and FULL are not runs with a smaller budget (the LR hasn't decayed there, analysis A); the secondary-budget, τ-sensitivity and M5 runs are not RAND (or not LoRA).

**Proposal (not run):** RAND at 0.5×F on the held-out set, seeds 0–2. It adds a third anchor below F, where every worse-than-RAND method lands, and tests the fixed-per-doubling assumption there. Estimate: about half of a RAND run's training (≈ 4 of 8 GPU-min) plus the same measurement and generation evals (≈ 5–6 min), so ≈ 10 min per seed, ≈ 0.5 GPU-h for 3 seeds. Optional: 0.25×F as well (≈ 0.4 GPU-h).

