# Follow-ups after Exp 3, Dec 6 2026 (afternoon batch)

Everything here is a follow-up after Exp 3 and exploratory. The queue section below was written
while the queue ran (it started at 15:21 with item 6); the rest is added when the batch is done.

## Power outage at 16:44: damage check

The power went out at 16:44:31 (the last entry of that boot in the system journal; no shutdown
messages). The machine booted again at 16:53:43. The check below ran at 17:52–18:20 and was read-only:
nothing was moved, deleted or rewritten. The fresh sets were rebuilt into the scratchpad for comparison.

**What was running.**
- **The GPU queue** (tmux session `followups`) was in item 2's first training run, PRETRAIN-T on the
  main pool, seed 5 (started 16:35:19).
  - That run had reached step 145, 85% of the budget, with rounds 1–6 measured and a round-6
    checkpoint, when it stopped. Its last write was at 16:44:32.
  - Every earlier job was finished and recorded as ok in `logs/followups/state.json`: item 6 (3 runs and
    their scoring), item 1 (all 10 scoring jobs) and PRETRAIN-T's smoke test.
- **The three background tasks named in the outage notice** (bo6av4pms, bnwb90duf, bn8wx9g7m) were only
  log watchers (`tail -F` on the queue log). They did no work, so nothing was lost with them.

**Nothing of ours is running.** After the reboot there is no tmux server, no python or vLLM process of
ours, and `nvidia-smi` lists only desktop apps (KWin, VS Code).

**Git: intact.**
- `git fsck --full` finds no errors; it lists only 2 dangling blobs, which are harmless leftovers from
  earlier staging.
- There are no `.git/*.lock` files.
- HEAD is 4b1765f, and it is on the remote (`git ls-remote` shows origin/main at 4b1765f).
- The only modified tracked file is `src/curiosity/selectors/registry.py`, the intended 5-line edit
  (3 new selectors); its diff is intact. Everything else from this afternoon is untracked and
  uncommitted, as planned.

**Runs dated today (27 directories).** Checked for each:
- `summary.json` parses;
- every `.jsonl` parses to its last line and ends with a newline;
- the final adapter loads, is finite, and its 224 tensors match a freshly built LoRA model;
- the charged FLOPs reach the budget, and the logged steps and examples match the summary;
- a final eval exists, and no checkpoint is left.

Results:
- **Complete: 26.**
  - Last night's 21 runs and its junk20 smoke test.
  - This afternoon's RAND at 0.5F, seeds 0–2.
  - PRETRAIN-T's smoke test.
- **Incomplete: 1**, `runs/20261206_fu-main_pretrain-t_s5`: no `summary.json`, no final adapter, and a
  round-6 checkpoint. It must be rerun from scratch.

**Files written since 14:30 (121, outside `runs/`).**
- None is empty or cut off: every Python file compiles; every JSON, YAML and CSV parses and ends with a
  newline; every npz loads with finite values; every parquet file reads.
- The new code, configs, fit files, MIX-T and RAND-short files, results, and this report as it stood are
  all intact.

**Fresh test sets.**
- **Intact.** Both files have the right counts (2,000 natural-mix; 3,200 balanced, 100 per cluster),
  and their SHA-1 hashes match the ones recorded in `data/fresh_tests/manifest.json` when they were
  written at 15:34, 70 minutes before the outage.
- **But a rebuild with the same seed does not reproduce them byte for byte.**
  - The rebuild, made into the scratchpad, has different hashes.
  - It differs only in 3 code clusters (0, 4 and 24): 61 of the 2,000 natural-mix examples and 123 of
    the 3,200 balanced ones. All other clusters are identical, as are the per-cluster counts.
  - Every step reproduces except the KodCode filter:
    - the Tulu draws and the decontamination counts are identical;
    - all 343 differing examples land in the same cluster when re-embedded.
  - The one step that is not deterministic is the KodCode filter, which keeps a problem only if its
    reference solution passes its unit tests in the sandbox within 10 s.
    - The 497 KodCode examples in the sets all pass 3 re-checks, so the difference must come from
      problems rejected in one build and accepted in the other.
    - The most likely reason is the 10-s timeout under load: the first build ran next to a training
      run, the rebuild on an idle machine. I can't show it directly, because the builder didn't log
      each candidate's result.
    - Accepting or rejecting one KodCode problem changes a cluster's candidate list, and the random
      draw within that cluster then picks differently.
  - This is a property of the build, not damage from the outage. The main pool's own build used the
    same filter.
- **Scored on them before the outage:** 24 adapters.
  - Item 6: RAND at 0.5F seeds 0–2, plus FULL.
  - Item 1: RAND and T-LEARN, seeds 0–9.
  - The 24 score files are valid: each parses, matches its per-example arrays in
    `cache/followup_scores/`, and records the fresh-set hashes it was scored on, which equal the current
    files'.

**Older results: intact.** All 175 run directories with a `summary.json` parse, and so do their configs.
Last night's 21 runs are all among the complete ones above. Git shows no change to any tracked file
except `registry.py`. One old directory has no summary: `runs/20261203_mvp-fastdev_wc-adam_s0`, a
smoke test from Dec 3 untouched since 00:26 that night. It predates the outage and was left alone.

**Tests:** 155 passed, 24 skipped (the GPU tests, as usual).

**Lost and to redo:** the PRETRAIN-T seed 5 run (85% done, about 14 GPU-minutes). Nothing else.

**Decision on the fresh sets (yours, 18:05).**
- **Primary:** the original sets in `data/fresh_tests/`, with their 24 scores, whatever the rebuild
  shows. The rebuild-and-rescore rule was meant for outage damage, and these files are intact.
- **Robustness check:** the rebuild is kept next to them in `data/fresh_tests_rebuild/`, with its own
  manifest, hashes and build log. Item 1's 20 adapters are also scored on it, queued as item 1R after
  item 5 and before item 7.
- **Rule fixed before seeing anything:** if item 1's verdict differs on the rebuild, both are reported
  and the result is called fragile.

**Reproducibility note** (for the report, and later for the paper's reproducibility notes):
- The test sets and the main pool are defined by their saved files and example lists, not by rerunning
  their builders.
- A fresh rebuild can differ slightly. The KodCode filter keeps a problem only if its reference
  solution passes its unit tests in the sandbox within 10 s, and that depends on machine load.
- The example lists and file hashes are committed in `results/followups/example_lists/`
  (`scripts/followup_example_lists.py`): both versions of the fresh sets, and the main pool's pool,
  probes, eval, dev and held-out KodCode splits. Every hash was re-checked against its manifest.

**Cleanup and restart (18:05–18:18).**
- **Incomplete run:** `runs/20261206_fu-main_pretrain-t_s5` moved to `runs/_incomplete_poweroutage/`,
  not deleted.
- **Restart-safe queue.** `scripts/followup_queue.py` was rewritten; its docstring has the rules.
  - **Done marker:** a training run counts as done only once the queue has written its marker. That
    happens after the process exits cleanly and the run passes the damage check's tests (summary,
    every `.jsonl` to its last line, adapter loads with the reference adapter's tensors, FLOPs reach
    the budget, steps and examples match). The queue then syncs every file to disk and writes
    `DONE.json` (temporary file, fsync, rename), listing every file's size and SHA-1.
  - **On (re)start:** the queue re-checks every job. A run with a valid marker is skipped. Any other
    run directory moves to `runs/_incomplete/`, and the run starts again from scratch with the same
    seed; the queue never lets the training loop resume from its checkpoint.
  - **Interruptions:** a job left "running" by an outage is rerun and not counted as a failure. A
    real failure is retried once.
  - **Score files:** written the same way (temporary file, fsync, rename; the JSON last). They count
    only if the JSON matches its per-example arrays. The scorer also refuses set files that don't
    match their manifest's hashes.
- **Tested before launching:** `tests/test_followup_queue.py`, 3 tests with a fake trainer:
  - the queue and its running job are SIGKILLed mid-run, as in an outage, and the queue is restarted.
    The finished run is not rerun; the interrupted one is moved aside and rerun once from scratch
    (it never sees its checkpoint); the job that depends on it then runs;
  - a file changed after its marker is caught, and that run alone is redone;
  - a run that fails its check gets no marker, and the jobs that depend on it are skipped.
- **Full suite:** 158 passed, 24 skipped.
- **Item 6's three finished runs** got their markers after passing the same check (they predate the
  markers).
- **Dry run on the real state:** 15 finished jobs skipped as done and verified (item 6, item 1, the
  smoke test); first job to run: PRETRAIN-T seed 5.
- **Restarted at 18:17:57** in tmux `followups`, new PID 28662. PRETRAIN-T seed 5 is rerunning from
  scratch. The state file from before the restart is kept as
  `logs/followups/state_before_outage_restart.json`.

## Summary

(written when the batch is done)

## Queue

- **Script:** `scripts/followup_queue.py`, launched by `scripts/followup_queue.sh` in the tmux session
  `followups`.
  - Queue PID: 167882 until the outage; after the restart at 18:17:57, 28662 (always in
    `logs/followups/queue.pid`).
  - One GPU job at a time.
- **Job list:** `logs/followups/jobs.json`, written by `scripts/followup_jobs.py`.
  - The queue re-reads it before every job. Items were added as their code passed its tests.
  - The file is replaced atomically, never edited in place.
- **Stop after the current job:** `touch logs/followups/STOP`
- **Stop now:** `kill $(cat logs/followups/queue.pid)`. This terminates the current job's process group
  and marks the job incomplete.
- **Hard timeout per job:** 2 × its expected time + 5 min. On timeout the job gets SIGTERM, then
  SIGKILL 30 s later.
- **Incomplete or crashed runs** (restart-safe version from 18:17; see the outage section):
  - a run counts only with a valid done marker (`DONE.json`);
  - any other run directory moves to `runs/_incomplete/`, and it is excluded from all results;
  - the run is rerun from scratch, never resumed from a checkpoint;
  - a real failure is retried once, while an interruption by an outage is not counted as a failure.
- **Status:** `logs/followups/queue.log` (events) and `logs/followups/state.json` (one record per job).
- **Expected times:**
  - a training run at F: 810 s (last night's RAND/T-LEARN runs took 763–810 s);
  - RAND at 0.5F: 600 s;
  - scoring: 150 s per adapter on both fresh sets.
- **Order:** item 6 first (it needed no new code), then the plan's priority order 1, 2, 3, 4, 5, 7.
  - Each new sampler gets a 2-minute smoke test (`--fast-dev-run`) before its runs.
  - Each item's runs wait for that smoke test to pass.

Queue as of 15:36, when the fresh test sets were ready and every item had been added. The estimates were written before any scoring job ran:

| Order | Item | What | Jobs | Estimated GPU time (h) |
|---|---|---|---|---|
| 1 | 6 | RAND at 0.5F, seeds 0-2 (+ scoring them and FULL on the fresh sets) | 4 | 0.70 |
| 2 | 1 | score RAND and T-LEARN seeds 0-9 on the fresh sets (20 adapters) | 10 | 1.02 |
| 3 | 2 | PRETRAIN-T, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 4 | 3 | PRETRAIN-T, junk20, seeds 0-4 (+ smoke test, scoring; junk20 RAND/T-LEARN/UNIF scored too) | 8 | 2.08 |
| 5 | 4 | MIX-T, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 6 | 5 | RAND-short, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 7 | 7 | score every other saved main-pool adapter on the fresh sets | 36 | 4.45 |
| | | **total** | 79 | **12.54** |

The queue started at 15:21, so at these estimates it ends around 04:00 on Dec 7. Item 7 is last and is the first thing to drop if the GPU is needed back.

Queue after the outage restart (18:17), with item 1R added between items 5 and 7. The totals
include the jobs already done:

| Order | Item | What | Jobs | Estimated GPU time (h) |
|---|---|---|---|---|
| 1 | 6 | RAND at 0.5F, seeds 0-2 (+ scoring them and FULL on the fresh sets) | 4 | 0.70 |
| 2 | 1 | score RAND and T-LEARN seeds 0-9 on the fresh sets (20 adapters) | 10 | 1.02 |
| 3 | 2 | PRETRAIN-T, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 4 | 3 | PRETRAIN-T, junk20, seeds 0-4 (+ smoke test, scoring; junk20 RAND/T-LEARN/UNIF scored too) | 8 | 2.08 |
| 5 | 4 | MIX-T, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 6 | 5 | RAND-short, main pool, seeds 5-9 (+ smoke test, scoring) | 7 | 1.43 |
| 7 | 1R | item 1's 20 adapters on the rebuilt fresh sets (robustness check; originals stay primary) | 10 | 1.00 |
| 8 | 7 | score every other saved main-pool adapter on the fresh sets | 36 | 4.45 |
| | | **total** | 89 | **13.54** |

Measured so far:
- training: RAND at 0.5F took 564–592 s;
- scoring: about 100 s per adapter, plus 45 s for the old-set check (estimated 150 s).

What was left at the restart is about 8.7 h at measured speeds, so the queue should end around
03:00 on Dec 7.

**Scope change at about 20:15 (the user's decision; decision 42).** Items 3, 4 and 7 were removed:
PRETRAIN-T and MIX-T depend on logs or mixes from earlier runs on this same pool, so even a win would not
generalize. The user made this decision before seeing any result from items 2–4 (their words).

- **Already done:** item 2 had finished at 19:35, and it is reported by its pre-set rule as a follow-up.
- **Stopping the item-3 run (20:20:38):**
  1. The job list was swapped (atomic replace) for one without items 3, 4 and 7.
  2. The STOP file was created.
  3. The queue was sent SIGTERM, which stopped the running job. That was junk20 PRETRAIN-T seed 3, 19 s
     after it started; its directory moved to `runs/_incomplete/`, and it was not retried.
- **Restarted (20:20:50, PID 101548)** with item 5 first, then item 1R. A FINISH file is in place, so the
  queue exits by itself after the last job.

**Added at about 20:35 (the user's request; post hoc, labeled so): WC-ONCE.** This is a real-run version
of the ablation's "round-1 scores forever" finding.
- **The method:** identical to WC-Count (same uniform warmup, round 1, rank-normalize, τ, ε), except that
  it measures WC-Count on every cluster only at round 1. That round is charged as usual, and its scores
  are kept for the rest of the run.
- **No change to the loop or to WC-Count's code.**
  - `WCOnce` is a subclass in `selectors/followups.py`. From round 2 on it asks the loop to probe an empty
    list of clusters (the mechanism T-LEARN uses for its subset), so nothing more is measured or charged.
  - The mix is re-formed from the round-1 scores over the clusters still active.
  - Config: `configs/fu-main/wc-once.yaml`, which is `configs/exp1a/wc-count.yaml` with only `exp` and
    `method` changed.
  - 4 new unit tests; full suite 162 passed, 24 skipped.
- **Runs:** main pool, seeds 0–4, paired with the existing WC-Count, T-LEARN and RAND runs. A smoke test
  goes first.
- **Scoring:** the old held-out set (each run's own end-of-run eval, as in the main table) and the fresh
  sets.
  - WC-Count's own seed 0–4 adapters are scored on the fresh sets too, because the comparison needs them.
    That is 5 adapters from the cancelled item 7.
- **Queue position:** after item 5 (RAND-short) and before item 1R.
- **Pre-set reading** (fixed before any WC-ONCE score):
  - If the mean paired difference WC-ONCE − WC-Count over seeds 0–4 lies within ±0.0005 on both losses,
    the report says that measuring once chooses as well as measuring every round.
  - It is applied on the batch's primary sets (main loss: fresh natural-mix set; cluster-balanced loss:
    balanced set). The same check on the old held-out set is reported alongside; if the two disagree,
    the report says so.
  - Also reported: its overhead, and k/n seeds against WC-Count, T-LEARN and RAND on both losses.

**Added at about 22:55 (the user's request; post hoc, labeled so): SHORT-N and RAND-STEPS.** Queued after
WC-ONCE and item 1R, under the same queue rules. **The GPU must be completely free by 09:00 on Dec 7.**
- **The deadline is enforced by a watchdog** (`scripts/followup_deadline.sh`, tmux session `deadline`). It
  never touches the queue's code:
  - at 08:30 it creates the STOP file, so no new job starts;
  - at 08:50 it sends the queue SIGTERM, which stops any running job and marks it incomplete;
  - it exits as soon as the queue has exited.
- **Why RAND-STEPS runs:** its condition is met. RAND-short took 11.8% more optimizer steps than RAND
  (174.8 vs 156.4 on seeds 5–9; 10–14% per seed), above the 5% threshold.
  - The batch is fixed in examples: 64 per step.
- **GPU estimates (written before launching):**

| Item | What | Jobs | Estimate |
|---|---|---|---|
| SN: SHORT-N | RAND-short's sampler, stopped at RAND's example count on the same seed (9,886–10,081 examples; about 90% of F's tokens), seeds 5–9; per-seed configs `configs/fu-shortn/` | 2-min smoke test, 5 runs at about 13 min, scoring 5 adapters (about 10 min) | about 1.3 GPU-h |
| RS: RAND-STEPS | RAND at F with 57–58 examples per step instead of 64, so its 174–175 steps match RAND-short's 174–176 on the same seed (nothing else changed), seeds 5–9; per-seed configs `configs/fu-steps/` | 2-min smoke test, 5 runs at about 13.5 min, scoring 5 adapters (about 10 min) | about 1.35 GPU-h |

- **When things end:** item 1R should end around 23:50 (it was still to run when these were added), so the
  queue should end around 02:30. That leaves 6.5 h before the deadline.
- **Readings, fixed before the runs** (main loss, fresh natural-mix set; the topic-balanced loss is reported
  too):
  - **SHORT-N − RAND:**
    - mean below −0.0005 and lower on at least 4/5 seeds: short examples are worth more each;
    - mean above +0.0005 and higher on at least 4/5 seeds: long examples are worth more each, and RAND-short
      wins only by fitting more in;
    - otherwise: the number of examples is what counts.
  - **RAND-STEPS − RAND-short:** if within ±0.0005 (mean paired difference), RAND-short's gain is explained
    by more optimizer steps.

**Added at about 00:40 on Dec 7 (the user's request; post hoc, labeled so): C and E2.** Queued after
RAND-STEPS, in this order, under the same queue rules and the same 09:00 deadline.
- **C, RAND-short on junk20, seeds 0–4.** Junk runs' shared settings (`configs/fu-junk20/rand-short.yaml`).
  - **Tilt:** the same rule as on the main pool, so λ is matched to T-LEARN's junk20 mean length
    (440.1 tokens, seeds 0–4). λ = 0.000616 per token gives 436.8–442.8 tokens on the run seeds; the
    main-pool λ would give 434.5 (`results/followups/rand_short_lambda_junk20.json`).
  - **Metric:** the junk test's clean held-out loss, from each run's own end-of-run eval (no fresh scoring).
  - **Readings, fixed before its runs** (T-LEARN − RAND-short, same seed):
    - T-LEARN lower on at least 4/5 seeds and by more than 0.0005 on average: T-LEARN's junk win goes
      beyond length;
    - mean within ±0.0005: T-LEARN's junk win is matched by length;
    - RAND-short lower by more than 0.0005 on average: length alone does better than T-LEARN.
    - Also reported: RAND-short vs RAND and vs UNIF, and its training share per junk type.
- **E2, does WC-Count have a built-in length pull?** (`scripts/followup_e2_wc_length.py`)
  - **Setup:** for seeds 0 and 1, train exactly as the Exp 1a WC-Count runs did, up to their round-1
    measurement (1/8 of F, the same uniform warmup), and keep the adapter and optimizer state
    (`cache/e2_wc_length/`).
  - **Measurement:** WC-Count per cluster on its 4 WC probes, with each reply cut to 64, 128 and 256 tokens
    (the prompt unchanged) and uncut. A probe whose reply is shorter than the cut is dropped at that
    length, and the count kept is reported.
  - **Check:** the uncut values must reproduce the logged round-1 WC-Count of the same seed.
  - **Readings, fixed before the runs:**
    - within clusters: WC-Count at 256 tokens lower than at 64 tokens in at least 75% of clusters means a
      built-in pull toward short text;
    - across clusters at 128 tokens: a rank correlation with the uncut ranking of at least 0.5 means mostly
      content; at most 0.2 means mostly length; in between, mixed.
- **GPU estimates (written before launching):**

| Item | Jobs | Estimate |
|---|---|---|
| C: RAND-short on junk20 | smoke test, 5 runs at about 14.5 min (junk runs took 832–874 s) | about 1.25 GPU-h |
| E2: WC-Count length pull | 2 jobs, about 6 min each (training to 1/8 of F, plus 4 WC passes over 34 clusters) | about 0.2 GPU-h |

- **Expected end:** about 04:00, five hours before the deadline.

## Prep (CPU)

### P1. Fresh test sets

Built by `scripts/followup_fresh_sets.py` in 11.4 min on the CPU, into `data/fresh_tests/` (data, not
committed; sizes, sources and file hashes are in its `manifest.json`).

- **Same draw, filters and decontamination as the main pool.**
  - The candidates come from a line-for-line copy of the pool's own universe draw (`pool.draw_universe`),
    with a new data seed (20261206):
    - Tulu sources get quotas in proportion to their size, minus the dropped ones;
    - KodCode gets 10% (easy/medium, reference solution passes in our sandbox);
    - each example must fit 1,024 tokens and have a non-empty reply;
    - the same 13-gram decontamination against the benchmarks and the GSM8K-train dev problems
      removed 48 candidates.
  - 12,000 candidates in all.
- **Disjoint:**
  - A candidate is skipped if its first user message matches any of 59,554 used prompts. These are every
    record of the main pool's universe (pool, probes, dev, old held-out set, planted-cluster sources and
    the unused hold-out), plus every example in the main and junk20 pool files (including the held-out
    KodCode problems).
  - The two new sets share no examples with each other.
  - Checked afterwards: no ID overlap with each other, the pool or the old held-out set.
- **Clusters:**
  - Each candidate goes to the nearest existing k-means centroid, on its bge-small embedding (computed
    on the CPU, since the GPU was busy).
  - Check: the old held-out set, embedded the same way, lands in its stored cluster for all 2,000 examples.
- **(a) Fresh natural-mix set:** 2,000 examples, stratified by cluster in proportion to the pool. This is the
  old held-out set's rule, so the per-cluster counts are identical to the old set's (36–101 per cluster).
  - Mean length: 474.6 tokens (old set: 481.6).
  - KodCode: 10.2% (old set: 10.2%).
- **(b) Balanced companion set:** 100 per real cluster, 3,200 in all, from the remaining candidates.
  - Every cluster reached 100; the smallest had 213 candidates.
  - Mean length: 488.4 tokens.

### P2. New samplers

Code: `src/curiosity/selectors/followups.py` (new) and 3 new entries in `selectors/registry.py`. No
existing method's code changed. Unit tests: `tests/test_followups.py` (13 tests). The full suite passes:
155 passed, 24 GPU tests skipped as usual. Each sampler also passed a 2-minute smoke run in the queue
before its runs.

None of the three measures anything during a run. As with RAND and UNIF, the per-round probe losses the
loop takes are logging only, so the charged overhead is ~0.

- **PRETRAIN-T:** the pre-set ablation pick.
  - **The fitted teacher:** ridge regression (alpha 1, standardized features; `ridge_fit`'s formula),
    fitted before the run. Built by `scripts/followup_fit_pretrain_t.py`, which reuses last night's replay
    code (`load_run`, `features`).
  - **Inputs:** the free inputs only, i.e. the cluster's 32-dim topic PCA, the budget used and the share of
    its examples left.
  - **Target:** the WC-Count score each logged WC-Count run measured, at rounds 1–7, for every active
    cluster.
  - **The mix:** each round it predicts every cluster's score and mixes exactly as T-LEARN does: same
    rounds and uniform warmup, rank-normalize, softmax τ = 0.5, ε = 0.1.
  - **Main-pool fit:** all 5 main-pool WC-Count runs of the frozen protocol (Exp 1a, seeds 0–4; 1,190
    pairs).
    - Conservative reading of "all existing main-pool WC-Count logs": the same runs as last night's
      replay.
    - The τ-sensitivity, secondary-budget and full-fine-tuning WC-Count runs use other settings, so they
      were left out.
    - No seed 5–9 run exists for WC-Count.
  - **junk20 seed k:** fitted on the junk20 WC-Count runs of the other 4 seeds (1,036 pairs each). Each
    seed has its own config, `configs/fu-junk20/pretrain-t-s<k>.yaml`; a test checks that k is not among
    its fit's seeds.
- **MIX-T** (item 4, cancelled for scope; code and mix file kept, unused): T-LEARN's average
  training share per cluster, as a fixed mix.
  - The share is computed over its main-pool seeds 0–4: examples trained per cluster over the whole run,
    from `selection.jsonl`.
  - All 34 clusters, NOISE and REPEAT included.
  - Random unused examples within each cluster; no measuring; full budget F.
  - **One-time cost:** the five T-LEARN runs it comes from, 5.0 F of charged FLOPs and 0.93 GPU-hours
    (1.03 h wall-clock). File: `results/followups/mix_t_shares.json`.
- **RAND-short:** random sampling tilted toward shorter examples.
  - **Tilt rule:** examples are drawn one after another without replacement, each with probability
    proportional to exp(−λ × its length in tokens), and trained in that order until F is spent.
    - Length counts prompt plus reply, as the FLOPs do.
    - Implementation: each example's key is −λ·length plus Gumbel noise, sorted.
  - **Choosing λ:** set by bisection so that, simulating the draw with budget F (20 simulated draws,
    seeds 100–119, not the run seeds), the mean length of the trained examples equals T-LEARN's.
    - T-LEARN's mean length is 434.5 tokens over its seeds 0–4 (431.4–440.3 per seed).
    - **λ = 0.000701 per token.** A median-length example is 1.4× as likely to be drawn as one at the
      90th length percentile.
  - **Exact effect on the run seeds** (computed with the run's own code):
    - mean length 430.5–436.9 tokens, against RAND's 483.0;
    - about 11,100 examples within F;
    - cluster shares 0.78–1.16× the pool's, a mild side effect of the tilt.
  - File: `results/followups/rand_short_lambda.json`.
- **Configs:** `configs/fu-main/{pretrain-t,mix-t,rand-short}.yaml` and
  `configs/fu-junk20/pretrain-t-s0..4.yaml`, written by `scripts/followup_configs.py`. They copy every
  shared setting from `configs/exp1a/rand.yaml` or `configs/junk20/rand.yaml` (LR, budget F, rounds,
  τ, ε, evaluation); a test checks this.


### P3. Which clusters does T-LEARN over-weight? (CPU, logged numbers)

`scripts/followup_p3_overweight.py` → `results/followups/p3_overweight.{md,csv}` (full 34-cluster table).

**Definitions, fixed before looking.**
- **Training share:** a cluster's share of all examples a run trained on (`selection.jsonl`). Main pool,
  seeds 0–4.
- **Over-weighted:** T-LEARN's mean share is at least 1.5× the reference's; under-weighted: at most
  1/1.5.
- **Same across seeds:** in how many of the 5 seeds the same-seed ratio is ≥ 1.5. Also, how well the
  seeds agree on the per-cluster ratios: the mean pairwise rank correlation (Spearman) across the 34
  clusters.
- **Small:** the 11 real clusters with the smallest pool share, as in last night's analysis C.
- **Contribution of a cluster to the cluster-balanced gain:** its loss gap to RAND divided by 32. The
  32 contributions add up to the cluster-balanced gap.

**Against RAND: six over-weighted clusters, the same ones in every seed.**

| Cluster | Pool share | Small | RAND | T-LEARN | × RAND (seeds ≥ 1.5×) | Gap, old set | Gap, balanced set | About |
|---|---|---|---|---|---|---|---|---|
| 7 | 1.8% | yes | 1.7% | 5.8% | 3.34 (5/5) | −0.024 | −0.024 | medical, scientific and AI-domain tasks (classification, abstract writing, question generation) |
| 3 | 2.2% | yes | 2.1% | 4.9% | 2.26 (5/5) | −0.020 | −0.032 | does a premise entail a hypothesis (natural-language inference) |
| 9 | 1.7% | yes | 1.7% | 3.0% | 1.75 (5/5) | −0.009 | −0.007 | SQL databases and queries |
| 2 | 3.4% | | 3.5% | 6.0% | 1.74 (5/5) | −0.008 | −0.004 | classifying language, translating, judging sentence validity (FLAN-style tasks) |
| 14 | 3.3% | | 3.2% | 5.3% | 1.65 (5/5) | −0.009 | −0.011 | general-information questions (history, society, education) |
| 1 | 2.1% | yes | 2.0% | 3.3% | 1.62 (4/5) | +0.001 | −0.001 | everyday word problems (nutrition, distribution, yields) |

- **Same across seeds:** yes.
  - Five of the six reach 1.5× in all 5 seeds; cluster 1 in 4 of 5.
  - The seeds agree closely on which clusters get more and which less: a mean rank correlation of 0.89
    across the 34 clusters.
  - Two more small clusters sit just under the threshold and also gain a lot: 12 (1.43×, −0.017 on the
    old set) and 22 (1.38×, −0.011).
- **What they are about:** mostly short NLP-style tasks. These are classification, inference, extraction
  and question generation, plus SQL and general questions. The sample prompts in the results file show
  the FLAN-style "task definition" format.
- **Under-weighted** (at most 1/1.5 of RAND's share): seven clusters, almost all mathematical:
  - algebra and calculus (16);
  - mixed math and logic (31);
  - geometry and design problems (11);
  - optimization and budget problems (18);
  - probability and statistics (20);
  - scheduling and cost arithmetic (8);
  - "diverse tasks testing language, structure and formatting" (17).

  Only one of them (16) is small. Their losses get a little worse, by +0.001 to +0.009 each; together
  that is +0.0008 of the cluster-balanced gap on the old set, and +0.0007 on the balanced set.
- **Are they the small clusters behind the cluster-balanced gain?** Largely, yes.
  - Four of the six over-weighted clusters are small.
  - Together, the six contribute −0.0022 of T-LEARN's −0.0030 cluster-balanced gap on the old set,
    and −0.0025 of −0.0032 on the fresh balanced set.
  - The two biggest single gains are both small clusters, 7 and 3. Their gains hold on the fresh
    balanced set (−0.024 and −0.032), where each cluster has 100 test examples instead of 37 and 45.
- **Against WC-Count: nothing differs.**
  - No cluster gets 1.5× WC-Count's share; T-LEARN's shares are 0.81–1.28× WC-Count's.
  - The seeds' ratios agree poorly (0.33), as expected when the ratios are all near 1, i.e. mostly noise.
  - So T-LEARN's mix is essentially WC-Count's mix, and its examples are just as short (434.5 vs
    433.6 tokens; RAND: 483.8). On the old set, its larger cluster-balanced gain (−0.0030 vs WC-Count's
    −0.0009) therefore can't come from the mix or the length.
  - What differs is the amount of training: T-LEARN trains on 12% more examples (10,592 vs 9,476),
    because its measuring costs 4.75% of F instead of WC-Count's 15.0% (`results/followups/per_run.csv`).
  - Against RAND, both the mix and the length differ. Item 5 (RAND-short) tests the length alone. Item 4
    (MIX-T, the mix alone) was cancelled for scope.


## Results so far (written while the queue runs; the final write-up comes when the batch is done)

### Item 1. T-LEARN vs RAND on the fresh sets: the pre-set confirmation

**Pre-set rule:** T-LEARN beats RAND on the cluster-balanced loss if it is lower on all 5 new seeds (5–9),
on the balanced set. **Result: lower on 5/5, mean −0.0040** (per seed −0.0038, −0.0022, −0.0052,
−0.0035, −0.0052). **T-LEARN beats RAND on the cluster-balanced loss.**

| Seeds | Cluster-balanced, balanced set (primary) | Cluster-balanced, fresh natural-mix | Cluster-balanced, old set | Main, fresh natural-mix (primary) | Main, old set |
|---|---|---|---|---|---|
| 5–9 (new) | −0.0040 (5/5 lower) | −0.0037 (5/5) | −0.0033 (5/5) | −0.0000 (3/5) | +0.0003 (2/5) |
| 0–4 (already seen) | −0.0032 (5/5) | −0.0033 (5/5) | −0.0030 (5/5) | +0.0000 (3/5) | +0.0000 (3/5) |

- **Main loss:** no difference, on either set.
- **Robustness check, item 1R: the same verdict.** The same 20 adapters were scored on the rebuilt fresh
  sets (`data/fresh_tests_rebuild/`; they differ from the originals in 61 of 2,000 and 123 of 3,200
  examples, all in 3 code clusters).
  - On the rebuilt balanced set, T-LEARN is again lower than RAND on all 5 new seeds: mean −0.0040
    (−0.0040, −0.0023, −0.0051, −0.0034, −0.0052), against −0.0040 on the original set.
  - The main loss is unchanged: −0.0000, 3/5.
  - Per the rule fixed at 18:05 (report both and call it fragile if the verdicts differ), the result is
    **not fragile**.
  - Tables: `results/followups/results.md`, section "Item 1R".
- **Per-seed table:** `results/followups/item1_per_seed.csv`. Full tables: `results/followups/results.md`.

**Draft figure:** `figures/appendix/followups_tlearn_confirm_draft.{pdf,png}` (`scripts/followup_fig_confirm.py`;
numbers in `results/followups/fig_confirm_data.csv`).
- **What it shows:** the per-seed T-LEARN − RAND gap at column width, with the cluster-balanced loss on top
  and the main loss below.
- **Sets:** seeds 0–4 on the old held-out set (hollow markers, exploratory); seeds 5–9 on the fresh sets
  (filled markers, the pre-set confirmation: balanced set for the cluster-balanced loss, natural-mix set for
  the main loss).
- **Marks:** each group's mean is drawn, with its count of seeds below zero.
- It is a draft, to be finalized after item 5 (item 4 was cancelled for scope).


### Item 2. PRETRAIN-T, main pool, seeds 5–9

**Pre-set rules:** PRETRAIN-T beats RAND on a loss if it is lower on all 5 seeds, on that loss's primary set.
**Both rules are met.**

| PRETRAIN-T minus | Main, fresh natural-mix (primary) | Cluster-balanced, balanced set (primary) | Main, old set | Cluster-balanced, old set |
|---|---|---|---|---|
| RAND | **−0.0018 (5/5 lower): beats RAND** | **−0.0050 (5/5): beats RAND** | −0.0013 (5/5) | −0.0043 (5/5) |
| T-LEARN (no rule) | −0.0017 (5/5) | −0.0010 (5/5) | −0.0016 (5/5) | −0.0010 (5/5) |

- **Main loss:** this is the first selector in the project to beat RAND on the main loss.
  - Per seed, against RAND: −0.0018, −0.0007, −0.0028, −0.0012, −0.0024.
  - Against T-LEARN it is lower on every seed and every set.
- **What it trains on:**
  - its charged overhead is 0.00%, apart from the teacher's few thousand FLOPs per round;
  - 11,112 examples within F (RAND: 9,980; T-LEARN: 10,576);
  - 434.8 tokens per example on average, the same short examples as T-LEARN (RAND: 484.1).
- **Caveats:**
  - Its teacher was fitted on the 5 Exp 1a WC-Count runs. That one-time cost (about 5 F) sits outside the
    budget, like MIX-T's.
  - Part of the main-loss gain may be length or example count rather than which clusters it picks.
    Item 5 (RAND-short) is the matching control: the same mean length by design, about the same number
    of examples, and random clusters.
- **Check:** the scoring job's old-set check on seed 5 reproduced the logged loss exactly (0.855829).


### Item 5. RAND-short, main pool, seeds 5–9

**Pre-set rule** (RAND-short within ±0.0005 of T-LEARN on both losses, mean paired difference over seeds
5–9, primary sets): **not met, because RAND-short is better on the main test.**
- **The plain numbers:** matched on the topic-balanced test (+0.0001); better on the main test (−0.0020,
  5/5).

| RAND-short minus | Main, fresh natural-mix (primary) | Cluster-balanced, balanced set (primary) | Main, old set | Cluster-balanced, old set |
|---|---|---|---|---|
| RAND | −0.0020 (5/5 lower) | −0.0039 (5/5) | −0.0017 (5/5) | −0.0036 (5/5) |
| T-LEARN | −0.0020 (5/5) | +0.0001 (2/5) | −0.0020 (5/5) | −0.0003 (3/5) |

**What the numbers show, stated plainly (no rule; post hoc reading).**
- **Cluster-balanced loss:** random examples tilted to T-LEARN's length reproduce T-LEARN's whole
  cluster-balanced gain over RAND (−0.0039 vs T-LEARN's −0.0040 on the balanced set, seeds 5–9).
- **Main loss:** RAND-short also gains 0.0020 there, which T-LEARN does not.
- **So:** much or all of the confirmed cluster-balanced gain (item 1) can come from training on shorter
  examples, without T-LEARN's choice of clusters.
- **Caveat: the control differs from T-LEARN in two ways, not one.**
  - Its examples are as short as T-LEARN's (433.7 vs 434.9 tokens; RAND 484.1).
  - It also pays no measuring overhead, so it trains on 5% more examples (11,139 vs 10,576; RAND 9,980).
  - So it separates "shorter examples, and more of them" from "which clusters". It does not separate
    length from count.
- **PRETRAIN-T against this control.** PRETRAIN-T trains on the same short examples and about as many
  (434.8 tokens, 11,112 examples).
  - Its main-loss gain over RAND (−0.0018) is about RAND-short's (−0.0020).
  - Its cluster-balanced gain is 0.0011 larger (−0.0050 vs −0.0039).
  - Its extra cluster-balanced gain is the part that its choice of clusters could account for.
- **Check:** the scoring job's old-set check on seed 5 reproduced the logged loss exactly (0.855522).


### WC-ONCE (post hoc): WC-Count measured only at round 1, seeds 0–4

**Pre-set reading:** if WC-ONCE is within ±0.0005 of WC-Count on both losses (primary sets), measuring once
chooses as well as measuring every round. **The condition is not met.** WC-ONCE is *better* than WC-Count
on both losses and every seed, so the statement is not made.

| WC-ONCE minus | Main, fresh natural-mix (primary) | Topic-balanced, balanced set (primary) | Main, old set | Topic-balanced, old set |
|---|---|---|---|---|
| WC-Count | −0.0021 (5/5 lower) | −0.0029 (5/5) | −0.0020 (5/5) | −0.0028 (5/5) |
| T-LEARN | −0.0005 (5/5) | −0.0007 (5/5) | −0.0004 (5/5) | −0.0007 (5/5) |
| RAND | −0.0005 (4/5) | −0.0039 (5/5) | −0.0004 (4/5) | −0.0037 (5/5) |

- **Overhead and training:**
  - charged overhead 2.14% of F (WC-Count 14.96%, T-LEARN 4.75%);
  - 10,946 examples (WC-Count 9,476, T-LEARN 10,592, RAND 9,987);
  - 432.0 tokens per example.
- **Reading (post hoc):** measuring once does better than measuring every round. But this can't separate
  the choice from the budget that measuring less saves: WC-ONCE trains on 16% more examples than WC-Count,
  of the same short length.
- **Consistency with the offline replay:** the replay found that the round-1 scores alone rank the clusters
  almost exactly as the fresh scores do (0.956).
- **Check:** the scoring job's old-set check on seed 0 reproduced the logged loss exactly (0.856082).
  WC-Count's seed 0–4 adapters were scored on the fresh sets for this comparison.

### Item 6. RAND at 0.5F and the equivalent-data view

- **RAND at 0.5F**, seeds 0–2: 564–592 s per run. Main loss on the old set 0.8696 (RAND at F: 0.8573).
- **Analysis B, redone** with three anchors (`results/followups/equiv_data.md`).
  - **Doubling rates agree.** The change per doubling between 0.5F and F is 0.90× the one between F and 5F
    on the main loss, and 0.97× on the cluster-balanced loss. On the fresh sets: 0.91 and 0.96.
  - **Updated in the evening (the user's "one number per method everywhere"):** analysis B now uses every
    method's available seeds, each paired with RAND on the same seed, and RAND at F is the mean of all 10
    RAND seeds (it was seeds 0–4).
    - The only method with more seeds is T-LEARN (10 instead of 5). On the main loss its gap is +0.0001
      instead of +0.00003, and its equivalent data 0.99×F instead of 1.00×F.
    - On the cluster-balanced loss it is −0.0031 instead of −0.0030, and still 1.14×F.
    - Every other conversion moved by less than 0.001×F.
    - The doubling-rate ratios above are the all-seeds values (with seeds 0–4: 0.90 and 0.98; fresh sets
      0.91 and 0.98).
  - So the "fixed change per doubling" assumption holds well over 0.5F–5F.
  - **Conversions barely move:** every method except MID-PPL now converts inside the anchors, and the
    values shift by at most 0.04×F from last night's two-anchor numbers.
- **T-LEARN's cluster-balanced gain as equivalent data, on the balanced set** (`scripts/followup_equiv_tlearn.py`
  → `results/followups/equiv_tlearn.md`):
  - The gain is a lower loss than RAND's, so it converts to more than F, where the F-to-5F segment applies.
    The new anchor enters through the change per doubling, so all three choices are reported:
    - F→5F: 0.0173;
    - 0.5F→F, paired seeds 0–2: 0.0165;
    - a line through all three anchors: 0.0170.

| Seeds | Gap | Equivalent data (F→5F) | (0.5F→F) | (line) | Seed range |
|---|---|---|---|---|---|
| 5–9 (confirmation) | −0.0040 | 1.17×F | 1.18×F | 1.18×F | 1.09–1.23×F |
| 0–4 (already seen) | −0.0032 | 1.14×F | 1.14×F | 1.14×F | 1.05–1.26×F |

  - **Reading:** at the same compute, T-LEARN's cluster-balanced loss matches RAND trained on about 17%
    more data. That holds whichever slope is used.
  - On the main loss its gap is worth exactly 1.00×F (seed range 0.93–1.04×F): no gain.


## Cancelled for scope: items 3, 4 and 7

Cancelled by the user's scope decision (about 20:15; decision 42). There is no analysis and no verdict
for any of them.

- **Item 3, PRETRAIN-T on junk20:** 3 of 5 runs had finished (seeds 0–2).
  - Seed 3 was stopped 19 s in and moved to `runs/_incomplete/`; seed 4 never started.
  - The three finished runs (`runs/20261206_fu-junk20_pretrain-t_s{0,1,2}`, with done markers) are kept
    but were not scored on the fresh sets and not analyzed.
  - Its smoke test ran (ok).
- **Item 4, MIX-T:** no run started.
  - The sampler code (`selectors/followups.py: MixT`) and its mix file
    (`results/followups/mix_t_shares.json`) are kept, unused.
  - So is its config, `configs/fu-main/mix-t.yaml`.
- **Item 7, scoring every other saved main-pool adapter on the fresh sets:** not started.

## Low-priority check: could the sandbox timeout have rejected correct code? (CPU, read-only)

Asked after the outage: the fresh sets' KodCode filter showed that the sandbox's 10-s timeout can
depend on machine load. Could the same timeout have rejected correct code in the solve-rate checks or
the pass-rate evals? `scripts/followup_sandbox_timeouts.py` re-ran the logged code in the sandbox,
niced, beside the running queue; it changed nothing. Files: `results/followups/sandbox_timeouts*.{md,csv}`.

- **KodCode held-out pass-rate eval** (200 problems, every run):
  - 222 timeouts in 29,394 item checks across 163 runs (0.76%), from 16 distinct problems; some time out
    in most runs.
  - 220 of them were re-run 3 times at the same 10 s, and all 660 re-runs timed out again.
  - Up to 3 replies per problem (32 replies, 14 problems) were also re-run with a 60-s limit: 30 still
    time out, and 2 finish in 11 s and 20 s but fail their tests. None passes.
  - The 2 replies not found are from two MVP runs on Dec 2 that kept no generations file; neither is in a
    main comparison.
  - HumanEval+ and MBPP+ ran only in the finalist evals (10 items each here) and had no timeouts.
- **Exp 1b solve-rate checks** (LP-solve and GOLD-solve, code probes):
  - All 2,253 failed code replies in the 6 runs were re-run at 10 s. None passes now: 1,526 fail,
    726 error and 1 times out.
  - Only 1 re-run took more than 5 s.
- **When the checks ran:**
  - The solve checks and evals run inside each run's own process while its training is paused, and the
    queues run one GPU job at a time, so a run's sandbox checks never overlapped its own training.
  - The one known overlap with other heavy CPU work is this afternoon's fresh-set build (15:22–15:34),
    which ran beside RAND at 0.5F seed 0 (eval near 15:30). That run's KodCode eval logged no timeouts
    (`results/followups/sandbox_timeouts_eval.csv` has none from it).
- **Reading:** no sign that the timeout rejected correct model code in the evals or the solve-rate
  checks. Those timeouts are code that is genuinely slow or never finishes.
  - Where the timeout does matter is the data filters, which run *reference* solutions: the pool's and
    the fresh sets' KodCode filters, and the held-out KodCode problems. There, load can change which
    problems get in, as the fresh-set rebuild showed. That is covered by the reproducibility note.
