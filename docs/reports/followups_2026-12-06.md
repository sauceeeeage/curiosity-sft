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
- **MIX-T:** T-LEARN's average training share per cluster, as a fixed mix.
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
