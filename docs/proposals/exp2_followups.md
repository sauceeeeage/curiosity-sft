# Exp 2 follow-ups (added after M6): plan and pre-set reading

**Status:** approved Dec 4, 2026 (STATUS decision 32.2). Everything on this page was fixed **before any follow-up run**. The result is reported whatever it is. All of it is labelled "added after M6".

**Why.**
- In M6, the strict easy-to-hard sort was much worse than every other order: +0.080 target loss, GSM8K −18.
- But that sort did three things at once:
  - it put easy examples first;
  - it bunched domains in time (math first; translation, creative writing and multilingual last);
  - it put all of WC-Count's NOISE examples into the last 2% of training.
- These follow-ups separate the three.

## Runs

All arms replay WC-Count's Exp 1a examples (same seed) from the base model, with the same examples and step sizes as in M6.
- **NOISE and REPEAT spread at random:** in every new arm, the planted NOISE and REPEAT examples (about 280 per run) go to random positions, seeded by the run seed. The real examples are sorted.
- **Code:** `order-*-clean` in `src/curiosity/selectors/replay.py`.
- **Tests:**
  - CPU, `tests/test_replay.py`: the four M6 orders still rebuild the M6 runs' logged selections exactly, on all 3 seeds. The cleaned orders sort the real examples and spread the planted ones.
  - GPU, `tests/test_exp2_gpu.py -k clean`: the loop trains exactly the offline order. It runs first in the queue.

| Arm | Order | LR | Seeds | Configs |
|---|---|---|---|---|
| a | easy-to-hard, cleaned (real examples by base-model loss, lowest first) | source | 0–2 | `configs/exp2-followup/order-easy-to-hard-clean.yaml` |
| b | hard-to-easy, cleaned (highest first) | source | 0–2 | `configs/exp2-followup/order-hard-to-easy-clean.yaml` |
| c | easy-to-hard, cleaned | constant (same value and warmup as the M6 constant-LR arm) | 0–1 | `configs/exp2-followup-constlr/order-easy-to-hard-clean.yaml` |

- **Reference arms (existing M6 runs):**
  - shuffled (source LR, seeds 0–2);
  - shuffled with constant LR (seeds 0–1);
  - original;
  - the M6 easy-to-hard.
- **Queue:** `scripts/exp2f_queue.sh`, after M7: 8 runs, ≈ 1.6 GPU-h, plus a 2-min GPU check.

## Metrics and pre-set comparisons (`scripts/exp2f_results.py`)

- **Primary metric:** final target loss on the full held-out set, as in M6.
- **Also reported:** macro target loss and the four every-run benchmarks.
- **Main comparisons:** each arm minus **shuffled** under the same LR schedule, on the same seed.
  - shuffled is the reference with no trend in difficulty or domain, and its junk is at random positions too.
  - Per comparison: the mean difference and the number of seeds on which the arm is better.
- **LR check (arm c):**
  - easy-to-hard-cleaned minus shuffled under the constant LR, against the same difference under the source LR, both on seeds 0–1.
  - It asks whether the decaying LR hides a curriculum effect: late examples get small steps under decay, but full steps under a constant LR (Luo et al., ICLR 2026).
- **What was trained early vs late, per domain:**
  - Domains: math, code and instruction following (the M3 source groups), other, and planted.
  - For each: the mean training position (0 = start, 1 = end) and the share of its examples in the first and last quarter of training.
  - These are put next to the benchmark of that domain: GSM8K and generated math for math, KodCode for code, IFEval for instruction following.
- **Exploratory (not a pre-set test):** per cluster, its mean training position vs its final held-out loss minus shuffled's, as a rank correlation per arm. A negative value means the clusters trained early end up worse, which is a forgetting signature.

## How the results will be read (fixed now)

- **"The M6 damage came from the junk at the end":** a and b are both within about the seed noise of shuffled on target loss (|difference| ≲ 0.002, or not consistent across seeds).
- **"Easy-first hurts":** a is worse than shuffled on all 3 seeds, and b is not, or is clearly less worse.
- **"Bunching domains causes forgetting":** a and b are both worse than shuffled, and in each, the domain trained earliest loses most.
  - In a, math is trained early, so GSM8K and generated math should fall.
  - In b, math is trained late, so the loss should move to what b trains early.
  - The per-cluster correlation is negative in both.
- These readings can combine (for example, a and b both hurt, but a more).
- **With 3 seeds (2 for arm c), differences under about 0.002 can't be told apart from seed noise.** Benchmark differences under about 1.5 points can come from evaluation noise alone (M6 §5).
- The LR check has only 2 seeds per side, so it is a lead at most.
