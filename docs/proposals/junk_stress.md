# Junk-cluster stress test: design and pre-set analysis

**Status:** approved Dec 3, 2026 (STATUS decision 30.1). The pool is built and tested, and the configs, queue and analysis script are written. Everything on this page was fixed **before any junk run**. The result will be reported whatever it is.

**Question.** In Exp 1a, RAND won and the pool was clean: 96% real data, and the target follows the pool's own mix. What if a fifth of the pool is junk? Then RAND and UNIF can't avoid spending compute on it, but a curiosity measure could steer away from it. Does any curiosity measure then beat RAND, or UNIF?

## Pool `junk20` (50k examples, like the main pool)

Built by `scripts/build_junk_pool.py` (`src/curiosity/data/junk.py`; tests in `tests/test_junk_pool.py`) from the main pool, with a fixed seed, so that only the junk differs:

- **Clean part (39k real + 1k REPEAT):**
  - The main pool minus 9k of its 48k real examples, removed at random within each cluster. Every real cluster keeps 39/48 of its examples, so the natural mix and the k-means clusters (ids 0–31) are unchanged.
  - REPEAT (1k, id 33) stays as it is. The old NOISE cluster is dropped.
- **Junk part (10k = 20% of the pool):** 4 junk clusters of 2,500 examples. They are made from the first user message of the 9k removed examples plus the 1k old NOISE prompts:
  - **Random-token replies** (clusters 32 and 34): the existing NOISE recipe. The reply is replaced by uniformly random ordinary tokens, as long as the original reply.
  - **Mismatched replies** (clusters 35 and 36): the reply is the real, fluent first reply of a *different* removed example (never its own). It looks like normal text but answers the wrong question.
  - No prompt appears in both the clean part and the junk part.
- **Probes:**
  - The 32 real clusters and REPEAT keep their 16 probes, and cluster 32 keeps the old NOISE probes.
  - Clusters 34–36 get 16 probes each, made the same way from universe prompts that no split uses.
- **Same evaluation:** the eval set (2,000 examples), its 500-example round subset, dev, GSM8K dev and the held-out KodCode problems are byte-identical copies of the main pool's (tested).
- **Same budget:**
  - F = examples × the pool's mean example length. The junk pool's mean is 482.09 tokens, against 483.14 for the main pool.
  - So the configs use 10,021.77 "examples", which makes F exactly Exp 1a's: 10,000 × 483.14 tokens.
  - Settings are the same frozen ones (LR 4e-4, τ = 0.5, ε = 0.1, 7 rounds). No tuning.
- **A limit set by the frozen settings (accepted):** sampling is softmax(rank / τ) plus ε uniform. So even a measure that ranks all 4 junk clusters last still spends about 4–5% of its examples on junk, against RAND's 20%.

## Runs

- **Methods:** RAND, UNIF, HIGH-LOSS, LP-rel, GOLD-ref and WC-Count (`configs/junk20/`). HIGH-LOSS is the check that the junk attracts a naive method.
- **Seeds:** 0, 1 and 2, so 18 runs. The queue is `scripts/junk_queue.sh`: it starts right after the M6 queue, and M7 follows.
- **One-time work:** AI2-SFT's reference probe losses on the junk20 probes (for GOLD-ref). The round-0 probe losses are cached by the first run.
- **Reference runs** on the clean main pool: the same methods and seeds from Exp 1a, which already exist.

## Metric and comparisons (pre-set; `scripts/junk_results.py`)

- **Primary metric:** final target loss on the full 2,000-example **clean** held-out set. This is the same metric as Exp 1a.
- **Main comparisons:** each curiosity measure (LP-rel, GOLD-ref, WC-Count) minus RAND, and minus UNIF, on the same seed.
  - A measure "beats" RAND (or UNIF) under junk only if it is lower on all 3 seeds.
  - The mean difference and the number of seeds are reported either way.
  - With 6 such comparisons, chance alone gives about 0.75 "all 3 seeds" wins (1/8 each). The report will say so.
- **How much the junk hurts:** each method's junk20 loss minus its own Exp 1a loss on the same seed.
  - If RAND is hurt by less than 0.002 (about 3 seed standard deviations), the test can't show a benefit from avoiding junk. We report that as it is and don't change the junk afterwards.
- **Check:** HIGH-LOSS should spend more of its examples on junk than RAND, at least on the random-token clusters. If it doesn't, the setup is suspect, and we say so.
- **Diagnostics (reported, not used for any decision):**
  - the junk share of trained examples, by kind and by round window;
  - the macro target loss;
  - the every-run benchmarks (GSM8K, generated math, IFEval, KodCode).

## Hypotheses, written down before the runs

- **H1 (expected by construction):** RAND trains about 20% on junk, and UNIF about 11% (4 of the 37 clusters).
- **H2:** GOLD-ref puts less on junk than RAND. It ranked NOISE last in Exp 1a, and the junk clusters should get low scores in the same way.
- **H3 (open):** we don't know whether LP-rel and WC-Count avoid junk.
  - LP-rel may be drawn to random-token junk early, because that loss falls quickly as the model learns which tokens are common. LP-abs did this with NOISE in Exp 1a.
  - Mismatched replies are harder to spot from the loss alone.
- **H4 (the question):** at least one curiosity measure beats RAND on all 3 seeds.

## Cost

- The pool takes about 12 s of CPU to build.
- One-time reference losses: about 1 min of GPU.
- Smoke test: about 10 min.
- 18 runs: about 3.8 GPU-hours.
