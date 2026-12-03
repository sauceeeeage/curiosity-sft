# Proposal: junk-cluster stress test (STATUS decision 29.11; not approved, nothing built or run)

**Question.** In Exp 1a, RAND wins partly because the pool is clean: 96% real data, and the target follows the pool's own mix. What if a fifth of the pool is junk? Then RAND and UNIF can't avoid spending compute on it, but a curiosity measure could steer away from it. Does any measure then beat RAND?

**Fixed before any run** (this page, once approved): the pool, the methods, the metric, the comparisons and the hypotheses. The result is reported whatever it is.

## Pool `junk20` (50k examples, like the main pool)

Built from the main pool with a fixed seed, so that only the junk differs:

- **Clean part (39k + REPEAT):** the main pool minus a uniformly random 9k of its 48k real examples, and minus the old NOISE cluster. Every real cluster shrinks by the same ~19%, so the natural mix and the k-means clusters (ids 0–31) are unchanged. REPEAT (1k) stays as it is.
- **Junk part (10k = 20%):** 4 junk clusters of 2,500 examples each, made from the prompts of the 9k removed examples plus the 1k old NOISE prompts. Each junk cluster gets 16 probes made the same way, from held-out prompts.
- **Same evaluation:** the same 2,000-example clean held-out set, the same 500-example round subset, the same probes for the real clusters and REPEAT, and the same benchmarks.
- **Same budget:** the same FLOPs budget F as Exp 1a, and the same frozen settings (LR 4e-4, τ = 0.5, ε = 0.1, 7 rounds). No tuning.

**The kind of junk, which you need to choose:**

- **(A) Recommended: two kinds, 2 clusters each.**
  - *Random-token replies*, the existing NOISE recipe: the reply is replaced by uniformly random tokens of the same length.
  - *Mismatched replies*: the reply is a real, fluent reply taken from a different random removed example. It looks like normal text but answers the wrong question.
  - **Why two kinds:** random tokens are easy to flag from the loss level alone (≈ 12–14 against ≈ 1 for real data). GOLD-ref's formula also ranks such clusters last: in Exp 1a it gave NOISE a bottom rank and sampled it at about 1.2% per round. Mismatched replies have a much lower loss and are a harder, more realistic test of whether a measure avoids junk.
- **(B) Literal version: 4 random-token NOISE clusters.** This is simpler, but it mostly tests the easy case.

## Methods and runs

- **Methods:** RAND, UNIF, LP-rel, GOLD-ref and WC-Count.
- **Seeds:** 0 and 1, so 10 runs.
- **Reference runs:** the same methods and seeds from Exp 1a on the clean main pool already exist, so there are no extra runs for the comparison.
- **Optional positive control (+2 runs, ≈ 0.5 GPU-h):** HIGH-LOSS. It should be drawn to random-token junk; if it isn't, the setup is broken.

**A limit set by the frozen settings:** sampling is softmax(rank / τ) plus ε uniform. So even a measure that ranks all 4 junk clusters last still spends about 4–5% of its examples on junk (τ = 0.5, ε = 0.1, 37 clusters), against RAND's 20%. The test asks whether that reduction pays for the probing cost. We don't retune τ or ε for this test.

## Metric and comparisons (pre-set)

- **Primary metric:** final target loss on the full 2,000-example clean held-out set. This is the same metric as Exp 1a.
- **Primary comparison:** each measure (LP-rel, GOLD-ref, WC-Count) minus RAND on the same seed. A measure "beats RAND under junk" only if it is lower on both seeds. We also compare it with UNIF.
- **How much the junk hurts:** each method's loss on `junk20` minus its own loss on the main pool, same seed. RAND's value shows how harmful the junk is.
  - If RAND isn't hurt (less than 0.002, about 3 seed std), the test can't show a benefit from avoiding junk.
  - We report that outcome as it is; we don't change the junk afterwards.
- **Diagnostics (reported, not used for any decision):**
  - the junk share of trained examples, per kind and per round;
  - the macro target loss;
  - the every-run benchmarks (GSM8K, generated math, IFEval, KodCode).

**Hypotheses, written down before the runs:**

- **H1 (expected by construction):** RAND trains about 20% on junk, and UNIF about 11% (4 of the 37 clusters).
- **H2:** GOLD-ref puts less on junk than RAND. It ranked NOISE last in Exp 1a, and the junk clusters should get low scores in the same way.
- **H3 (open):** we don't know whether LP-rel and WC-Count avoid junk. LP-rel may be drawn to random-token junk early, because that loss falls quickly as the model learns which tokens are common. LP-abs did this with NOISE in Exp 1a.
- **H4 (the question):** at least one measure beats RAND on both seeds.

## Cost and timing

- **Building:**
  - a pool-variant builder;
  - a manifest with several junk cluster ids (the analysis code now assumes one NOISE id);
  - configs, and unit tests: sizes, a 20% junk share, the clean set identical to the main pool's, and the real-cluster mix unchanged.
  - Allow about 2 hours of building.
- **GPU:** one-time probe losses for the new probes (≈ 0.1 h), plus 10 runs ≈ 2.1 GPU-h. HIGH-LOSS adds ≈ 0.5 h.
- **When:** after M7 and before M9, as you set. If time is short, this goes before M9 in the cut order.
