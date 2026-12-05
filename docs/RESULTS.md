# Results at a glance (for the paper)

Living summary, started Dec 4, 2026 (STATUS decision 33.7). One or two sentences per finding, with the key numbers and where they come from. Every number is copied from a generated table in `results/`; the run directories are under `runs/` (local, not in git). The full story, caveats and plain-language explanations are in the milestone reports (`docs/reports/`).

**Labels:**
- **[pre-set]:** a test or reading fixed before the runs.
- **[exploratory]:** looked at after the runs, not used for any decision.
- **[post-hoc]:** a diagnostic added after seeing the results.

Unlabelled numbers are the pre-set primary metric or plain descriptions of what was run.

**Setup in one line:**
- OLMo-2-0425-1B with LoRA r = 64, fine-tuned on a 10k coreset from a 50k pool (Tulu 3 SFT plus KodCode). The pool is clustered into 32 real clusters, plus a planted NOISE and a planted REPEAT cluster.
- Every run gets the same FLOPs budget F, which includes its own selection overhead.
- **Primary metric:** target loss on a 2,000-example held-out set (lower = better). Benchmarks (GSM8K, generated math, IFEval, KodCode) are secondary.
- Seeds 0–2 unless stated. "(k/3)" = the number of seeds on which a method beats the reference on the same seed.

## RQ1: which curiosity measure works? (Exp 1a, M3; Exp 1b, M4)

- **No curiosity measure beats random sampling at equal compute** [pre-set].
  - RAND has the lowest held-out loss on every seed: every one of the 9 other methods is worse on 3/3 seeds.
  - The best measure, WC-Count, is +0.0012 behind RAND (0.8586 vs 0.8574). It stays behind on 5/5 seeds when seeds 3–4 are added (+0.0016).
  - For scale, 5× more data (FULL) lowers the loss by 0.032.
  - Sources: `results/exp1a/tables.md`, F1 [`figures/exp1a_f1_target_loss.pdf`](../figures/exp1a_f1_target_loss.pdf), runs `runs/20261203_exp1a_*`.
- **Weight-change and reference-based measures tie the simple baselines; learning-progress measures are clearly worse.**
  - WC-Count 0.8586, WC-Adam 0.8589 and GOLD-ref 0.8590 are level with UNIF (0.8584) and HIGH-LOSS (0.8587).
  - LP-rel (0.8617) and LP-abs (0.8614) trail; LP-rel is +0.0047 behind RAND on 0/5 seeds.
  - The "best measure" (WC-Count) is the first of three near-ties, within 0.0004 [pre-set rule, decision 26: `results/exp1a/best_measure.json`].
- **Correctness-based curiosity doesn't help either** (Exp 1b).
  - LP-solve is +0.0010 behind LP-rel, and GOLD-solve +0.0015 behind GOLD-ref, both 0/3 seeds.
  - Against RAND they are +0.0053 and +0.0031 behind (0/3).
  - Solve rates are coarse and churn: about 17% of the 144 probe answers flip between rounds.
  - Sources: `results/exp1b/tables.md`, A1 [`figures/exp1b_a1_loss_vs_correctness.pdf`](../figures/exp1b_a1_loss_vs_correctness.pdf), runs `runs/*_exp1b_*`.
- **Learning progress rewards memorization.**
  - LP-rel spends 5.9% of its examples on the duplicated REPEAT cluster, against RAND's 2.1%. REPEAT's probe loss falls from 0.67 to 0.06, and it stays top-ranked through round 7.
  - Sources: `results/exp1a/planted_share.csv`, [`figures/exp1a_a_planted_share.pdf`](../figures/exp1a_a_planted_share.pdf).
- **[exploratory]** Change-based measures (LP-abs, LP-rel, LP-solve) are the three worst curiosity measures across Exp 1a and 1b (ranks 5–7 of 7).
  - The level-based versions beat them on every seed: GOLD-ref vs LP-rel −0.0027 (3/3); GOLD-solve vs LP-solve −0.0022 (3/3).
  - A pattern noticed after the fact (M4 §4), not a test.
- **[exploratory]** On the macro target loss (every real cluster weighted equally), WC-Count is slightly *lower* than RAND: −0.0009 over 5 seeds, lower on 4. That is tiny next to FULL's macro gain of 0.038 (`results/exp1a/macro_check.csv`).
- **[exploratory]** The WC measures and LP-abs prefer clusters with short examples (Spearman ρ ≈ −0.75 between a cluster's weight and its example length; RAND −0.07; `results/exp1a/length_preference.csv`).
- **Secondary budget:** WC-Count trained on exactly 10k examples, with its probing not counted, is still not better than RAND (0.8580 vs 0.8574, seeds 0–1). So probing overhead isn't the main reason it trails.

## RQ2: does the order of the selected data matter? (Exp 2, M6; follow-ups added after M6)

- **Among orders with no trend, order barely matters** [pre-set comparisons].
  - WC-Count's own data replayed shuffled: +0.0007 (0/3) vs the original order. Reversed: +0.0002 (1/3).
  - The original-order replay reproduces its source run byte for byte (target loss difference +0.00000).
  - Sources: `results/exp2/tables.md`, F3 [`figures/exp2_f3_order.pdf`](../figures/exp2_f3_order.pdf), runs `runs/*_exp2_*`, `runs/*_exp2-constlr_*`.
- **Sorting by difficulty hurts, and easy-first hurts most** [pre-set follow-ups, decision 32.2].
  - The strict easy-to-hard sort is +0.080 worse than the original order (GSM8K −17.8 points).
  - With NOISE and REPEAT spread at random instead of at the end, the penalty vs shuffled is still +0.042 for easy-to-hard and +0.025 for hard-to-easy, both 0/3 seeds.
  - On the benchmarks, hard-to-easy *gains* on GSM8K (+3.4), generated math (+1.3) and IFEval (+7.5), all 3/3; easy-to-hard loses 14.7 and 19.3 points on the two math sets.
  - Sources: `results/exp2-followup/tables.md`, runs `runs/*_exp2-followup_*`.
- **A constant LR doesn't reveal a hidden curriculum benefit** [pre-set, 2 seeds: a lead only].
  - The cleaned easy-to-hard is +0.085 worse than shuffled under a constant LR, against +0.040 under the decaying LR on the same seeds (runs `runs/*_exp2-followup-constlr_*`).
- **[post-hoc] "Difficulty" by base-model loss per token is also a sort by reply length, and the models copy what they are trained on last.**
  - The last tenth of the easy-to-hard order has a median reply of 25 tokens (shuffled: 176–200 in every tenth).
  - The easy-to-hard models answer GSM8K in 30 words (median; shuffled 56) and leave 15% of IFEval replies empty (M6's easy-to-hard: 23%; constant LR: 64%).
  - Shuffled, original and hard-to-easy never give an empty reply.
  - Sources: `results/exp2-followup/empty_replies.csv`, `reply_length_by_tenth.csv`.
- **[exploratory]** In hard-to-easy, the clusters trained early end up relatively worse (per-cluster rank correlation between training position and loss change ρ = −0.85), which is the forgetting signature. In easy-to-hard the sign is reversed (ρ = +0.19, p = 0.07).

## RQ3: does a teacher choose better than the learner itself? (Exp 3, M7)

- **No teacher reliably beats RAND** [pre-set; primary view, equal charged FLOPs; vs RAND, same seed].
  - T-LEARN −0.0004 (3/3, but per seed −0.00003, −0.0012 and −0.00003: two ties).
  - T-EXCESS +0.0000 (2/3). SELF (WC-Count) +0.0012 (0/3).
  - Sources: `results/exp3/tables.md`, F4 [`figures/exp3_f4_teachers.pdf`](../figures/exp3_f4_teachers.pdf), runs `runs/20261204_exp3_*` (RAND and SELF reuse the Exp 1a runs).
  - **With seeds 3–4 added, T-LEARN ties RAND on target loss (lower on 3/5 seeds) and is lower than SELF on 5/5** [pre-set reading, decision 33.3: "beats RAND" only if lower on all 5 paired seeds].
    - vs RAND: mean +0.0000; per seed −0.00003, −0.00119, −0.00003, +0.00045, +0.00095.
    - vs SELF (WC-Count): −0.0015.
  - **[exploratory]** It is lower than RAND on the macro loss on 5/5 seeds (−0.0030). The macro loss is an exploratory metric, but its rule was fixed before seeds 3–4 ran.
  - Sources: `results/exp3-followups/tables.md`, runs `runs/20261204_exp3_t-learn_s{3,4}` (RAND and SELF seeds 3–4 are the Exp 1a extra seeds).
- **Two cheap teachers beat SELF, mainly by being cheaper.**
  - T-LEARN −0.0016 and T-EXCESS −0.0012 vs SELF, both 3/3. They probe 4.7% and 10.0% of the budget, against SELF's 15.0%.
  - T-LEARN (a ridge regression predicting WC-Count's score from cheap cluster features) matches SELF's scores closely: Spearman 0.93 on the clusters it probes.
- **The LLM judges are worse than everything, in every view and on every seed.**
  - T-LLM +0.0099 and T-LLM-BLIND +0.0056 vs RAND (0/3).
  - They concentrate the data (effective clusters 23.3 and 27.5, against RAND's 32.7). They pick the duplicated REPEAT cluster almost whenever it is offered (T-LLM: 18 of 19 times). And 54–58% of their picks come from the first third of a randomly ordered list.
  - Showing the judge the learner's numbers made it worse (T-LLM behind BLIND on every seed). But T-LLM also lists its own previous picks first, so the cause isn't separable from M7 alone.
  - Part of the deficit may come from the design itself, which puts 90% of each round's data on the judge's 8 picks.
  - **The shuffled-list ablation doesn't separate the two causes either** [pre-set readings, decision 33.4; 3 seeds].
    - T-LLM-SHUFFLED (T-LLM with its shortlist in random order) is lower than T-LLM on 1/3 seeds (−0.0016) and higher than BLIND on 2/3 (+0.0027). Neither rule (3/3) holds.
    - It is still +0.0083 behind RAND (0/3).
    - Sources: `docs/reports/exp3_followups.md`, `results/exp3-followups/tables.md`, runs `runs/20261204_exp3_t-llm-shuffled_s*`.
  - **[exploratory]** The list order isn't what drives the judge's re-picking. Shuffled, it still re-picks a cluster from its last two rounds 65% of the time, though such clusters are only 46% of its list (T-LLM: 66% vs 44%).
  - **[exploratory]** Position bias appears only without the numbers: picks from the first third of a random-order list are 35% for SHUFFLED (chance 33%), against 54% for BLIND.
  - **[post-hoc]** Across the 9 LLM-judge runs, the more a run trained on the duplicated REPEAT cluster, the worse its loss (ρ = +0.77, p = 0.02). The one SHUFFLED seed that never picked REPEAT is the best of the 9, but still behind RAND. Confounded with the number of examples trained (ρ = −0.50).
- **The views agree** [pre-set views].
  - At equal wall-clock (GPU time) and with one-time costs added, the order stays the same: T-LEARN ≈ T-EXCESS ≈ RAND, then SELF, then BLIND, then T-LLM.
  - The exception: T-EXCESS's one-time 7B teacher cost (7.4% of F) drops it to SELF's level (+0.0014 vs RAND).
  - Source: `results/exp3/views.csv`.

## Full fine-tuning vs LoRA (M5)

- **The LoRA finding holds: under full fine-tuning, neither curiosity measure beats RAND** (2 seeds; M5 report approved).
  - RAND 0.8561; WC-Count +0.0017 and LP-rel +0.0038, both worse on 2/2 seeds. Same order and similar gaps as LoRA on the same seeds (+0.0011, +0.0045).
  - Full FT is slightly better than LoRA for every method: −0.0007 to −0.0020 target loss (2/2 seeds each). Small next to FULL's 0.032.
  - LP-rel still over-picks the duplicated REPEAT cluster (5.9% vs RAND's 2.0%) in both modes.
  - Sources: `results/m5/tables.md`, A2 [`figures/m5_a2_full_vs_lora.pdf`](../figures/m5_a2_full_vs_lora.pdf), runs `runs/20261204_m5-full_*`.
- Choosing data is relatively cheaper under full FT (a training step costs 6 instead of 4 compute units per token and parameter; forward-only probes cost the same): overhead 6.7% for LP-rel (LoRA 10.0%), 13.3% for WC-Count (15.0%). It still doesn't pay.
- **[exploratory]** In full FT, much of the gap is already there after round 1, where every adaptive method samples clusters uniformly (0.0028 behind RAND, against 0.0006 with LoRA); later rounds don't widen it (`results/m5/a2_gap_by_round.csv`). A possible cold-start cost of the uniform warmup.
  - **[post hoc] Ablation (decision 34.4): the uniform warmup isn't the explanation.** WC-Count with a natural-mix warmup (drawn like RAND until round 1), full FT, seeds 0–1, ends +0.0018 behind RAND (2/2 seeds worse), against +0.0017 with the uniform warmup. Pre-set reading: within ±0.0005 → mostly the warmup; +0.0010 or more → not the explanation; in between → partly.
    - The natural warmup did shrink the round-1 gap (+0.0010 vs +0.0028; the seeds disagree: −0.0007, +0.0026), but the gap is back by round 2 (+0.0023) [exploratory]. So WC-Count's own choices after round 1 cost about as much as the uniform warmup did.
    - Sources: `results/m5/natwarm.csv`, `results/m5/natwarm_by_round.csv`, M5 report §7, runs `runs/20261204_m5-natwarm_*`.
- **[exploratory]** Under LoRA, WC-Count took less of the planted NOISE than RAND (1.4% vs 2.1%); under full FT it doesn't (2.2%). Two seeds; a lead only.
- **[exploratory]** Macro target loss: full-FT WC-Count is below RAND on 2/2 seeds (−0.0007), like the tiny LoRA effect.
- The LR was chosen on dev loss: 1e-5 0.9193, 2e-5 0.9157, 4e-5 0.9217 (`results/m5/lr_search.json`).
- WC-Count keeps the plan's definition: it doesn't saturate in full FT (23% of weights counted in round 1, 5% by round 7; `results/m5/wc_check_full.json`).
- **Method note for the paper:** full-FT WC numbers use fp32 gradients, while LoRA's use bf16. LoRA's bf16 WC gradients were checked against fp32: within 3%, cluster ranking ρ = 0.999 (see "Methods findings").

## Junk-cluster stress test (added on Dec 3, decision 30.1)

- **Even with a fifth of the pool replaced by junk, no curiosity measure beats RAND on all 3 seeds** [pre-set].
  - WC-Count −0.0006 and GOLD-ref −0.0004 (both 2/3); LP-rel +0.0022 (0/3).
  - UNIF does best: −0.0016 vs RAND (3/3).
  - The junk does hurt RAND (+0.0050 vs the clean pool, above the pre-set +0.0020 threshold for an informative test).
  - Sources: `results/junk20/tables.md`, report `docs/reports/junk_stress.md`, runs `runs/*_junk20_*`.
- **What the measures avoid, and what fools them.**
  - WC-Count and LP-rel cut the junk share from RAND's 19.9% to 9.4% and 9.2%.
  - WC-Count steers clear of random-token junk (rank 0.01–0.03 of 1).
  - Mismatched-reply junk passes every loss-based measure, and GOLD-ref ranks it near the top (0.71 → 0.96) [post-hoc diagnostics: `results/junk20/junk_ranks.csv`].
  - Avoiding junk costs probing overhead (10.8% of F; 16.2% for WC-Count), so fewer real examples get trained.

## Joint experiments with Part 1 (M8)

- *Preliminary: seed 1337 only.* Phase 2 (seed 1338) is running; the M8 report follows. No pre-set decision rules for J1/J2 (PLAN §15; metrics per decision 32.7). Sources: `results/joint/tables.md`, `scripts/m8_results.py`, runs in `../nanoGPT-joint/out_m8/`.
- **Replication gate passed, at the edge** [pre-set]: our replay of the teammate's pg sequence ends at macro val loss 4.1967 vs their 4.2465 (−0.0499; the stop threshold was 0.05). The data replay is exact; the difference is numerical drift between their L4 and our 4090.
- **J1, what vs when:** with pg's exact domain counts, shuffling pg's order gives a *lower* loss than pg's own order: macro 4.0196 vs 4.1967 (−0.177), lower on all 7 domains (−0.11 to −0.22). One seed.
  - [post hoc] The two runs track each other until about step 300, then the shuffled one pulls ahead steadily. pg's order isn't more bunched (mean run of the same domain 1.21 vs 1.20 steps). It leaves a domain unvisited for more than 30 steps a bit more often (41 vs 26 times), and its last third has more github (25% vs 18%). No clear explanation yet.
  - For scale, the teammate's pg vs uniform gap was +0.13 and pg vs natural +0.65 (their L4 runs).
- **J2, an 8th random-token domain at 5% natural weight** (primary metrics over the 7 real domains):
  - natural + noise: macro 4.0243; 4.4% of steps on noise.
  - pg + noise: macro 4.5610; 6.0% of steps on noise, front-loaded (13–17% of the first 200 steps, about natural's level after step 400).
  - No-noise references: their L4 natural 3.5995; our J1(a) pg 4.1967. The noise domain's own val loss stays at about 10.85, roughly the log of the vocabulary size, i.e. nothing learnable.
  - Caveat: natural + noise is 0.42 worse than their L4 natural, but we have no no-noise natural run on our GPU, so this mixes the noise effect with hardware (J1(a)'s drift was 0.05) and seed-level variation. [post hoc] In natural + noise, the step after a noise step shows no loss jump (−0.007 vs the same domain's neighbours; in pg + noise, +0.060).

## Methods findings (for the paper's methods section or appendix)

- **The benchmark evaluation itself is noisy.**
  - Greedy vLLM decoding of the same model differs on 21–46% of replies between repeats. Scores move by up to 2.0 points (std 0.2–0.8 over 5 evaluations).
  - So benchmark differences under about 1.5 points can be evaluation noise alone. Target loss is computed by our deterministic code and is unaffected.
  - Sources: `results/eval_repeat/tables.md`, `results/exp2/eval_noise.csv`, M6 §5.
- **[post-hoc] bf16 gradients of the embeddings and layer-0 attention can be far off on some examples**, depending on the attention kernel PyTorch picks (FlashAttention for one unpadded sequence, memory-efficient for a padded batch).
  - For the LoRA runs this barely matters: the WC-probe gradients are within 0.3% of fp32 (median; max 3%), and the cluster ranking is ρ = 0.999.
  - For full FT, 2 of 34 clusters come out 44–58% too small in bf16, so the full-FT WC pass uses fp32.
  - Sources: `scripts/bf16_grad_check.py` → `results/diagnostics/bf16_grad_check*.csv`.
- **Equal FLOPs flatters generation-based methods.**
  - Solve-rate generation is 4.2% of the FLOPs budget but 42% of the GPU time spent on training, probing and generation (M4).
  - The LLM judge's load and unload cost about 20 s per run, outside FLOPs (M7).
- **Probing overhead:** adaptive methods spend 10% of F on probing (15% for the weight-change measures), so they train on 4–8% fewer examples than RAND (M3).

## Still to come

- M8 phase 2 (seed 1338) and the M8 report.
- Optional LP-abs replay; M9 (7B scale check).
- M12 figure and table polish.
