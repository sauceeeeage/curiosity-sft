# Experiment plan

The full protocol for this repo. `CLAUDE.md` holds the working rules; this file holds what to build and run. Changing anything here needs the user's approval; record approved changes in `docs/STATUS.md`.

**Contents:** 0 Active profile · 1 Questions · 2 Data · 3 Scoring rounds · 4 Curiosity measures · 5 From scores to sampling · 6 Baselines · 7 Teachers · 8 Compute and budgets · 9 Training · 10 Evaluation · 11 Experiments · 12 Cut order · 13 Figures and analysis · 14 Milestones · 15 Teammate · 16 References

## 0. Active profile: one week

The user has about one week, starting Dec 2, 2026, for building, running and testing. **The one-week profile is active.** Where a later section gives two values, the one-week value applies. Anything marked "deferred" is out of scope unless the user re-enables it.

### 0.1 Settings

| Setting | One week (active) | Full plan |
|---|---|---|
| Main pool | 50k examples | 100k |
| MVP pool | 10k | 10k |
| Data budget (coreset) | 10k examples (20% of the pool) | 20k |
| Max length | 1,024 tokens. Drop longer examples and report the share dropped per source (§2.1). | 2,048 |
| Clusters (main) | K = 32 | K = 64 |
| Scoring rounds (§3) | Round 0 (computed once and shared by all runs), then 7 rounds during training, plus an end-of-run measurement for logging only | Round 0, then 9 during training, plus the end-of-run measurement |
| Probes per cluster (§2.4) | 16 set aside. Loss-based scores use a fixed 8 of them, WC measures use 4 of those 8, and solve rates (Exp 1b) use all 16 | All 16 for loss-based scores and solve rates; WC uses 4 |
| Main-grid mode | LoRA | Full FT or LoRA, decided in M2 |
| Evaluation generation | vLLM after its check; otherwise HF on subsets (§10) | vLLM or HF, full sets |
| Seeds | 3 for Exp 1a and Exp 3; 2 for the MVP, Exp 1b, Exp 2 and the full-FT repeat | 3 everywhere (2 for the MVP) |
| Target time per run | ≈ 20 min (training + evaluation) | ≈ 1 h |

If M0 measures more than about 30 min per run at these settings, propose a smaller data budget (e.g. 8k examples) or a shorter max length to the user before M2.

### 0.2 Scope

| Experiment | One week (active) | Deferred |
|---|---|---|
| Exp 1a | 9 methods × 3 seeds = 27 runs. Measures: LP-rel, LP-abs, WC-Adam, WC-Count (variant chosen in M2, §4), GOLD-ref. Baselines: RAND, HIGH-LOSS, MID-PPL, STATIC-E2H. WC runs log every WC number (§4). | UNIF; LOW-LOSS; FULL (AI2-SFT serves as the reference); GOLD-self as a selector (it's computed afterwards from logged probe losses instead, §13); a second WC-Count variant as a selector; secondary-budget runs (if time: best measure × 2 seeds) |
| Exp 1b | LP-solve, GOLD-solve × 2 seeds (4 runs) | SPACE |
| Exp 2 | Best Exp 1a measure in 4 orders (original, shuffled, reversed, easy→hard), replaying the original run's learning rates (§11), 2 seeds (8 runs) | Constant-LR arm (if time: original vs shuffled × 2 seeds) |
| Exp 3 | SELF (reused), T-LEARN, T-EXCESS × 3 seeds (6 new runs); RAND reused | T-LLM; T-LLM-BLIND |
| M5 repeat | If time, overnight: full FT for RAND, LP-rel and the best measure × 2 seeds (6 runs) | The rest of the repeat |
| M8 joint | The teammate runs J1 and J2 on their own setup; store their results in `results/joint/`. If they can't, run J1 only on the 4090 after Tier 1. | J2 on our GPU |
| Tier 3 | — | M9, M10, M11 |

Estimated GPU time for the active scope: about 24 hours, mostly overnight. These are estimates; M0 measures the real speed.

### 0.3 Day targets

| Day | Target |
|---|---|
| 1 | M0 done; M1 started |
| 2 | M1 done |
| 3 | M2 done; Exp 1a runs started overnight |
| 4 | Exp 1a done; build the pieces for Exp 1b, Exp 2 and Exp 3 |
| 5 | Exp 1b, Exp 2 and Exp 3 runs; M5 overnight if time |
| 6 | M12 figures and tables |
| 7 | Buffer |

If a milestone falls more than half a day behind these targets, tell the user and propose the next cut from §12.

## 1. Questions

- **RQ1 – Which curiosity measure?** Under a fixed budget at equal compute, which way of scoring "curiosity" picks the best fine-tuning data: learning progress, weight-change size, number of weights changed, or "partially known"? On math and code, does a cheap loss-based score choose as well as a correctness-based one?
- **RQ2 – Does order matter?** With the selected data held fixed, does the order it's learned in change the result? (Whether the learning-rate schedule hides the effect is deferred in the one-week profile.)
- **RQ3 – Who should choose?** The learner's own formula vs a learned teacher vs a stronger teacher model's excess-loss signal. (The LLM-judge teacher is deferred in the one-week profile.)
- Also, if time allows: do the findings hold for full fine-tuning as well as LoRA?

**Positioning.** The core mechanism already exists: PROGRESS for vision-language SFT; SPaCe and SEC for RL fine-tuning; ODM and ADO for pretraining; MAGELLAN for goal selection. What's ours is a controlled, compute-matched comparison of curiosity definitions in text SFT. It includes weight-change measures nobody seems to have tested and loss vs correctness signals, with planted diagnostics (NOISE, REPEAT), a test that separates "which data" from "what order", and teacher vs self.

## 2. Data

### 2.1 Pool

- **Tulu part:** `allenai/tulu-3-sft-mixture`. Drop `CohereForAI/aya_dataset` (non-English) and `allenai/tulu-3-hard-coded`. Sample in proportion to `source` sizes.
- **KodCode part:** KodCode-V1, the version with verified solutions and unit tests (verify the HF id, fields and test format in M0). Python only, difficulty easy and medium. The SFT target is the verified solution, formatted as an assistant reply. Keep each problem's tests for correctness checks.
- **Learnability check (M0):** run AI2-SFT on 200 KodCode problems of each difficulty. If it solves < 5% of medium, use easy only. If it solves < 5% of easy, fall back to a Tulu-only pool and tell the user.
- **Mix:** about 90% Tulu, 10% KodCode. Drop examples longer than the max length in §0.1. If a math or code source (KodCode included) loses more than 25% of its examples at 1,024 tokens, flag it in the M0 report and propose a 1,536-token limit for those sources; the user decides.
- **Sizes:** MVP pool 10k; main pool per §0.1. Built once with data seed 0 and shared by all runs.
- **Decontamination:** check 13-gram overlap between the pool and every benchmark (GSM8K, MATH-500, HumanEval+, MBPP+, IFEval). Remove overlapping pool examples and report the counts.

### 2.2 Clusters

- Embed the first user message with `BAAI/bge-small-en-v1.5`; k-means with K = 16 (MVP) or the main value in §0.1.
- M0 reports cluster purity against the source labels (Tulu `source`, plus `kodcode`): the top source and its share for each cluster.

### 2.3 Planted diagnostic clusters

Each is about 2% of the pool and excluded from all evaluation metrics.

- **NOISE:** real prompts whose responses are replaced by random tokens of similar length. It's unlearnable: its probe loss should never drop meaningfully below the uniform-guessing level (≈ ln of the vocab size).
- **REPEAT:** about 20 real examples duplicated to fill the cluster. It's learned fast, then becomes "boring".

### 2.4 Splits

- **Train pool:** what selectors may pick from.
- **Probe set:** 16 examples per cluster, truncated to 1,024 tokens, never trained on, used only for curiosity scores. Loss-based scores use a fixed 8 of them, and WC measures use a fixed 4 of those 8. Solve rates (Exp 1b) use all 16 in verifiable clusters, because pass/fail results are noisier. The same probes are re-measured every round, so differences between individual examples cancel out when rounds are compared.
- **Held-out eval set:** 2,000 examples stratified over the real clusters, plus 200 held-out KodCode problems with tests.
- **Dev data (for tuning only):** a separate validation split, plus 500 GSM8K *train* problems.
- All splits are disjoint, checked by a unit test. Exception: REPEAT's probes are its own repeated examples.

## 3. Scoring rounds

- **Round 0** measures the base model's probe losses before training. They're the same in every run, so they're computed once, cached and not charged to any run (§8.2).
- **Rounds 1–7** (one-week value; full plan: 1–9) happen when the run has used 1/8, 2/8, …, 7/8 of its budget F (full plan: tenths). Each is charged to the run. In each round, a self-guided method scores every active cluster.
- **End-of-run measurement:** probe losses once more after the last training step, for analysis only (the `logging` category in §8.2). It selects nothing.
- **Warmup:** before round 1, score-based methods (the §4 measures, HIGH-LOSS and the teachers) sample uniformly over clusters.

## 4. Curiosity measures

L_c(r) = mean assistant-token loss on cluster c's 8 loss probes at round r. s_c(r) = solve rate on all 16 of cluster c's probes (verifiable clusters only). See §2.4.

| ID | Name | Score, in words |
|---|---|---|
| LP-rel | Learning progress, relative | How much probe loss dropped since the last round, as a fraction of last round's loss: (L_c(r−1) − L_c(r)) / L_c(r−1). This is our implementation of PROGRESS's loss variant, i.e. the prior-work baseline. |
| LP-abs | Learning progress, absolute | \|L_c(r−1) − L_c(r)\|. Also catches forgetting, as in MAGELLAN. |
| WC-Adam | Weight-change size, Adam-style | Size of the step Adam would take on 4 probe examples of c: ‖lr · g_c / (√v + ε)‖₂, using the optimizer's current second moment v, without updating the optimizer state. |
| WC-Count | Number of weights changed (precision) | How many trainable weights would get a step big enough to change the bf16 copy of the weight that the next forward pass uses. bf16 keeps only about 8 significant bits, so the test is roughly: \|lr · g_c / (√v + ε)\| > \|w\| / 256. Also log the counts at 0.1× and 10× that threshold. The bf16 threshold is the default; M2 may switch the selector to another variant (see the notes below the table). |
| WC-Count-sigma | Number of weights changed (spread) | Fraction of trainable weights whose Adam-style step is unusually large: more than 2 standard deviations of that step's spread across all weights. Logged in WC runs, and one of the fallback WC-Count variants (see the notes below the table). |
| GOLD-ref | Partially known, with a reference floor | f_c = (L_c(0) − L_c(r)) / (L_c(0) − L_c^ref), clamped to [0, 1], where L_c^ref is AI2-SFT's probe loss. If L_c(0) − L_c^ref < 0.05 (nothing learnable, e.g. NOISE), set f_c = 1. Score = 1 − 2·\|f_c − 0.5\|, highest when the cluster is half-learned. Label it as reference-based: AI2-SFT was fine-tuned on Tulu-style data and may have seen some probe examples, so its floor is optimistic. |
| GOLD-self | Partially known, no reference | Same score as GOLD-ref, but the floor comes from the learner's own history. Fit L(n) = E + B·(n + 1)^(−α) to the cluster's probe losses, where n = examples trained from that cluster so far (as ADO does per domain). Keep E between 0 and the lowest loss seen. Needs at least 4 rounds with n > 0; until then the score is 0.5 (neutral). **Not a selector in the one-week profile:** it would sit at neutral for about half the run, and fitting 3 numbers to 4–5 noisy points is unreliable. It's computed afterwards from logged probe losses instead (§13, A6). |
| LP-solve | Correctness progress | s_c(r) − s_c(r−1) on verifiable clusters (Exp 1b). |
| GOLD-solve | Correctness "partially known" | s_c · (1 − s_c), which is highest at 50% solved (Exp 1b). Needs no reference. |

- **Weight-change measures** use one gradient g_c per cluster per round, on trainable parameters only (for LoRA, adapters only). g_c comes from 4 of the cluster's 8 loss probes and reuses the forward pass that measures their probe loss, so only the backward pass is extra (and charged). WC numbers are computed only in runs that select with a WC measure, plus M2's WC check. Those runs log every WC number: WC-Adam, WC-Count at all three thresholds (split by LoRA's A and B matrices), WC-Count-sigma, and WC-SGD (‖g_c‖₂, the plain-gradient size), which is not a selector itself. Expect WC measures to be weak under Adam, where step size mostly reflects the learning rate. A clean negative result is fine.
- **WC-Count under LoRA:** LoRA's B matrices start at zero, so early on almost any step counts as a change, and the count can saturate. That's why the counts are logged separately for the A and B matrices. In M2, compute every WC number on one dev run (logging only) and choose the WC-Count variant before M3. Keep the bf16 threshold unless more than 95% of weights pass for most clusters at most rounds. If they do, propose the 10× threshold, WC-Count-sigma, or counting A only (if only B saturates). The user approves the choice; record it in `docs/STATUS.md`. Full FT is much less prone to this.
- **Verifiable clusters:** at least 80% of probes are checkable. That means either math (a final answer can be extracted from the reference response) or KodCode (unit tests). Solve checks use greedy decoding plus the answer checker or the sandboxed tests. Tulu reference answers are model-generated and may occasionally be wrong; say so in reports.

## 5. From scores to sampling

Shared by every score-based method:

1. Rank-normalize scores across active clusters to [0, 1] each round. This avoids scale drift as the LR decays, which was a Part 1 failure mode.
2. p = (1 − ε) · softmax(score / τ) + ε · uniform over active clusters. ε = 0.1. τ is chosen once in M2 using LP-rel on dev data, then frozen for all methods. One week: try {0.25, 0.5, 1.0} with half-budget runs. Full plan: {0.1, 0.25, 0.5, 1.0}.
3. **Mixed batches:** for each example slot in a batch, draw a cluster from p, then an unused example from that cluster. This avoids single-cluster steps, another Part 1 failure mode. A cluster with no unused examples becomes inactive.

## 6. Baselines and references

| ID | What |
|---|---|
| RAND | Random examples from the pool (natural mix). **Main baseline.** No selection overhead, so it spends the whole budget on training. |
| UNIF | Uniform over clusters, random example within the cluster. Deferred in the one-week profile. |
| HIGH-LOSS | Score = probe loss, highest first (ODM-like). Expected to be drawn to NOISE. |
| LOW-LOSS | Score = −probe loss, easiest first. Deferred in the one-week profile. |
| MID-PPL | Static subset (Marion et al., 2023): score every pool example once by the base model's response loss, keep the middle band until the coreset is full, train in random order. |
| STATIC-E2H | Fixed easy-to-hard curriculum: rank clusters once by the cached round-0 base-model probe losses. As training progresses, the sampling weight slides from the easiest clusters to the hardest: weight ∝ exp(−(percentile_c − progress)² / (2 · 0.15²)), where progress = fraction of the budget used. Then mix in ε uniform. NOISE has the highest base-model loss, so STATIC-E2H walks into it near the end of the run. That's expected and a useful contrast with the adaptive methods; don't "fix" it. |
| FULL | Train on the whole pool (1 seed). Ceiling only; uses more compute. Deferred in the one-week profile. |
| AI2-SFT | `allenai/OLMo-2-0425-1B-SFT` evaluated as is. External reference only. |
| SPACE | Exp 1b only: SPaCe-style Thompson sampling over verifiable clusters on negative solve rate, with a stagnation penalty. Deferred in the one-week profile. |

## 7. Teachers (Exp 3)

- **SELF:** the best Exp 1a measure (the learner's own formula), probing every cluster each round. Reuse the Exp 1a runs.
- **T-LEARN:** a small learned teacher (ridge regression or a 2-layer MLP) that predicts each cluster's next-round score.
  - Features: a 32-dim PCA of the cluster's centroid embedding, its last two scores, rounds since it was last probed, budget used, examples left.
  - It starts from the cached round-0 losses and probes every cluster in round 1. After that it probes only 25% of clusters per round (its top predictions, plus 10% chosen at random), trains on those results, and uses its predictions for the rest. This saves compute.
- **T-EXCESS:** a stronger teacher model, `allenai/OLMo-2-1124-7B-SFT` in 4-bit, computes its own loss on each cluster's 8 loss probes. Score = max(0, L_c(r) − L_c^teacher): the loss the learner could still remove (RHO-LOSS-style). The teacher's losses are the same in every run, so they're computed once for the whole project (§8.2): load the 7B model, score the probes, save the losses, then unload it. Runs read the saved losses.
- **RAND.**
- **Deferred in the one-week profile (spec kept for later):**
  - **T-LLM:** an LLM judge, by default Olmo 3 7B Instruct in 4-bit (verify the exact HF id). Fallback: `allenai/OLMo-2-1124-7B-Instruct`, whose 4,096-token context needs compact prompts.
    - Once at the start: the judge writes a short description of each cluster from 5 sample prompts.
    - Each round: it sees a shortlist of 24 candidate clusters (up to 12 it picked in the previous two rounds, filled with random active clusters), with each cluster's description, current probe loss and recent change. It returns JSON naming k = 8 clusters to study next.
    - Validate the JSON against a schema, retry up to 2 times, then fall back to uniform over the shortlist. Log the failure rate.
    - p = uniform over its picks, mixed with ε uniform.
  - **T-LLM-BLIND:** the same judge with a random 24-cluster shortlist and no learner numbers.

## 8. Compute and budgets

### 8.1 Accounting

- Count every pass, in categories. Charged to the run: training, probing (rounds 1–7), weight-change gradients (the backward pass only), generation for solve rates, T-LEARN's training and predictions, and judge calls (deferred). One-time work and logging-only work get their own categories (§8.2) and aren't charged.
- Unit: analytic FLOPs from actual token counts.
  - Forward = 2·N per token.
  - Backward = 4·N per token for full FT, 2·N per token for LoRA.
  - Generation = 2·N per prompt or generated token.
  - N = parameter count of the model doing the pass.
  - Put the formulas, with docstrings, in `compute.py`.
- Also log measured GPU-seconds per category (CUDA events).

### 8.2 Budgets

- **Primary:** F = FLOPs of training once on the data budget (§0.1), at the mean example length, with no overhead. Every method stops when its charged total (training plus its own selection overhead) reaches F. So RAND trains on the whole budget, and selection methods train on fewer examples, because their overhead is part of the cost.
- **One-time rule:** work whose result is the same in every run (same model, same data, nothing that depends on the run's seed or training) is computed once, cached and not charged to any run. That covers:
  - embedding and clustering the pool
  - the base model's round-0 probe losses (the starting point for LP, GOLD-ref and T-LEARN, and the basis of STATIC-E2H's ranking)
  - MID-PPL's whole-pool scoring
  - AI2-SFT's reference probe losses (GOLD-ref)
  - the 7B teacher's probe losses (T-EXCESS)

  Charging these per run wouldn't make sense anyway: scoring the whole pool for MID-PPL costs more than a full training run. Cache them under `cache/` (gitignored), keyed by the model name and a hash of the probe set and settings, so a changed probe set can't silently reuse old numbers. Report their FLOPs and GPU-seconds in `results/one_time_costs.csv`, with a column listing which methods use each item. Anything that depends on the run's own training is charged to that run.
- **Expected overhead** (LoRA; lower for full FT): with 8 loss probes and 7 charged rounds, about 10% of F for most adaptive methods, about 14% for WC runs and about 3–4% for T-LEARN. The static methods (RAND, MID-PPL, STATIC-E2H) have none. M2 reports measured numbers.
- **Secondary** (deferred in the one-week profile; if time: the best measure × 2 seeds): train on exactly the data budget, and report overhead separately.
- **Exp 3 views** (both active; read from the logged curves, no extra runs):
  - Wall-clock-matched: each method's target loss at RAND's total wall-clock time (per-run time; one-time work excluded).
  - One-time costs added: each method's target loss at F minus its own one-time costs. This shows what T-EXCESS's 7B scoring would cost if it were charged.
  - Both are approximate and slightly pessimistic for the slower or costlier method, because its LR hasn't finished decaying at the read-off point.
- **Logging-only work** (the end-of-run probe measurement, periodic eval, and probe losses or WC numbers in runs that don't select with them) goes in a `logging` category and isn't charged.

### 8.3 Run directory

`runs/<YYYYMMDD>_<exp>_<method>_s<seed>/` contains:

- `config.yaml` (resolved)
- `env.json` (git commit and dirty-tree flag, package versions, GPU, precision setup)
- `metrics.jsonl` (step, loss, LR, FLOPs used, peak memory)
- `selection.jsonl` (per step: example IDs, cluster IDs)
- `scores.jsonl` (per round, per cluster: raw score, rank score, p, probe loss, solve rate if any, and every WC number in WC runs; the end-of-run measurement is marked as logging only)
- `compute.jsonl` (FLOPs and GPU-seconds by category)
- `eval.jsonl`
- `summary.json`

## 9. Training defaults (finalized in M2)

- bf16 autocast and PyTorch SDPA attention (don't build flash-attn). Use gradient checkpointing only if memory requires it.
- **Precision:** trainable weights (the LoRA adapters; all weights in full FT) stay in fp32. That's standard mixed precision, and it gives WC-Count's "changes the bf16 copy" test (§4) a clear meaning. For LoRA, the frozen base weights stay in bf16. Log the precision setup in `env.json`.
- Max length per §0.1.
- **LoRA (main grid in the one-week profile):** r = 64, α = 128, all linear layers.
- **Full FT (M5 repeat only):** AdamW with 32-bit states if they fit, else 8-bit AdamW from bitsandbytes (WC measures must then dequantize v). fp32 weights plus 32-bit states take about 16 bytes per parameter, which may not fit in 24 GB; M0 checks.
- Warmup 3%, then linear decay to 10% of peak. The schedule follows the fraction of F used (training plus charged overhead), so every run finishes its decay exactly when it reaches F. Effective batch ≈ 64 examples. One pass, no repeats.
- **LR search in M2:** LoRA {5e-5, 1e-4, 2e-4}, using RAND on dev data with half-budget runs. If M5 runs, also try full FT {1e-5, 2e-5}, one half-budget run each. The τ search is described in §5.
- Full plan only: M2 measures per-run times for full FT and LoRA and recommends which mode runs the main grid. LoRA saves only about a quarter to a third of compute per token, so the bigger levers are max length, data budget and pool size.

## 10. Evaluation

- **Every run:**
  - target loss on the held-out eval set (real clusters only, plus per-cluster loss), measured each round and at the end
  - at the end: GSM8K test, the generated math set (500), IFEval, and the KodCode held-out pass rate (200 problems)
- **If vLLM is unavailable** or fails its check, evaluate every run with HF on fixed subsets (GSM8K 500, generated math 300, IFEval 300, KodCode 100), the same subsets for all runs, and use the full sets only for finalists.
- **Finalists only** (the top 3 of Exp 1a, plus RAND and AI2-SFT): MATH-500, HumanEval+ and MBPP+ (EvalPlus).
- **Generation:** greedy. vLLM is allowed in its own environment, for evaluation only, after a check: on 200 GSM8K problems, vLLM and HF generation must agree within 1 accuracy point. For LoRA runs, merge the adapters before vLLM evaluation (or use vLLM's LoRA support).
- **Harness check (M2):** our GSM8K score for AI2-SFT must match OLMES (`allenai/olmes`, in its own environment) within about 2 points at matched settings.
- **Math checker:** extract the final answer (`\boxed{}`, `####`, or the last number), normalize it (commas, units, fractions vs decimals) and compare with sympy. Unit-test it on known right and wrong pairs, including 1/2 vs 0.5.
- **Code checker:** extract the first Python code block (or the whole reply), write it where the KodCode/EvalPlus tests expect it (check the format in M0), and run the tests in the sandbox with a 10 s timeout per problem by default. Pass = all tests pass. Unit-test it with known-correct, wrong and infinite-loop solutions.
- **Generated math set:** 500 procedurally generated multi-step word problems (2–5 steps), with answers computed in Python and a fixed seed. Store the generator code and a hash of the data.
- Report mean ± std over seeds, and compare against RAND seed by seed where possible.

## 11. Experiments

The one-week scope is in §0.2; the full-plan scope is in parentheses. Every experiment queue runs seed-major (every method for seed 0, then seed 1, then seed 2), so complete seeds exist if time runs out.

**Exp 1a – loss-based measures (RQ1).** LoRA, 3 seeds.
- Selectors: LP-rel, LP-abs, WC-Adam, WC-Count (variant chosen in M2), GOLD-ref. GOLD-self is computed afterwards from the logged probe losses (§13, A6).
- Baselines: RAND, HIGH-LOSS, MID-PPL, STATIC-E2H.
- Reference: AI2-SFT.
- That's 27 runs. (Full plan: also UNIF, LOW-LOSS, GOLD-self and a second WC-Count variant as selectors, FULL, and secondary-budget runs.)
- Diagnostics in every run: each cluster's share of training over time, and the NOISE and REPEAT shares.

**Exp 1b – loss vs correctness (RQ1).** LoRA, 2 seeds.
- New runs: LP-solve and GOLD-solve. They use solve rates on verifiable clusters (math and KodCode) and the loss-based version of the same measure elsewhere.
- Compare against the Exp 1a runs of LP-rel, GOLD-ref and RAND. Report generation cost separately. (Full plan: 3 seeds, plus SPACE.)

**Exp 2 – order (RQ2).** For the best Exp 1a measure, take the exact example IDs used at each step and retrain from the base model on those same examples in four orders:
- original (a replication check)
- shuffled
- reversed
- easy→hard by base-model loss (reuse MID-PPL's cached per-example scores)

All four replay the original run's per-step learning rates (from its `metrics.jsonl`), so the "original" replay should reproduce the original run and only the order differs. 2 seeds (8 runs). There's no selection overhead, so compute is equal by construction. (Full plan: also a constant-LR arm, 3 seeds.)

**Exp 3 – teachers (RQ3).** LoRA, 3 seeds: SELF (reused), T-LEARN, T-EXCESS, RAND (reused). Report the primary view plus the two curve-based views in §8.2 (wall-clock, and one-time costs added). (Full plan: also T-LLM and T-LLM-BLIND.)

**M5 repeat (if time).** Full FT for RAND, LP-rel and the best measure, 2 seeds, run overnight. (Full plan: the three best measures plus RAND, MID-PPL and LP-rel, 3 seeds.)

**Tier 3:** deferred; see M9–M11 in §14.

## 12. Cut order (one-week profile)

Apply only with the user's approval, when behind the §0.3 day targets or over the GPU-time estimate. Cut in this order:

1. Skip the M5 repeat and every "if time" item.
2. Exp 3: T-LEARN and T-EXCESS with 2 seeds.
3. Exp 2: keep only original vs shuffled.
4. Exp 1b: GOLD-solve only.
5. Exp 1a: drop WC-Count as a selector (WC-Adam runs still log it). Run STATIC-E2H with 2 seeds.
6. Data budget 8k, or max length 768.

## 13. Figures, tables and analysis

**Paper spine (main text):**
- **F1:** target loss vs compute for Exp 1a, plus **Table 1**: benchmarks for every method (Exp 1b rows included).
- **F2:** each cluster's share of training over time, including NOISE and REPEAT, for RAND, HIGH-LOSS and the best measure, with a small human-likeness inset.
- **F3:** Exp 2 order replay.
- **F4:** Exp 3 teachers (primary and wall-clock views, with each method's one-time cost in the caption), plus a small full FT vs LoRA table if M5 ran.

**Appendix:**
- **A1:** Exp 1b, loss vs correctness.
- **A2:** full FT vs LoRA curves, if M5 ran.
- **A3:** compute breakdown by category, the one-time costs table, and the Exp 3 "one-time costs added" view (§8.2).
- **A4:** cluster purity.
- **A5:** joint experiments with the teammate, if available.
- **A6:** GOLD-self after the fact. From the GOLD-ref runs' logged probe losses, compute the scores GOLD-self would have given at each round (using only data up to that round), and compare its cluster rankings with GOLD-ref's, round by round (rank correlation). This asks whether "partially known" can be judged without a reference model.

**Human-likeness analysis** (from logs, no extra training):
- Does selection move from easier to harder clusters over time?
- Does a cluster's share drop once its probe loss plateaus ("boredom")?
- Are NOISE and the mastered REPEAT cluster avoided?

Compare these qualitatively with human findings: people avoid what they've already mastered and choose what to practice by learning progress (Ten et al., 2021).

**Tables:** CSV in `results/`, plus LaTeX (booktabs) snippets in `results/tables/`.

## 14. Milestones and acceptance checks

Every milestone follows the same steps:

1. Write a short plan in `docs/STATUS.md`.
2. Build the simplest implementation that passes.
3. Run the tests and acceptance checks.
4. Write `docs/reports/M<k>.md`, including progress against the day targets in §0.3.
5. Commit.
6. **Stop for approval.**
7. Push and tag.

### Tier 1 — must have

**M0 — Setup and pilot (day 1)**
- Repo scaffold, uv env, CUDA check (`nvidia-smi`, `torch.cuda.is_available()`), `.gitignore`, README, `docs/STATUS.md`, `git init`. Ask for the GitHub remote.
- Download the base model, AI2-SFT, the embedding model, the Tulu mixture and KodCode. Verify KodCode's HF id, fields, difficulty labels and test format.
- Report:
  - per-source counts and token lengths, and the share each source loses at the max length
  - which Tulu sources have extractable final answers
  - KodCode counts by difficulty
  - the KodCode learnability check (§2.1) and the resulting difficulty decision

  Propose the pool composition; the user approves it.
- Build the MVP pool (10k, K = 16, NOISE, REPEAT). Report the purity table and the split-disjointness check.
- On the 4090, for OLMo 2 1B with LoRA and with full FT at max length 1,024 (and 2,048 for reference), measure: max micro-batch, tokens/s, peak memory, whether gradient checkpointing is needed, and whether 32-bit AdamW states fit. Also measure generation throughput with HF.
- `--fast-dev-run` completes with no NaNs.
- Estimate the time per run at the one-week settings (§0.1). If it's over about 30 min, propose adjustments.
- **Acceptance:** a report with all of the numbers above; tests pass; the user has approved the pool composition.

**M1 — MVP: the smallest complete experiment (day 2)**
- MVP pool; LoRA on OLMo 2 1B; coreset 2k.
- Selectors: RAND, HIGH-LOSS, LP-rel. Primary budget, with round 0 cached under the one-time rule (§8.2) from the start. 2 seeds.
- Eval: target loss, plus 100 GSM8K train problems and 50 held-out KodCode problems, only to prove the math and code paths work.
- MVP versions of F1 and F2.
- These may exist now, with no implementation behind them: the selector interface (`init`, `score_round`, `sampling_probs`, `update`) and config fields for budget mode, measures and teachers.
- **Acceptance:**
  1. One command runs all MVP runs; one command makes the figures from `runs/` alone.
  2. Same seed → identical selection sequence; different seeds give different sequences.
  3. All methods end within 1% of the same total FLOPs with their LR decay finished, and RAND trains on more examples.
  4. Target loss falls under RAND. NOISE probe loss never drops meaningfully below the uniform-guessing level.
  5. HIGH-LOSS spends clearly more of its budget on NOISE than RAND does. LP-rel's NOISE share falls to about RAND's level or below after the first few rounds. If not, the pipeline is broken and must be debugged. This is a sanity check, not a result.
  6. The math checker and the code sandbox pass their unit tests on known right and wrong cases.
  7. All tests pass. Total MVP wall time ≲ 2 h.
- Draw no conclusions about which method is better from M1.

**M2 — Full-scale pipeline (day 3)**
- Main pool per §0.1 (50k, K = 32), with decontamination.
- Wire up every eval tier. Set up the vLLM environment and run its check (or set up the HF subset fallback). Run the OLMES harness check. Build the generated math set.
- Tune the shared hyperparameters on dev at half budget: the LoRA LR (§9) and τ (§5). Freeze them in `docs/STATUS.md`.
- Extend the one-time cache (§8.2) to the main pool for Exp 1a: round-0 base-model probe losses, AI2-SFT's reference probe losses and MID-PPL's pool scores. Start `results/one_time_costs.csv`.
- **WC check:** compute every WC number on one of the τ-tuning runs (logging only), report the pass rates separately for LoRA's A and B matrices, and propose the WC-Count variant (§4).
- Report eval numbers for the base model and AI2-SFT, the time per run, the measured selection overhead (§8.2), and a GPU-hour estimate for the active scope (§0.2). If it doesn't fit the day targets, propose cuts (§12).
- End the report with one command that launches the whole Exp 1a queue in `tmux`, seed-major, skipping runs that already have a `summary.json`. That way the user can approve it and start it before bed on day 3.

**M3 — Exp 1a (days 3–4).** 27 runs (§0.2). Results table, F1, F2, and a plain-language summary that includes negative results.

**M4 — Exp 1b (days 4–5).** 4 runs. Table, A1, and the generation-cost breakdown.

### Tier 2 — reduced scope, in this order

- **M6 — Exp 2, order replay (day 5).** 8 runs (F3).
- **M7 — Exp 3, teachers (day 5).** First compute the 7B teacher's probe losses once (one-time, §8.2). Then T-LEARN and T-EXCESS, 6 runs (F4).
- **M5 — Full-FT repeat (if time, overnight).** 6 runs (A2, plus the F4 table).
- **M8 — Joint experiments.** Run by the teammate where possible (§15).

### Tier 3 — deferred

- **M9 — 7B scale check:** LoRA (QLoRA on the 4090, or a rented GPU) on `allenai/OLMo-2-1124-7B`: best measure vs RAND vs LP-rel.
- **M10 — RL (GRPO) track:** LoRA, starting from the RAND SFT checkpoint, trained on the verifiable clusters (math and KodCode). Per-prompt pass rates from the rollouts give solve rates for free. Compare RAND, GOLD-solve and LP-solve at equal compute. TRL is allowed for this milestone. This overlaps SEC and SPaCe; say so.
- **M11 — Part 1 comparability extras:**
  - EXP3S-LP: LP-rel scores fed into Part 1's Exp3.S bandit with sliding-quantile scaling.
  - A from-scratch arm: our measures and NOISE/REPEAT in a small from-scratch setup.

### Final

**M12 — Paper assets (day 6).** Final spine figures and Table 1, the appendix figures, the human-likeness analysis, and `docs/RESULTS.md` summarizing every result with links to its run directories.

## 15. Teammate's work and joint experiments

**Part 1 (the teammate's separate repo):** a LLaMA-style nanoGPT (124M) trained from scratch on SlimPajama-6B's 7 source domains, with a Graves et al. (2017) Exp3.S bandit choosing the domain. What we know comes from a Gemini-written summary, so confirm details with the teammate.

- The natural mix beat uniform, which beat prediction gain (`pg`).
- Their diagnosis: same-batch `pg` favors high-variance domains; reward scaling drifted as the LR decayed; switching domains every step may cause interference.
- **Their planned follow-ups belong to them; don't implement them.** These are the transfer ablations and a two-stage curriculum with LR-normalized rewards and a natural-prior bandit.
- Lessons already built into our design: RAND as the natural mix, held-out probes, rank-normalized scores, mixed batches.

**M8 — Joint experiments.** In the one-week profile, the user asks the teammate to run these on their own setup (their code, their compute), using the spec below. Store their summarized metrics and figures in `results/joint/`, along with their commit hash.

- **J1 — what vs when:** add a replay sampler that follows a given per-step domain sequence. Run (a) `pg`'s exact sequence, which should reproduce their `pg` result within noise, and (b) the same domain counts in random order. Use the same config as their L4 comparison (1,500 iters, 262,144 tokens/iter, LR 1e-3 → 1e-4, warmup 100). At least 2 seeds.
- **J2 — noise domain:** add an 8th domain of random token sequences (uniform over the vocabulary). Rerun `pg` and `natural`, with noise at 5% natural weight. Measure the share of steps spent on noise and the validation losses.

If the teammate can't run them, run J1 only on the 4090 after Tier 1. In that case:
- First ask the user for the teammate's repo URL, the `pg` run's `curriculum_log.jsonl`, and confirmation that the teammate agrees.
- Clone outside this repo (e.g. `../nanogpt-acl`) and work on a new branch there. Never push to their main branch, and ask before pushing anything to their repo.
- Note the hardware difference (their Colab L4 vs our 4090).

## 16. References

- **PROGRESS** (CVPR 2026): learning-progress cluster selection for vision-language instruction tuning at a 20% budget.
  - Its loss-based variant nearly matched its LLM-judge variant.
  - Shuffling the selected data hurt performance.
  - A low softmax temperature caused mode collapse.
  - It uses 10% random exploration.
- **SPaCe** (Do et al., 2025) and **SEC** (Chen et al., COLM 2026): bandits over data clusters or categories for RL fine-tuning of text LLMs.
- **ODM** (Albalak et al., 2023) and **ADO** (Jiang et al., ICLR 2025): online domain selection during pretraining. ADO forecasts per-domain loss with scaling laws, which is the idea behind GOLD-self.
- **RHO-LOSS** (Mindermann et al., ICML 2022): prioritizing data with high reducible loss relative to a reference model, which is the idea behind T-EXCESS.
- **Graves et al.** (ICML 2017): learning-progress signals for curricula; gradient-based ones are biased toward noisy tasks.
- **MAGELLAN** (Gaven et al., ICML 2025): an LLM agent predicts its own competence and learning progress.
- **Wu et al.** (ICLR 2021): curricula help mainly with limited budgets or noisy data.
- **Luo et al.** (ICLR 2026): LR decay hides curriculum benefits.
- **Marion et al.** (2023): middle-perplexity data pruning.
- **Xia et al.** (Findings of EMNLP 2025): random selection is hard to beat in large-scale SFT.
- **Biderman et al.** (TMLR 2024): LoRA learns less and forgets less, and is sensitive to LR and rank.
- **Linke et al.** (JAIR 2020) and **Kingma & Ba** (2015): under Adam, weight change mostly reflects step size.
- **KodCode** (Xu et al., Findings of ACL 2025): 447K synthetic coding problems with verified solutions and unit tests.
- **Tülu 3** (Ai2, 2024) and **OLMo 2** (Ai2, 2025): our fine-tuning data and model family.
- **Ten et al.** (Nature Communications 2021): humans choose what to practice by learning progress.
