# Exp 3 follow-ups: T-LEARN on 5 seeds, and the T-LLM shortlist-order ablation

**Date:** Fri Dec 4, 2026 (day 2). **Status:** results, for review. Both follow-ups were approved with M7 (STATUS decision 33.3–33.4). The plan and the pre-set readings were written before the runs (`docs/proposals/exp3_followups.md`). T-LEARN's wording follows decision 34.2.

- **Every number** comes from `scripts/exp3_followups_results.py` → `results/exp3-followups/`.
- **Run directories:**
  - `runs/20261204_exp3_t-learn_s{3,4}`;
  - `runs/20261204_exp3_t-llm-shuffled_s{0,1,2}`.
  - RAND and SELF (WC-Count) reuse the Exp 1a runs, including their seeds 3–4. T-LLM and T-LLM-BLIND reuse the M7 runs.
- **What was run:**
  - T-LEARN seeds 3–4: Dec 4 15:19–15:45, right after M5.
  - T-LLM-SHUFFLED seeds 0–2: Dec 4 15:55–16:35, right before M8 phase 1.
  - No failures.

## 1. T-LEARN on 5 paired seeds

**Why:** in M7, T-LEARN was −0.0004 vs RAND on 3/3 seeds, but two of those seeds were ties (−0.00003). Seeds 3–4 make 5 paired seeds.

**Pre-set reading (decision 33.3):** T-LEARN "beats RAND" only if it is lower on all 5 paired seeds; otherwise it is a tie. The same rule applies to the macro loss, labeled exploratory.

**Result (decision 34.2 wording):**
- T-LEARN **ties RAND** on target loss: lower on 3 of 5 seeds, mean +0.0000.
- It is **lower than SELF on 5/5** seeds (−0.0015).
- **[exploratory]** It is lower than RAND on the macro loss on 5/5 seeds (−0.0030). The macro loss is an exploratory metric, but its rule was fixed before seeds 3–4 ran.

#### Tables (from `results/exp3-followups/tables.md`)

T-LEARN minus the reference, same seed. Loss: negative = better; benchmarks: positive = better. (k/5) = seeds on which T-LEARN is better.

| Reference | Target loss | Macro target loss (exploratory) | GSM8K | Gen. math | IFEval | KodCode |
|---|---|---|---|---|---|---|
| RAND | +0.0000 (3/5) | -0.0030 (5/5) | -0.8 (2/5) | -0.1 (3/5) | +0.7 (4/5) | -1.2 (1/5) |
| SELF (WC-Count) | -0.0015 (5/5) | -0.0021 (5/5) | -0.3 (2/5) | -0.3 (2/5) | +1.8 (4/5) | -0.5 (2/5) |

Per seed (T-LEARN minus the reference):

| Seed | Target loss − RAND | Macro − RAND | Target loss − SELF | Macro − SELF |
|---|---|---|---|---|
| 0 | -0.00003 | -0.00200 | -0.00146 | -0.00203 |
| 1 | -0.00119 | -0.00477 | -0.00202 | -0.00253 |
| 2 | -0.00003 | -0.00297 | -0.00138 | -0.00194 |
| 3 | +0.00045 | -0.00257 | -0.00118 | -0.00173 |
| 4 | +0.00095 | -0.00275 | -0.00161 | -0.00216 |

- Pre-set reading, target loss (primary): T-LEARN is lower than RAND on 3 of 5 paired seeds → **tie with RAND**.

- Pre-set reading, macro target loss (exploratory): T-LEARN is lower than RAND on 5 of 5 paired seeds → **beats RAND**.

**In plain language:**
- The small win over RAND in M7 doesn't hold up with more seeds: seeds 3 and 4 both came out slightly behind RAND.
- T-LEARN's advantage over SELF holds on every seed. It reaches about the same choices as SELF with a third of the probing cost (M7).
- On the loss that weights every cluster equally, T-LEARN is a little better than RAND on every seed. So it seems to spread the gains across clusters more evenly, at no cost to the natural-mix loss. That metric is exploratory, so treat it as a secondary observation.

## 2. T-LLM-SHUFFLED: is it the list order or the numbers?

**Why:** in M7, the LLM judge that sees the learner's numbers (T-LLM) did worse than the one that doesn't (T-LLM-BLIND). But T-LLM also lists its own previous picks first, so the two causes were mixed up.

**What T-LLM-SHUFFLED is:** the same as T-LLM in every respect except one: the shortlist is shuffled before the judge sees it. So the judge's previous picks are still on the list, just not first.

**Pre-set readings (written before the runs):**
- "the list order hurts T-LLM" if SHUFFLED is lower than T-LLM on all 3 seeds;
- "the numbers (with recent picks) hurt" if SHUFFLED is higher than BLIND on all 3 seeds.

**Result: neither reading holds.** At 3 seeds, the ablation doesn't separate the two causes.
- SHUFFLED is lower than T-LLM on 1 of 3 seeds (mean −0.0016).
- It is higher than BLIND on 2 of 3 seeds (mean +0.0027).
- It is still far behind RAND on every seed (+0.0083, 0/3).
- Seed 1 is the outlier: 0.8615, against 0.8677 and 0.8678 on seeds 0 and 2.

#### Tables (from `results/exp3-followups/tables.md`)

Seeds 0–2, mean ± std.

| Method | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode | Examples | REPEAT | NOISE | Effective clusters |
|---|---|---|---|---|---|---|---|---|---|---|
| RAND | 0.8574 ± 0.0006 | 0.9357 ± 0.0012 | 31.6 ± 1.2 | 46.1 ± 3.1 | 20.5 ± 2.2 | 10.3 ± 1.4 | 9,977 | 2.1% | 2.1% | 32.7 |
| T-LLM | 0.8672 ± 0.0020 | 0.9478 ± 0.0023 | 34.3 ± 0.8 | 46.9 ± 1.8 | 14.0 ± 3.4 | 7.0 ± 0.0 | 8,678 | 9.1% | 1.1% | 23.3 |
| T-LLM-BLIND | 0.8629 ± 0.0007 | 0.9430 ± 0.0018 | 32.4 ± 3.1 | 45.0 ± 1.9 | 16.6 ± 3.5 | 8.0 ± 0.0 | 9,633 | 5.2% | 2.0% | 27.5 |
| T-LLM-SHUFFLED | 0.8657 ± 0.0036 | 0.9466 ± 0.0037 | 30.0 ± 0.7 | 41.9 ± 3.1 | 13.6 ± 2.9 | 8.5 ± 1.7 | 8,620 | 6.5% | 0.6% | 24.5 |

Paired, same seed. Loss: negative = better. (k/3) = seeds on which T-LLM-SHUFFLED is better.

| Comparison | Target loss | Macro target loss | GSM8K | Gen. math | IFEval | KodCode |
|---|---|---|---|---|---|---|
| T-LLM-SHUFFLED − T-LLM (list order) | -0.0016 (1/3) | -0.0012 (2/3) | -4.3 (0/3) | -5.0 (0/3) | -0.4 (1/3) | +1.5 (3/3) |
| T-LLM-SHUFFLED − T-LLM-BLIND (numbers + recent picks) | +0.0027 (1/3) | +0.0036 (0/3) | -2.4 (1/3) | -3.1 (0/3) | -3.1 (0/3) | +0.5 (1/3) |
| T-LLM-SHUFFLED − RAND | +0.0083 (0/3) | +0.0109 (0/3) | -1.5 (0/3) | -4.2 (1/3) | -6.9 (0/3) | -1.8 (0/3) |

- Pre-set reading, list order: T-LLM-SHUFFLED is lower than T-LLM on 1 of 3 seeds → **not shown**.
- Pre-set reading, numbers (with recent picks): T-LLM-SHUFFLED is higher than T-LLM-BLIND on 2 of 3 seeds → **not shown**.

Judge diagnostics (as in M7; seeds 0–2):

| Method | Picks from the first third of a random-order list | Picks repeated from the last 2 rounds (their share of the shortlist) | REPEAT picked / shortlisted | NOISE picked / shortlisted | Failed attempts |
|---|---|---|---|---|---|
| T-LLM | 58% of 24 | 66% (44%) | 18 / 19 | 1 / 14 | 0 of 21 |
| T-LLM-BLIND | 54% of 168 | – | 10 / 17 | 3 / 12 | 0 of 21 |
| T-LLM-SHUFFLED | 35% of 168 | 65% (46%) | 13 / 15 | 0 / 12 | 0 of 21 |

[post-hoc] Per run (LLM judges, seeds 0–2): target loss and the share of training examples from REPEAT.

| Method | Seed | Target loss | REPEAT share | Examples |
|---|---|---|---|---|
| T-LLM | 0 | 0.8673 | 7.3% | 8,228 |
| T-LLM | 1 | 0.8692 | 9.4% | 9,181 |
| T-LLM | 2 | 0.8652 | 10.4% | 8,625 |
| T-LLM-BLIND | 0 | 0.8632 | 4.3% | 9,575 |
| T-LLM-BLIND | 1 | 0.8622 | 5.0% | 9,682 |
| T-LLM-BLIND | 2 | 0.8634 | 6.4% | 9,641 |
| T-LLM-SHUFFLED | 0 | 0.8677 | 10.3% | 8,740 |
| T-LLM-SHUFFLED | 1 | 0.8615 | 0.6% | 8,876 |
| T-LLM-SHUFFLED | 2 | 0.8678 | 8.6% | 8,244 |

- [post-hoc] Spearman ρ over these 9 runs: REPEAT share vs target loss +0.77 (p = 0.02); examples trained vs target loss -0.50.

**What the diagnostics add [exploratory]:**
- **The list order isn't what makes T-LLM re-pick its own clusters.**
  - With the list shuffled, the judge still picks a cluster from its previous two rounds 65% of the time. Those clusters make up only 46% of its list.
  - T-LLM, with them listed first: 66% of picks, against 44% of the list.
  - The plan's stated expectation was that, if the order drove the repeats, SHUFFLED would repeat fewer than 66%. It didn't. So the judge prefers its recent picks for some other reason, plausibly what it reads about them (their numbers or descriptions).
- **The position bias appears only when the judge has nothing but descriptions.**
  - With the numbers shown and the list in random order, SHUFFLED takes 35% of its picks from the first third of the list, about chance (33%).
  - BLIND, also with random-order lists but no numbers, takes 54%.
- **[post-hoc] The duplicated REPEAT cluster may be what costs the LLM judges most.**
  - Across the 9 LLM-judge runs, the more a run trained on REPEAT, the higher its loss (Spearman ρ = +0.77, p = 0.02).
  - SHUFFLED's seed 1 had REPEAT on its list only once and never picked it. It trained on 0.6% REPEAT (against 7–10% for the other T-LLM and SHUFFLED runs) and is the best of the 9 runs. It is still behind RAND.
  - This is a correlation over 9 runs, found after the fact. Runs that trained on more examples also did a bit better (ρ = −0.50), so it isn't a clean causal reading.

**In plain language:** shuffling the list didn't clearly change how well the LLM judge chooses. The judge keeps coming back to the clusters it picked before, whether or not they are listed first. The runs that kept choosing the duplicated cluster did worst. For the paper, M7's open question ("is it the numbers or the list order?") stays open at 3 seeds. The one thing we can now say is that the list order doesn't drive the judge's habit of re-picking.

## 3. Caveats

- **3 seeds for the ablation, 5 for T-LEARN.** A method no better than its reference wins on all 3 seeds 1 time in 8, and on all 5 seeds 1 time in 32.
- **SHUFFLED's seeds vary a lot** (std 0.0036, the largest of any Exp 3 method), mostly because of seed 1. The paired differences swing by seed.
- **The judge-diagnostic readings are exploratory, and the REPEAT correlation is post-hoc.** Neither was used for a decision.
- **Reused runs:** RAND, SELF, T-LLM and T-LLM-BLIND are earlier runs (Exp 1a and M7), not reruns. The ablation only adds a subclass that shuffles the list. It doesn't change their code paths, and the T-LLM-BLIND GPU test passed after the merge.

## 4. GPU-hours

| Work | GPU-hours |
|---|---|
| T-LEARN seeds 3–4 (2 runs, 13.1 min each) | ≈ 0.45 |
| T-LLM-SHUFFLED seeds 0–2 (3 runs, 13.1–13.3 min each, including judge loading) | ≈ 0.65 |
| GPU tests before the ablation (T-LLM-SHUFFLED, T-LLM-BLIND) | ≈ 0.1 |
| **Total** | **≈ 1.2** |
