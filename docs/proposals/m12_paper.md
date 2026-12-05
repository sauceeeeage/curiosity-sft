# M12 proposal: what goes in the 4 main pages, and what goes in the appendix

Dec 5, 2026 (decision 36.6). **Assumption:** 4 pages of content in AAAI two-column format (text block 7 × 9 in, columns 3.3 in), with references and the appendix not counted. That leaves room for about 2 columns of figures and tables and about 5.5 columns of text (≈ 3,000 words).

## Main pages: 4 figures and Table 1 (PLAN §13's spine)

| Item | Size | Content | Change from the current version |
|---|---|---|---|
| **F1** | full width × 2.0 in | Exp 1a: (a) target loss minus RAND over compute; (b) final target loss minus RAND, per seed and mean, for all 9 methods | Drop the raw-loss panel (the curves overlap); fit the legend inside 7 in (now 8.3 in wide) |
| **Table 1** | column width | Every Exp 1a and Exp 1b method: target loss minus RAND (k/3), GSM8K, generated math, IFEval, KodCode, probing overhead | Exp 1b rows added; finalist benchmarks (MATH-500, HumanEval+, MBPP+) move to the appendix |
| **F2** | full width × 1.8 in | Each cluster's share of training over time, NOISE and REPEAT highlighted, for RAND, WC-Count and **LP-rel**; inset: difficulty of the chosen data | LP-rel replaces HIGH-LOSS (question 1) |
| **F3** | column width × 2.2 in | Order: final target loss minus the selector's own order, per seed. Rows: WC-Count shuffled and reversed; LP-abs shuffled; cleaned hard-to-easy and easy-to-hard; M6 easy-to-hard | One panel; LP-abs and the follow-up arms added; per-round panels move to the appendix |
| **F4** | column width × 1.8 in | Exp 3, equal compute: each teacher minus RAND, per seed (T-LEARN, T-EXCESS, SELF, T-LLM-BLIND, T-LLM) | The equal-time panel moves to the appendix; the caption says the views agree and gives the one-time costs |

## Results that get a sentence in the text (in reading order)

1. **Setup:** equal FLOPs including each run's own selection overhead; target loss is primary; benchmark differences under ~1.5–2 points are within evaluation noise.
2. **RQ1:** no measure beats RAND (all 9 worse on 3/3 seeds; best, WC-Count, +0.0012; for scale, 5× the data gains 0.032). Level-based measures tie the baselines; change-based ones (LP) trail [exploratory]. LP-rel over-picks the duplicated REPEAT cluster (5.9% vs 2.1%). Correctness-based curiosity (Exp 1b) doesn't help either.
3. **RQ2:** orders without a trend barely matter (WC-Count +0.0007, LP-abs +0.0012), and the shuffle was never better on 6 of 6 seed pairs (post hoc, one clause). Sorting by difficulty hurts (+0.080; cleaned +0.042 and +0.025), and "easy" turns out to mean short replies, which the model copies.
4. **RQ3:** no teacher beats RAND. The two cheap teachers beat SELF mainly by probing less. The LLM judges are worst (they concentrate the data, pick REPEAT, and show position bias).
5. **Robustness (one sentence each):** full fine-tuning gives the same picture (2 seeds). With 20% of the pool replaced by junk, still no measure beats RAND on 3/3 seeds (UNIF does best), and mismatched-reply junk fools every loss-based measure.
6. **Discussion, the link to Part 1:**
   - pg's gap to natural is mostly *which* domains it picks (84%); its order costs less, and less reliably.
   - In both parts, the junk share is highest early, then falls.
   - Up-weighting small domains or clusters doesn't pay on the macro loss.
7. **Limitations:**
   - one learner (1B; M9 cut);
   - LoRA for the main grid;
   - 3 seeds;
   - one data pool.

## Appendix

- **A1 Exp 1b:** loss vs correctness figure; solve-rate churn.
- **A2 Full FT vs LoRA (M5):** figure, small table, the natural-warmup ablation (post hoc).
- **A3 Compute:**
  - the breakdown by category;
  - the one-time costs table;
  - Exp 3's equal-time and one-time-costs-added views (F4's second panel).
- **A4 Clusters:** purity and short descriptions of the 32 clusters.
- **A5 Junk-cluster stress test:** table, junk shares, junk ranks.
- **A6 Exp 2 follow-ups:**
  - table and per-round panels;
  - reply length and empty replies;
  - the constant-LR arm.
- **A7 T-LLM ablation (shortlist in random order):** its row, plus the re-pick and position-bias numbers.
- **A8 Joint experiments (M8):**
  - the replication gate;
  - J1 decomposition table and per-domain figure;
  - J2 noise cost and noise-timing table.
- **A9 Exp 1a extras:**
  - every cluster's share over time;
  - planted-cluster shares;
  - macro loss and seeds 3–4;
  - length preference;
  - the finalist benchmarks.
- **A10 Methods notes:** evaluation noise; bf16 gradients.

## Questions

1. **F2's methods.** PLAN §13 fixes RAND, HIGH-LOSS and the best measure. I recommend LP-rel instead of HIGH-LOSS: it carries the memorization finding (REPEAT) and the early-NOISE observation shared with Part 1. HIGH-LOSS's pull toward NOISE would move to A9. Or keep PLAN's version?
2. **Two log-only analyses from PLAN §13 aren't done yet:**
   - GOLD-self after the fact (would GOLD-ref's scores have looked the same without a reference model?);
   - the "boredom" check (does a cluster's share drop once its probe loss plateaus?).
   
   They're CPU-only, about 1–2 h together. Do them for the appendix, or drop them?
3. **Page rule.** If references or the appendix count toward the 4 pages, the appendix shrinks to what fits.
