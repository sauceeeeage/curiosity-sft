# Exp 3 follow-ups (approved with M7, STATUS decision 33): plan and pre-set reading

**Status:** approved Dec 4, 2026 (decisions 33.3 and 33.4). Everything on this page was written **before any follow-up run**. The results are reported whatever they are. Tables: `scripts/exp3_followups_results.py` → `results/exp3-followups/`.

## 1. T-LEARN seeds 3–4 (decision 33.3)

**Why:** in M7, T-LEARN was −0.0004 vs RAND on 3/3 seeds, but two of the three seeds were ties (−0.00003). RAND and WC-Count (SELF) already have seeds 3–4 from Exp 1a, so 2 more T-LEARN runs give 5 paired seeds.

**Runs:** `configs/exp3/t-learn.yaml`, seeds 3 and 4 (`scripts/exp3_tlearn_s34.sh`), right after M5. The config is unchanged from M7.

**Pre-set reading (the user's rule, decision 33.3):**
- **Primary target loss:** T-LEARN "beats RAND" only if it is lower than RAND on **all 5 paired seeds**. Otherwise it is reported as a tie with RAND.
- **Macro target loss:** the same rule, labeled exploratory.
- **Also reported, with no decision attached:** T-LEARN vs SELF on the same 5 seeds, and the benchmarks.
- No extra seeds for T-EXCESS.

## 2. T-LLM-SHUFFLED ablation (decision 33.4; optional, after the T-LEARN seeds)

**Why:** in M7, T-LLM (the judge sees the learner's numbers) did worse than T-LLM-BLIND on every seed. But T-LLM's design also lists its own picks from the previous two rounds first, and the judge favours the top of the list. So the M7 report couldn't say whether the numbers or the self-reinforcing list order caused the gap.

**Method:** the same as T-LLM in every respect except the order of the shortlist.
- The same composition: up to 12 of its picks from the previous two rounds, filled with random active clusters.
- The same descriptions, probe losses and changes; the same k = 8 picks and the same sampling.
- The shortlist is shuffled before the judge sees it, so its previous picks can still appear, just not listed first.
- Code: `TLLMShuffled` in `src/curiosity/selectors/teachers_llm.py`. Config: `configs/exp3/t-llm-shuffled.yaml`, a copy of `t-llm.yaml` that differs only in `method`.
- **Tests:** unit tests show the same clusters as T-LLM's shortlist in a random permutation, with the numbers still shown. The Exp 3 GPU test runs it to the round-2 checkpoint, then checks the resume reproduces the same selections.

**Runs:** seeds 0–2, after the T-LEARN seeds (about 0.7 GPU-h).

**What each comparison isolates:**
- **T-LLM − T-LLM-SHUFFLED:** the list order alone. The two methods have the same shortlist composition, the same numbers and the same judge.
- **T-LLM-SHUFFLED − T-LLM-BLIND:** the learner's numbers, plus the guaranteed recent picks in the shortlist. BLIND's shortlist is fully random.

**Pre-set reading (proposed by me, Dec 4, before the runs; the same "all paired seeds" rule as for T-LEARN):**
- **"The list order hurts T-LLM":** T-LLM-SHUFFLED is lower than T-LLM on all 3 seeds.
- **"The numbers (with recent picks) hurt":** T-LLM-SHUFFLED is higher than T-LLM-BLIND on all 3 seeds.
- Both can hold. If neither holds, the cause stays unresolved at this sample size, and the report says so.
- Target loss is primary. Benchmarks are secondary, and differences under about 1.5 points can come from evaluation noise alone (M6 §5).
- **Diagnostics, as in M7:**
  - repeated picks from the last two rounds;
  - the share of picks from the first third of the list. Every T-LLM-SHUFFLED list is in random order, so all its rounds count.
  - REPEAT and NOISE picks;
  - effective clusters.
- **Expectation, stated so it can be checked:** if the order drives T-LLM's self-reinforcement, T-LLM-SHUFFLED should repeat fewer of its previous picks than T-LLM's 66%.
