# Status

Living checklist. Protocol: `docs/PLAN.md` (one-week profile, §0, is active). Rules: `CLAUDE.md`.

## Calendar

Day 0 = Wed Dec 2, 2026 (setup started in the evening). **Day 1 = Thu Dec 3** for the PLAN §0.3 day targets.

| Day | Date | Target (PLAN §0.3) |
|---|---|---|
| 1 | Thu Dec 3 | M0 done; M1 started |
| 2 | Fri Dec 4 | M1 done |
| 3 | Sat Dec 5 | M2 done; Exp 1a overnight |
| 4 | Sun Dec 6 | Exp 1a done; build Exp 1b/2/3 pieces |
| 5 | Mon Dec 7 | Exp 1b, 2, 3 runs; M5 overnight if time |
| 6 | Tue Dec 8 | M12 figures and tables |
| 7 | Wed Dec 9 | Buffer |

## Milestones

| Milestone | State |
|---|---|
| M0 Setup and pilot | **approved** Dec 2; tagged `m0`; report `docs/reports/M0.md` |
| M1 MVP | **approved** Dec 3; tagged `m1`; report `docs/reports/M1.md` |
| M2 Full-scale pipeline | **approved** Dec 3; tagged `m2`; report `docs/reports/M2.md` |
| M3 Exp 1a | **approved** Dec 3; tagged `m3`; report `docs/reports/M3.md` (revisions per decision 29 in progress); 45 runs, best measure = WC-Count |
| M4 Exp 1b | **approved** Dec 3; tagged `m4`; report `docs/reports/M4.md`; 6 runs; both solve variants worse than their loss-based parents and RAND |
| M6 Exp 2 | **approved** Dec 4; tagged `m6`; report `docs/reports/M6.md`; 16 runs, no failures; replication exact; order barely matters except a strict easy-to-hard sort (+0.080) |
| Exp 2 follow-ups (added after M6, decision 32.2) | **accepted** (decision 33.5); done Dec 4 10:03 (GPU check + 8 runs, no failures); report `docs/reports/exp2_followups.md`, for review; tables `scripts/exp2f_results.py` → `results/exp2-followup/`. Cleaned easy-to-hard still +0.042 vs shuffled (M6: +0.080), hard-to-easy +0.025 (both 3/3 worse); constant LR makes easy-to-hard worse (+0.085, 2 seeds). Added after the runs: the loss-per-token sort is also a reply-length sort; the easy-to-hard models answer briefly or not at all (15–64% empty IFEval replies; M6's easy-to-hard too) |
| Junk-cluster stress test | **accepted** (decision 33.5); done Dec 4 05:39 (18 runs, no failures); report `docs/reports/junk_stress.md`, for review; tables `scripts/junk_results.py` → `results/junk20/`. Junk costs RAND +0.0050 (informative); no measure beats RAND on all 3 seeds (GOLD-ref −0.0004, WC-Count −0.0006, both 2/3; LP-rel +0.0022, 0/3); UNIF is best (−0.0016 vs RAND, 3/3); mismatched-reply junk passes every loss-based measure, and GOLD-ref ranks it highest |
| M7 Exp 3 | **approved** Dec 4 (decision 33.2); tagged `m7` (runs Dec 4 05:44–08:20, 12 runs, no failures; end-of-run subset measurement 10:03–10:15); report `docs/reports/M7.md`; tables `scripts/m7_results.py` → `results/exp3/`; F4 `figures/exp3_f4_teachers.*`. vs RAND: T-LEARN −0.0004 (3/3, but two seeds are ties), T-EXCESS +0.0000, SELF +0.0012, T-LLM +0.0099, T-LLM-BLIND +0.0056; T-LEARN and T-EXCESS beat SELF (3/3) mainly through lower overhead; follow-ups (decision 33): T-LEARN seeds 3–4 after M5 (pre-set: beats RAND only if lower on all 5 paired seeds), optional T-LLM ablation with a random-order shortlist |
| M5 Full-FT repeat | **approved** Dec 4 (decision 34); tagged `m5` (report `docs/reports/M5.md`). 6 runs Dec 4 13:22–15:19 (`scripts/m5_queue.sh`; no failures); tables `scripts/m5_results.py` → `results/m5/`; A2 `figures/m5_a2_full_vs_lora.*`. Full FT, vs RAND (0.8561): WC-Count +0.0017 (0/2), LP-rel +0.0038 (0/2); same order as LoRA (+0.0011, +0.0045 on seeds 0–1). Full FT minus LoRA: −0.0007 to −0.0020 for every method (2/2). Settings: LR 2e-5 (search: 1e-5 0.9193, **2e-5 0.9157**, 4e-5 0.9217), `wc_count_x1` (not saturated), fp32 WC pass (option B, decision 33.1), 8-bit AdamW. 7 setup attempts failed on memory (`runs/_failed/`); post-hoc natural-warmup ablation (decision 34.4) done Dec 4 21:15: +0.0018 vs RAND (uniform warmup +0.0017) → the warmup isn't the explanation (report §7) |
| M9 7B scale check | **cut for time** (decision 36.5, Dec 5); listed as a limitation in `docs/RESULTS.md` (1B learner only) |
| M8 Joint | **approved** Dec 5 (decision 36.1); tagged `m8`; report `docs/reports/M8.md` (wording of the cross-part observations revised, decision 36.3). LP-abs order replay (decision 35.5) report `docs/reports/lpabs_order_replay.md` **approved** (decision 36.2). 12 runs, no failures: phase 1 (seed 1337) Dec 4 16:35–20:12; phase 2 (seed 1338) 21:15–00:44; J2 control (natural without noise, seeds 1337 and 1338, decision 35.3) Dec 5 00:44–02:28; ≈ 8.8 GPU-h. **J1(a) gate** [pre-set]: step-0 PASS (10.723997 vs 10.724002); final macro PASS at the edge (4.1967 vs their unrounded 4.2465, −0.0499); same-batch training losses agree to within 5e-5 for steps 0–3, then drift gradually and change sign (numerical drift L4 vs 4090, not a setup difference); natural vs their L4 natural +0.060 (not a gate). **J1** (macro; which domains = shuffled pg counts − natural, which order = pg's order − shuffled): seed 1337 +0.360 / +0.177, seed 1338 +0.664 / +0.023; pg's gap to natural is mostly which domains (84% on average). **J2:** noise costs natural +0.364 / +0.469 macro (same seed); pg + noise +0.36 / +0.35 vs its no-noise sequence; pg's noise picks front-loaded (13–17% of the first 200 steps). Tables `scripts/m8_results.py` → `results/joint/`; figure `figures/m8_j1_per_domain.pdf`. Setup: local clone `../nanoGPT-joint`, branch `joint-m8` (pushes disabled; commit 9fc0876 adds the control as `PHASE=3`), own uv env (approved packages only); teammate agreed (decision 33.8); we run J1 and J2 (decisions 31.2, 32.5–32.10) |
| M12 Paper assets | **approved** (decision 38), tagged `m12` (`docs/reports/M12.md`); paper fixes per decision 39 (report §8). Proposal approved with changes (decision 37). Main figures F1–F4 at exact AAAI sizes and Table 1 (`scripts/paper_figures.py` → `figures/paper/`, `results/paper/`, `results/tables/table1.tex`); appendix figures (A1–A9) and 31 appendix tables (`scripts/appendix_tables.py` → `results/tables/appendix/`); boredom check, GOLD-self after the fact and its junk-test table (`scripts/human_likeness.py` → `results/human_likeness/`, ≈ 25 min CPU). Figure text 8 pt everywhere (`style.py`). pytest 142 passed, 24 skipped (GPU). **Approved** Dec 5 (decision 38); tagged `m12`. Decision 38 follow-ups **done** Dec 5 (M12 report §7): F3-wide, F1-alt, A4 cluster table (2 parts), appendix table sizes re-measured with `aaai2027.sty`, RESULTS wording, paper skeleton in `paper/` (AuthorKit27; builds with no errors via `scripts/build_paper.py`; `references.bib` 27 entries, 1 TODO) |
| Overnight Dec 6: follow-ups after Exp 3 (decision 40) | **done, for review** (Dec 6 05:18–09:54, unattended); report `docs/reports/overnight_2026-12-06.md`; 21 GPU runs, no failures (≈ 4.6 GPU-h); all exploratory. **Junk test with T-LEARN** [pre-set]: beats RAND (5/5, −0.0032) and UNIF (5/5, −0.0017); lower than WC-Count 5/5 (−0.0026); post-hoc diagnostic: its teacher under-predicts the mismatched-reply clusters (rank 0.21 vs WC-Count's 0.73) and rarely re-measures them, so the gain is a prediction error, not junk detection. **Main pool RAND/T-LEARN seeds 5–9:** 5 complete pairs, adapters kept; old held-out scores only (secondary, no conclusion; primary = fresh test set). **CPU analyses** (`results/overnight/`): E T-LEARN ablation (pre-set choice: pretrained teacher, no measuring; rank corr. 0.933 vs 0.885), A mid-run gaps, D exhaustion (none in main/junk20 runs), C small clusters, B equivalent data (proposal: RAND at 0.5×F, ≈ 0.5 GPU-h) |
| Follow-ups Dec 6 afternoon (decisions 41–42) | **done, experiments wrapped up** (queue Dec 6 15:21 – Dec 7 03:31, unattended; 72 jobs ok, ≈ 10.6 GPU-h); report `docs/reports/followups_2026-12-06.md`; all exploratory, labeled "follow-ups after Exp 3" (post hoc where marked). **Power outage 16:44** (41.1–41.3): one run lost and rerun; queue made restart-safe. **Pre-set:** T-LEARN beats RAND on the topic-balanced loss (fresh balanced set, 5/5, −0.0040; same on the rebuilt sets); PRETRAIN-T beats RAND on both losses; RAND-short rule not met because RAND-short is better on the main test (matched on topic-balanced +0.0001, better on main −0.0020, 5/5). Items 3, 4, 7 cancelled for scope (42.1). Post hoc: WC-ONCE, SHORT-N, RAND-STEPS, C, E2 (42.3). Figures S1–S3, P1–P3, Table 1 v2 (42.4) |
| Paper typeset (decision 43) | **for review** (Dec 9): `paper/draft.md` v3 (the user's text, drafted with Claude in chat) typeset in `paper/main.tex` (AAAI-27 kit), Part 2 only, PRETRAIN-T in the main text under the reframed headline; new Figure 1 (equivalent data vs share of the budget spent measuring); figures and tables from `scripts/paper_figs.py`, build `scripts/build_paper.py`; `paper/main.pdf` committed (reproducible). Main text ≈ 4.6 pages after the user's cuts (43.7); no open `\todo`; no GPU used |

## M7 plan

- [x] M7 runs: T-LEARN, T-EXCESS, T-LLM, T-LLM-BLIND × seeds 0–2 (`scripts/m7_queue.sh`, tmux `m7`; Dec 4 05:44–08:20, 2.6 h; no failures; nothing else on the GPU and no heavy CPU/disk work, decision 31.2)
- [x] End-of-run target loss on the 500-example round subset for the curve views (`scripts/end_subset_loss.py`, logging only; 18 runs incl. Exp 1a RAND and WC-Count; every full-set loss reproduces the logged one)
- [x] Tables, views (primary, wall-clock, wall-clock incl. judge load, one-time costs added), judge and T-LEARN diagnostics (`scripts/m7_results.py` → `results/exp3/`); F4 (`scripts/make_figures.py --exp exp3`); `docs/reports/M7.md`
- [x] User approval (Dec 4, decision 33.2); pushed; tagged `m7`
- [x] T-LEARN seeds 3–4 after M5 (decision 33.3; `scripts/exp3_tlearn_s34.sh`; Dec 4 15:19–15:45, no failures). Pre-set reading (`scripts/exp3_followups_results.py` → `results/exp3-followups/`): target loss vs RAND lower on 3/5 seeds → **tie**; macro (exploratory) lower on 5/5 (−0.0030) → beats RAND; vs SELF lower on 5/5 (−0.0015)
- [x] Optional: T-LLM ablation with a random-order shortlist, seeds 0–2 (decision 33.4). Branch `exp3-tllm-shuffled` merged at the queue boundary (c26578c); CPU suite and GPU tests passed; runs Dec 4 15:55–16:35, no failures. Pre-set readings: neither holds (lower than T-LLM on 1/3, higher than BLIND on 2/3); still +0.0083 vs RAND (0/3). [exploratory] Re-picks recent clusters 65% (46% of its list), so the list order doesn't drive the repeats. Report `docs/reports/exp3_followups.md` (with the T-LEARN 5-seed result)
- [x] Caveat added to the M7 report: the judges' design puts 90% of each round's data on 8 clusters (decision 33.4)

## M6 plan

- [x] Exp 2 runs: 4 orders × seeds 0–2, then the constant-LR arm (original, shuffled × seeds 0–1) (`scripts/m6_queue.sh`, tmux `m6`; Dec 3 22:24 – Dec 4 01:38; no failures)
- [x] Replication check: the original replay's adapter is byte-identical to its WC-Count source on all 3 seeds; target loss diff +0.00000
- [x] Table, F3, difficulty per eighth, easy-to-hard composition, evaluation noise (`scripts/m6_results.py`, `scripts/make_figures.py --exp exp2`); `docs/reports/M6.md`
- [x] Finding: vLLM benchmark scores of identical adapters differ by up to 1.5 points (24–43% of replies differ); sd of a difference 0.5–0.9 points (`results/exp2/eval_noise.csv`). Proposed: no protocol change; report the noise size in the paper
- [x] User approval (Dec 4); pushed; tagged `m6`
- [x] Repeat-evaluation check (decision 32.1): WC-Count s0's adapter evaluated 3 more times (`scripts/eval_repeat.sh`, Dec 4 05:39–05:44; `scripts/eval_repeat_results.py` → `results/eval_repeat/`). The 3 repeats differ from each other as much as the run and its replay (21–46% of replies); score std 0.2–0.8 points, range up to 2.0. The noise comes from the vLLM evaluation itself. Written up as an addendum to M6 report §5.

## M4 plan

- [x] Merge `m4-m7-build` (c9a344e); decisions 29.7–29.9 in code (constant-LR warmup, T-LEARN 25% in total, T-EXCESS bf16); CPU suite 116 passed
- [x] Solve probes for the main pool: 9 verifiable clusters (6 math, 3 code) × 16 = 144 (`results/main/solve_probes.json`); T-LEARN cluster features
- [x] Full test suite incl. GPU tests: 130 passed (incl. GPU determinism, **Exp 1a regression: all 10 methods reproduce their runs' selections and losses to the round-1 checkpoint**, Exp 2 original replay reproduces WC-Count s0), 2 failed, 3 skipped (needed M7 inputs). Both failures were tiny-budget test artifacts (one 64-example step = 13–23% of F; one example ≈ 0.3% of F): fixed the tests (16-example steps, one-example lower bound), not the loop; Exp 1b GPU tests then passed (`logs/pytest_gpu_*.log`)
- [x] M7 one-time inputs: 7B teacher probe losses (bf16, 20 GPU-s, peak 19.6 GB), judge cluster descriptions (`results/main/cluster_descriptions.csv`); Exp 3 GPU tests: T-EXCESS, T-LEARN passed; T-LLM, T-LLM-BLIND passed after a fix (no teacher.jsonl record for rounds where the judge didn't run)
- [x] MID-PPL finalists (decision 29.4): above RAND on HE+ and MBPP+ on 3/3 seeds, below on MATH-500 (M3 report §4)
- [x] Exp 1b runs: LP-solve, GOLD-solve × seeds 0–2 (`scripts/m4_queue.sh`, tmux `m4`; 115.8 min, no failures)
- [x] Table, A1, generation-cost breakdown, answer churn (`scripts/m4_results.py`, `scripts/make_figures.py --exp exp1b`); `docs/reports/M4.md`
- [x] User approval (Dec 3); pushed; tagged `m4`

## M3 plan

- [x] Exp 1a queue: 10 methods × seeds 0–2 (30 runs), seed-major; no crashes
- [x] Best measure by decision 26: **WC-Count** (0.8586; WC-Adam 0.8589, GOLD-ref 0.8590)
- [x] Additions (decision 27): seeds 3–4 for RAND, UNIF, LP-rel, WC-Count; τ sensitivity (0.25, 1.0); secondary budget (exactly 10k); FULL (50k)
- [x] Finalists (MATH-500, HumanEval+, MBPP+): top 3 by mean final target loss other than RAND (UNIF, WC-Count, HIGH-LOSS) + RAND, seeds 0–2
- [x] Tables (`scripts/m3_results.py` → `results/exp1a/`, `results/tables/exp1a_table1.tex`), F1, F2, appendix figures (`scripts/make_figures.py --exp exp1a`)
- [x] IFEval/EOS check requested by the user (CPU only): no EOS problem (`results/exp1a/ifeval_eos_check.json`)
- [x] `docs/reports/M3.md`; commit
- [x] User approval (Dec 3); pushed; tagged `m3`
- [x] Report revisions (decision 29.1–29.5): macro target loss as an exploratory column incl. seeds 3–4; soften reason 1; multiple-comparisons sentence; MID-PPL finalists; wording

## M2 plan

- [x] Main pool: 50k (48k real + 1k NOISE + 1k REPEAT), K = 32, 13-gram decontamination (GSM8K test, MATH-500, HumanEval+, MBPP+, IFEval, 500 GSM8K-train dev problems); purity and per-cluster checkable share (decision 16)
- [x] Exp 1a selectors: UNIF, MID-PPL, STATIC-E2H, LP-abs, GOLD-ref, WC-Adam, WC-Count (+ RAND, HIGH-LOSS, LP-rel); WC numbers (all variants, A/B split); unit tests; fast-dev on the MVP pool
- [x] Eval tiers wired: every-run (GSM8K test, generated math 500, IFEval, KodCode 200), HF-subset fallback, finalists (MATH-500, HumanEval+, MBPP+ via EvalPlus test suites in our sandbox), dev (500 GSM8K train); generated math set built
- [x] vLLM environment + check (200 GSM8K): **gap 1.5 points (fails by 0.5)**; full-set evidence 1.14 points → decision for the user
- [x] OLMES environment installed
- [x] OLMES harness check: OLMES 52.01% vs ours 52.16% (vLLM) / 51.02% (HF); all 1,319 prompts identical → passes
- [x] Tuning at half budget on dev: LR {5e-5, 1e-4, 2e-4} (RAND) → 2e-4; τ {0.25, 0.5, 1.0} (LP-rel) → 1.0 (both at grid edges; freeze pending user decision D1)
- [x] WC check on the τ = 0.5 run: bf16 count saturates because of LoRA B; A-only doesn't → propose `wc_count_x1_A` (decision D2)
- [x] Check-5b information (NOISE/REPEAT by round) on the τ = 0.5 run: NOISE share falls below RAND after round 4; REPEAT never runs out, stays top-ranked
- [x] One-time caches for the main pool: round-0 probe losses, AI2-SFT reference probe losses, MID-PPL pool scores; `results/one_time_costs.csv`
- [x] Eval numbers for the base model and AI2-SFT (every-run + finalists); merge-fidelity check passes (36.0% vLLM merged vs 35.5% HF unmerged)
- [x] Time per run ≈ 17 min, overhead ≈ 10% (15% WC), active scope ≈ 14.2 GPU-h; Exp 1a configs (recommended values) + queue command; `docs/reports/M2.md`
- [x] User decisions D1–D4 (Dec 3); approved; pushed; tagged `m2`

## M1 plan

- [x] One-time cache (keyed by model + token-id hash): base-model round-0 probe and eval-subset losses; AI2-SFT reference probe losses; `results/one_time_costs.csv`
- [x] Score-based selection machinery (PLAN §5): rank-normalize, softmax with τ, ε-uniform mix, mixed batches, uniform warmup before round 1
- [x] Selectors: HIGH-LOSS, LP-rel (plus RAND); probing in rounds 1–7 charged for score-based methods
- [x] Determinism (strict deterministic algorithms, deterministic loss sums) + checkpoint/resume; GPU tests pass
- [x] End-of-run generation eval: 100 GSM8K train (dev) problems, 50 held-out KodCode problems
- [x] One command runs all 6 MVP runs; one command makes MVP F1 and F2 from `runs/`
- [x] AI2-SFT's loss on the NOISE probes: 12.73 (base 13.93, uniform 11.52), so GOLD-ref's "nothing learnable" rule won't fire for NOISE
- [x] Acceptance checks: all pass except 5b at the 2k MVP budget (passes in a 4k debugging run); `docs/reports/M1.md`; commit
- [x] Check 5b accepted as an MVP-scale effect (Dec 3); approved; pushed; tagged `m1`

## M0 plan

- [x] git init, `.gitignore`, `pyproject.toml` (approved deps only), uv + Python 3.12, CUDA check
- [x] README, package layout, this file
- [x] Downloads: OLMo-2-0425-1B, OLMo-2-0425-1B-SFT, bge-small-en-v1.5, tulu-3-sft-mixture, KodCode-V1, GSM8K
- [x] Verify KodCode id, fields, difficulty labels, test format
- [x] Data report: per-source counts, token lengths, share lost at 1,024; Tulu sources with extractable final answers; KodCode counts by difficulty; subsets needing third-party libraries
- [x] Minimal math answer extractor + code sandbox (with unit tests), needed by M0's checks
- [x] KodCode learnability check: easy 24.0%, medium 11.0% → easy + medium
- [x] User approved pool composition (Dec 2): as proposed, 1,024 tokens for every source
- [x] GPU benchmarks (LoRA and full FT at 1,024 and 2,048); HF generation throughput
- [x] MVP pool (10k, K = 16, NOISE, REPEAT, splits), purity table, split-disjointness test
- [x] Minimal training loop (RAND only) + FLOPs accounting + run dirs; `--fast-dev-run` passes with no NaNs
- [x] Time-per-run estimate: ≈ 13–20 min (no cut needed)
- [x] `docs/reports/M0.md`, commit, `gh repo create curiosity-sft --private` (no push)
- [ ] After approval: first push, tag `m0`

## Approved decisions and protocol clarifications

Approved by the user on Dec 2, 2026 (M0 kickoff).

1. **M0 builds early pieces it needs.** Minimal, unit-tested math answer extractor and code sandbox; a minimal training loop with RAND as the only selector. No other selectors before M1.
2. **Tulu source names.** The sources to drop (Aya, hard-coded) are matched by what they are, not by the literal names in PLAN §2.1; the exact `source` strings are listed in the M0 report.
3. **Training settings not fixed by PLAN §9:** AdamW betas (0.9, 0.999), weight decay 0, gradient clipping at norm 1.0, LoRA dropout 0. No sequence packing; each 64-example step is sorted by length into micro-batches to cut padding.
   **Loss normalization:** the loss is divided by the total assistant-token count of the whole 64-example step (not averaged per micro-batch), so the split into micro-batches does not change the gradient. Covered by a unit test.
4. **NOISE and REPEAT are inside the pool** (main: about 48k real + 1k NOISE + 1k REPEAT; MVP: about 9.6k + 200 + 200). The examples used to build them are removed from the real data. NOISE and REPEAT get their own cluster IDs; k-means runs on the real examples only.
5. **MVP held-out eval set:** 500 examples (main pool: 2,000, per PLAN §2.4).
6. **Budget stopping rule:** every method, RAND and MID-PPL included, stops when its charged FLOPs reach budget F, not at a fixed number of examples. MID-PPL fills its middle band until F is used.
7. **GPU sharing.** The 4090 also drives the desktop (about 2 GB in use). The user closes heavy GPU apps during timed runs. Every run logs other processes' GPU memory at start in `env.json`. Target peak memory ≤ about 21 GB.
8. **Target-loss eval schedule:** at rounds 1–7, a fixed stratified 500-example subset of the held-out eval set (the same for all runs); the full held-out set at the end. The Exp 3 wall-clock view counts only charged GPU time (training + charged overhead), not eval or logging.
9. **NOISE diagnostic.** NOISE loss starts above the uniform-guessing level and falls toward it early, so LP-rel may see "progress" on NOISE in early rounds. In M1, also report AI2-SFT's loss on the NOISE probes (GOLD-ref's "nothing learnable" check depends on it). Report it; don't patch it.
10. **KodCode prompts** include the expected function signature. The same prompt format is used in the SFT data, the learnability check and the KodCode eval. KodCode subsets/problems needing third-party libraries are dropped; the M0 report gives the counts.
11. **Decontamination (M2)** also covers the 500 GSM8K-train dev problems, because one Tulu source is built from GSM8K train.
12. **T-EXCESS precision (M7):** propose bf16 for the 7B teacher (fits for forward-only scoring) when M7 starts; 4-bit stays the default until approved.
13. **HF auth:** the cached `hf auth login` token is used implicitly; `HF_TOKEN` stays unset. The token is never printed, copied or logged.

## Approved after M0 review (Dec 2, 2026)

14. **Pool composition** (M0 report §3), approved as proposed: Tulu 90% with natural-mix source quotas filled from examples that fit; KodCode 10% (train split, instruct style, easy + medium at 73:27, tests import `solution`, stdlib only, reference solution passes in our sandbox with `from solution import *` prepended to the test); NOISE and REPEAT 2% each, built from single-turn hold-out examples. **Max length 1,024 tokens for every source.**
    - **Limitation (carry into the paper):** `personahub_math_v5` and `personahub_math_interm_algebra` keep only their shorter examples (≈ 25% and ≈ 52% fit), so long math solutions are underrepresented.
15. **N in the FLOPs formulas:** the parameters used in matrix multiplications for each token, i.e. every weight except the input embedding table (a lookup). LoRA adapters count for a LoRA learner: N = 1,327,630,336 for OLMo-2-0425-1B + LoRA r = 64. **The same rule applies to every model that does a pass, including the 7B teacher** (matmul weights only, no input embedding).
16. **Checkable clusters (for M2 → M4):** in M2, report the share of checkable examples in *every* cluster at K = 32, not only the count above 80%. If fewer than 4 clusters pass 80%, propose options before M4 (e.g. a 50% threshold with solve-rate probes drawn only from checkable examples).
17. **Time slack** (≈ 15 vs ≈ 24 GPU-hours estimated): kept as a buffer. Decide on the "if time" items after Exp 1a.

## Approved after M1 review (Dec 3, 2026)

18. **Check 5b** accepted as an MVP-scale effect (hand check + 4k debugging run validate the pipeline). In M2 it is information, not a gate: on one LP-rel τ-tuning run (K = 32), report by round
    - NOISE: probe loss, rank and share, against RAND's share and the 1/34 uniform-over-clusters level;
    - REPEAT: probe loss, rank and share, and the round it runs out (if it does), to tell "bored" from "ran out".
19. **Scope change: UNIF is back in Exp 1a**, 3 seeds, as a 10th method in each seed block (Exp 1a = 30 runs). Reason: M1 showed that sampling by cluster on its own shifts training toward small clusters; UNIF separates "curiosity" from "cluster balancing".
20. **New "if time" list**, run in this order only after Tier 1 and Tier 2 are done, and cut first if we fall behind:
    a. Secondary budget: the best Exp 1a measure trained on exactly 10k examples, 2 seeds.
    b. FULL: the whole 50k pool, 1 seed.
    c. Exp 2 constant-LR arm: original vs shuffled, 2 seeds.
    d. M5 full-FT repeat, as already planned.
    Everything else stays deferred.

## Engineering settings from M0 (not tuned hyperparameters)

- LoRA, max length 1,024: no gradient checkpointing; micro-batch budget 4,096 padded tokens (peak ≈ 17–18 GB); eval/probe micro-batch budget 16,384 tokens. Micro-batching doesn't change the gradient (decision 3).
- Full FT (M5 only): 32-bit AdamW doesn't fit; use 8-bit AdamW (bitsandbytes), PLAN §9 fallback.

## Approved after M2 review (Dec 3, 2026)

21. **D1, LR:** one extra RAND half-budget point at LR 4e-4; freeze whichever LR wins by the pre-set dev-loss rule, with no further extension even if it wins at the edge. Then regenerate the configs and launch Exp 1a without waiting for the user.
22. **D1, τ = 0.5 (deliberate deviation from the pre-set rule, which picked 1.0).** τ = 0.5 and τ = 1.0 differ by 0.0009 dev loss on one seed, which is a tie. At τ = 1.0, sampling over 34 clusters is so flat (top ≈ 4.5%, bottom ≈ 1.8%) that the measures could hardly differ from UNIF. τ = 1.0 is still tested in the sensitivity runs (decision 27).
23. **D2, WC-Count:** LoRA A matrices only, bf16 threshold (`wc_count_x1_A`).
24. **D3, Exp 1b:** 50% checkable threshold (9 clusters: 6 math, 3 code), with solve-rate probes drawn only from checkable examples. **Limitation (for the paper):** code solve rates come only from the KodCode part of mixed clusters.
25. **D4, vLLM** accepted for evaluation. **Note (for the paper):** absolute generation scores are shifted by about +1 point vs HF (GSM8K: +1.1 points on 1,319 problems); all runs use the same backend.
26. **"Best measure" rule, fixed before any results:** the curiosity measure (LP-rel, LP-abs, WC-Adam, WC-Count or GOLD-ref) with the lowest mean final target loss on the full 2,000-example held-out set over the 3 seeds of Exp 1a. Exp 2, Exp 3 and the additions below use it.
27. **Scope additions (run each after its milestone's planned runs).** If we fall behind, cut from the bottom up: 5, then 4, then M5, then the rest.
    1. The whole former "if time" list is active: secondary budget (best measure, exactly 10k examples, 2 seeds), FULL (whole 50k pool, 1 seed), Exp 2 constant-LR arm (original vs shuffled, 2 seeds), M5 full-FT repeat (RAND, LP-rel, best × 2 seeds).
    2. More seeds: seeds 3 and 4 in Exp 1a for RAND, UNIF, LP-rel and the best measure; a 3rd seed for Exp 1b and Exp 2.
    3. τ sensitivity: the best measure at τ = 0.25 and 1.0, full budget, 2 seeds.
    4. M7: add the LLM-judge teachers T-LLM and T-LLM-BLIND (PLAN §7 spec), 3 seeds. Cluster descriptions are one-time work. The judge doesn't fit on the GPU alongside training, so it is loaded each round, unloaded after, and that time is logged.
    5. M9 (7B scale check), after M7: QLoRA on OLMo-2-1124-7B, RAND vs LP-rel vs the best measure, 2 seeds. Measure the time per run first; ask before launching if it is over about 1.5 h per run.
    Still deferred: GRPO (M10), SPACE, GOLD-self as a selector, LOW-LOSS, M11.

## Approved during M3 (Dec 3, 2026)

28. **Exception to CLAUDE.md rule 1: build M4, M6 and M7 ahead, before M3 is approved**, on the branch `m4-m7-build` in its own git worktree (`../curiosity-sft-m4m7`). Rules:
    - Don't touch the main folder, its `.venv`, the vLLM environment or the M3 queue's tmux session while the queue runs (the queue starts a fresh process per run, so edits in the main folder would change later runs).
    - No GPU use from the branch until the queue has finished: no model loading, no GPU tests. CPU-only unit tests are fine.
    - Don't change how existing code behaves (training loop, existing selectors, accounting, data order): Exp 2's replays and Exp 3's SELF reuse Exp 1a runs. If shared code must change, add a regression test showing that an existing Exp 1a config still gives the identical selection sequence and losses.
    - Build in run order: M4, then M6, then M7 (T-LEARN, T-EXCESS, T-LLM, T-LLM-BLIND).
    - Nothing from the branch runs, merges or is pushed until the user approves M3. After that: merge, run the full test suite including the GPU tests, then the usual report and approval for each milestone.

## Approved after M3 review (Dec 3, 2026)

29. M3 approved; branch `m4-m7-build` merged into main (commit c9a344e). Decisions:
    1. **Macro target loss** (every cluster weighted equally): an exploratory column, labeled "added after Exp 1a; not used for any decision". Also computed on seeds 3–4 alone and on all 5 seeds for RAND, UNIF, LP-rel and WC-Count. Seeds 3–4 played no part in any choice, so they are the fair check of WC-Count's macro edge (2 of 3 seeds); it is described as a hypothesis unless it holds there.
    2. **Reason 1 softened:** UNIF trains on clusters equally but doesn't beat RAND on the macro loss either, so the natural-mix mismatch is only a partial explanation. The report leads with the bigger pattern: selection moves the loss by 0.001–0.004; 5× more data (FULL) moves it by 0.032.
    3. **Multiple comparisons:** the report says how many "3 of 3 seeds" benchmark wins chance alone would give, so isolated wins are not read as effects. Target loss is different: every method loses to RAND on every seed.
    4. **MID-PPL finalists** (3 seeds) are run too: it is the one method where loss and benchmarks disagree, and the loss-based finalist rule left it out.
    5. **Wording:** describe what the methods do, not what they "know" (e.g. WC-Count skipping NOISE and REPEAT may follow from its preference for short examples and large gradients). Keep the length caveat for WC and LP-abs.
    6. **M4:** solve-scored and loss-scored clusters are ranked separately (grouped ranks).
    7. **M6 constant-LR arm:** the mean of the source run's learning rates, after the same 3% warmup (the warmup ramps to that mean, then it is held).
    8. **T-LEARN:** about 25% of active clusters probed per round in total: 10% at random, the rest (about 15%) its top predictions. With 34 active clusters: 9 probed (4 random, 5 top).
    9. **T-EXCESS teacher in bf16.** The one-time teacher scoring runs when no other job uses the GPU. The T-LLM judge stays 4-bit (it shares the GPU with the learner).
    10. **Finalist rule** (top 3 by mean held-out target loss, other than RAND): confirmed.
    11. Junk-cluster stress test proposed here; approved as decision 30.1.

## Approved after M4 review (Dec 3, 2026)

30. M4 approved; pushed and tagged `m4`. Decisions:
    1. **Junk-cluster stress test, design A** (`docs/proposals/junk_stress.md`, fixed before any junk run):
       - Pool `junk20`: 39k clean real examples + REPEAT, plus 2 random-token and 2 mismatched-reply junk clusters of 2,500 each (20% of the pool together). The same clean held-out set, probes, benchmarks and FLOPs budget F as Exp 1a.
       - Methods RAND, UNIF, HIGH-LOSS (the check that the junk attracts a naive method), LP-rel, GOLD-ref and WC-Count; 3 seeds.
       - The frozen τ and ε are kept; the ≈ 4–5% junk floor they imply is accepted.
       - **Primary metric:** final target loss on the full clean held-out set.
       - **Main comparisons:** each curiosity measure (LP-rel, GOLD-ref, WC-Count) vs RAND and vs UNIF, same seed ("beats" = lower on all 3 seeds).
       - **The result is reported whatever it is.**
       - Prepared while M6 runs, without using the GPU. Runs right after M6, then M7.
    2. The old worktree folder `../curiosity-sft-m4m7` was removed (symlinks deleted first; nothing unique in it). The branch `m4-m7-build` is kept.
    3. The M4 report gains one observation, labelled as a pattern across experiments, not a pre-set test: the three measures built on round-to-round change (LP-rel, LP-abs, LP-solve) are the three worst curiosity measures across Exp 1a and 1b. The level-based ones (GOLD-ref, GOLD-solve) do better on target loss in both the loss and the correctness versions (3 of 3 seeds each).

## Updates during M6 review (Dec 4, 2026)

31. From the user (Dec 4):
    1. **Queue order after the junk test:** M7 → the Exp 2 follow-ups → M5 → M8 → the optional LP-abs replay → M9. If we fall behind, cut from the end.
    2. **M8 joint experiments: we run J1 and J2 ourselves** (the teammate won't), from the copy of their repo at `../nanogpt` (the user's permission to read it and run J1 and J2 from it). Rules:
       - `../nanogpt` itself stays untouched: no edits, checkouts or commits there. Work happens in a separate git worktree (or local clone) on a new branch, e.g. `../nanoGPT-joint`. Nothing is ever pushed to their remote.
       - Its own Python environment; ours is not changed. Packages beyond our approved list are named to the user before installing.
       - Only J1 and J2 (PLAN §15). The teammate's own planned follow-ups (transfer ablations, two-stage curriculum) are not implemented.
       - No GPU use and no heavy CPU or disk work (dataset download, tokenization) while M7 runs, because Exp 3's wall-clock view uses M7's run times. That work happens during the Exp 2 follow-ups or M5.
       - First a read-only inventory and a short report to the user, before building anything (done Dec 4: `docs/proposals/m8_joint.md`). If the pg log were missing, we would run pg ourselves (2 seeds) and replay our own sequences; it is present.

## Approved after M6 review (Dec 4, 2026)

32. M6 approved; pushed and tagged `m6`. Decisions:
    1. **Repeat-evaluation check: yes** (≈ 3 GPU-min): evaluate one existing adapter 3 more times with the same vLLM evaluation, to confirm that the benchmark noise comes from the evaluation itself.
    2. **Exp 2 follow-ups, labelled "added after M6".** Replays of WC-Count's examples in which the NOISE and REPEAT examples are spread at random positions (so the end of a sorted run isn't junk):
       a. **easy-to-hard, cleaned:** real examples sorted by base-model loss, lowest first; source LR; seeds 0–2.
       b. **hard-to-easy, cleaned:** the same sort, highest first; source LR; seeds 0–2.
       c. **easy-to-hard, cleaned, constant LR** (the same value and warmup as the existing constant-LR arm); seeds 0–1; compared with the existing shuffled constant-LR runs. The original order has no difficulty trend, so the existing arm couldn't test whether LR decay hides a curriculum effect.
       For each: loss, benchmarks, and what was trained early vs late per domain, to tell "easy-first hurts" from "bunching domains causes forgetting".
    3. **M5 full-FT LR search:** RAND at half budget with LR 1e-5, 2e-5 and 4e-5. Lowest dev loss wins; no extension past the grid.
    4. **WC-Count for full FT:** PLAN's original definition (all trainable weights, bf16 threshold). WC numbers are logged on one tuning run (logging only) and the PLAN §4 saturation rule is applied; if it saturates, the 10× threshold is used. **The result goes to the user before the M5 runs start.**
    5. **M8 works from a local clone** (`git clone ../nanogpt ../nanoGPT-joint`), not a worktree.
    6. **Packages approved for that separate environment only:** tiktoken, torch, numpy, tqdm, matplotlib, pyarrow, huggingface_hub.
    7. **J2 metrics:** primary = macro and natural-weighted val loss over the 7 real domains, plus the share of steps spent on noise. Also reported: the noise domain's own loss and their original metrics.
    8. **M8 design, two phases, seed 1337 to match their runs:**
       - Phase 1 (4 runs): J1(a) their pg sequence replayed; J1(b) the same domain counts shuffled; J2 pg with noise; J2 natural with noise.
       - **J1(a) runs first, as the replication check:** its step-0 loss should match their log, and its final losses should be close to their pg run (macro 4.25, natural-weighted 5.04). **If it is far off (more than about 0.05 macro), stop and report before running anything else in M8.**
       - Phase 2 (4 runs): the same 4 with a second seed, if time allows.
    9. **Queue order after the junk test:** M7 → Exp 2 follow-ups → M5 → M8 phase 1 → M8 phase 2 → optional LP-abs replay → M9. If we fall behind, cut from the end. The SlimPajama download and tokenization happen during the Exp 2 follow-ups or M5, not during M7. (Replaces 31.1.)
    10. The user sends the teammate the §7 message. **Setup can go ahead, but the M8 runs wait for the teammate's OK (or the user's).**

## Approved after M7 review and the M5 setup (Dec 4, 2026)

33. M7 approved; pushed and tagged `m7`. Decisions:
    1. **M5: option B** — the full-FT WC pass uses fp32 gradients (training stays bf16). `m5-wc-fp32` merged; the LoRA WC regression (WC-Count, WC-Adam: round-1 selections and losses identical) passed after the merge; M5 started right away (RAND, LP-rel, WC-Count × seeds 0–1, LR 2e-5, `wc_count_x1`). **The M5 report states that full-FT WC numbers use fp32 gradients while LoRA's use bf16, and that LoRA's were checked against fp32 (within 3%, ρ = 0.999).**
    2. **M7 approved.** Push and tag `m7`.
    3. **T-LEARN seeds 3–4: yes, right after M5.** Pre-set reading: T-LEARN "beats RAND" only if it is lower on **all 5 paired seeds**; otherwise it is reported as a tie. The same rule applies to the macro loss, labeled exploratory. No extra seeds for T-EXCESS.
    4. **Optional, after the T-LEARN seeds: one T-LLM ablation, seeds 0–2.** Same as T-LLM, but its shortlist is in random order (its previous picks can still appear, just not listed first). It separates the effect of the learner's numbers from the self-reinforcing list order. Also a caveat in the M7 report: part of the LLM judges' deficit may come from the design itself, which puts 90% of each round's data on 8 clusters.
    5. **Exp 2 follow-ups and the junk test: both accepted as written.** Keep the post-hoc labels (reply length, real examples trained).
    6. **Queue after M5:** T-LEARN seeds 3–4 → optional T-LLM ablation → M8 phase 1 → M8 phase 2 → optional LP-abs replay → M9. If we fall behind, cut from the end. (Replaces 32.9 from here on.)
    7. **Start `docs/RESULTS.md` now:** for each research question, plus the junk test and the methods findings, one or two sentences with the key numbers and links to the run directories and figures. The user writes the paper from it. Exploratory and post-hoc findings are marked as such.
    8. **M8: the teammate agreed.** It runs in the queue position above.

## Approved after M5 review (Dec 4, 2026)

34. M5 approved; pushed and tagged `m5` (with the earlier unpushed commits). Decisions:
    1. **M8: the teammate agreed (Dec 4).** M8 phase 1 runs after the T-LLM ablation, as queued, with the J1(a) replication gate: if J1(a)'s step-0 loss doesn't match the teammate's log, or its final macro loss is more than about 0.05 from their 4.25, M8 stops and is reported. Phase 2 follows only if phase 1 passes the gate.
    2. **T-LEARN 5-seed result, reported as written:** it ties RAND on target loss (lower on 3/5 seeds) and is lower than SELF on 5/5. It is lower than RAND on the macro loss on 5/5, an exploratory metric whose rule was fixed before seeds 3–4 ran. In `docs/RESULTS.md` with that wording.
    3. **M5's "the gap opens in round 1" observation stays exploratory** (M5 report and `docs/RESULTS.md`), described as a possible cold-start cost of the uniform warmup.
    4. **Optional ablation (post hoc; reported whatever it shows): WC-Count with a natural-mix warmup**, full FT, seeds 0–1: until round 1 it draws like RAND (the natural mix of the pool), then as usual. Runs after M8 phase 1, before phase 2.
       - **Pre-set reading** (its gap to RAND, same seed; the mean over seeds 0–1, per-seed values shown too):
         - within ±0.0005 → the full-FT deficit is mostly the uniform warmup;
         - +0.0010 or more → the warmup isn't the explanation;
         - anything in between → "partly".
       - (Not covered by the rule: a gap below −0.0005 would be reported as it is, as beating RAND, with the post-hoc label.)
       - **Done** Dec 4 20:12–21:15 (`scripts/m5_natwarm_queue.sh`): the Exp 1a GPU regression passed (10/10) first, then 2 runs, no failures. **Gap +0.0018 vs RAND (2/2 worse; uniform warmup +0.0017) → the warmup isn't the explanation.** [exploratory] The round-1 gap shrinks (+0.0010 vs +0.0028) but is back by round 2 (+0.0023). M5 report §7; `results/m5/natwarm*.csv`.

## Approved after the natural-warmup ablation and M8 phase 1 (Dec 4, 2026)

35. From the user (Dec 4, evening):
    1. **M5 addendum (§7) approved as written.** The natural-warmup ablation is a clean null under the pre-set reading; it stays labeled post hoc.
    2. **Pushed** (the four commits through 8ec32ab).
    3. **Addition to M8: J2 control, natural without noise on our GPU, seeds 1337 and 1338, right after phase 2.** It also completes J1: with it, pg's gap to natural splits into "which domains" (shuffled pg counts vs natural) and "which order" (pg's order vs shuffled), all on our hardware. Built as `PHASE=3 bash run_joint.sh` in `../nanoGPT-joint` (commit 9fc0876: the teammate's natural command on the original 7 domains; phases 1–2 unchanged). Queue `scripts/queue_after_m8.sh` (tmux `afterm8`, log `logs/queue_after_m8.log`; runs in `out_m8/natural_s{1337,1338}`, log `logs/m8_phase3.log`). **Done** Dec 5 00:44–02:28 (natural 3.6599 and 3.5483 macro; M8 report §2.2, §2.4).
    4. **The M8 report must include:**
       - **The J1(a) gate, explicitly:** step-0 loss vs their log; the final macro difference against their unrounded pg value; whether the gap grows gradually over training (numeric drift) or appears early (a setup difference). 0.05 is right at the gate's edge, so the numbers are shown.
       - **J1, descriptive only:** how pg's order differs from the shuffled one: the domain mix in the last 100–200 steps (the final evals are sensitive to the last steps' domains), the lengths of same-domain runs, and the per-domain loss curves.
       - **A cross-part pattern, labeled as an observation:** pg's noise picks are front-loaded, like LP-rel's and LP-abs's NOISE picks in Exp 1a and the junk test.
    5. **LP-abs order replay, after the J2 control:** the Exp 1a LP-abs runs (seeds 0–2) replayed in shuffled order with the source LR schedule; 3 runs (`configs/exp2-lpabs/order-shuffled.yaml`, generated by `scripts/make_exp_configs.py` with Exp 2's settings; only `exp` and `replay.source_method` differ from `configs/exp2/order-shuffled.yaml`). The source runs serve as the original order (the replay code reproduces its source byte for byte, M6).
       - **Pre-set reading** (shuffled minus original, target loss, same seed):
         - within ±0.002 → LP-abs's order doesn't matter either;
         - more than 0.002 on all 3 seeds → its order matters.
       - Applied as: "within ±0.002" to the mean over the 3 seeds, with per-seed values shown; any other outcome is reported as it is, as neither reading.
       - **Done** Dec 5 02:27–03:04 (3 runs, no failures; `docs/reports/lpabs_order_replay.md`). Shuffled minus original: mean +0.0012 (per seed +0.0006, +0.0029, +0.0000) → **reading: LP-abs's order doesn't matter either.** Seed 1 alone is outside ±0.002 (read per seed, it would be neither reading).

## Approved after M8 review (Dec 5, 2026)

36. From the user (Dec 5, early morning):
    1. **M8 approved.** Pushed (the six commits through 7b407ff) and tagged `m8`.
    2. **LP-abs order replay report approved.** The "mean within ±0.002" reading stands, since it was fixed before the runs; the per-seed values and the seed-1 caveat stay as written.
    3. **Wording, M8 report and `docs/RESULTS.md`:**
       - Cross-part noise observation: pg's early noise share mostly reflects its uniform start (12.5% per arm), while LP-rel and LP-abs rise above their warmup level in the first scored round. The shared pattern is "the junk share is highest early, then falls", not "all three are drawn to junk".
       - New observation: in both parts, up-weighting small domains or clusters doesn't pay. Checked before writing (`scripts/unif_cluster_weight.py`, post hoc): in Part 2, UNIF doesn't beat RAND on the macro loss (+0.0010, 2/5 seeds), but it does lower the loss a little on the clusters it up-weights (−0.0016, 4/5) while losing more on the rest (+0.0036, 0/5). So "not even on those domains" holds for Part 1 (pg) only; the text says so.
    4. **Pooled order observation in `docs/RESULTS.md`, labeled post hoc:** across the WC-Count and LP-abs replays, shuffled was never better than the selector's own order (6 of 6 seed pairs worse, mean +0.0009; `scripts/exp2_lpabs_results.py`); in Part 1, pg's order was worse than shuffled at both seeds, within seed noise.
    5. **M9 cut for time.** "1B learner only" is listed as a limitation in `docs/RESULTS.md`.
    6. **M12 started:** first a one-page proposal of what goes in the 4 main pages (figures, Table 1, which results get a sentence) and what goes in the appendix (the junk test, the Exp 2 follow-ups, M5, M8, Exp 1b, the T-LLM ablation); then the final figures and tables at AAAI sizes.

## Approved M12 proposal (Dec 5, 2026)

37. From the user (Dec 5, morning):
    1. The corrected UNIF wording (decision 36.3) stays.
    2. **M12 proposal (`docs/proposals/m12_paper.md`) approved, with changes:**
       - **F2:** RAND, LP-rel and GOLD-ref, plus WC-Count if all four stay readable at 7 in. LP-rel never gets bored with REPEAT, while GOLD-ref drops it once it's mastered: the paper's clearest human-curiosity point. HIGH-LOSS moves to the appendix.
       - **Scale reference:** FULL (5× the data) as a row in Table 1, and its gain marked in F1's end-of-run panel, so readers see how small the selection effects are next to more data.
       - **F3:** values range from about 0.001 (shuffles) to 0.08 (easy-to-hard); use a split or symmetric-log axis, or print the values, so the small ones stay readable.
       - **F3 gets a small second panel with M8's J1 split** (which domains vs which order, both seeds), next to the SFT order results: the paper covers both parts.
    3. **Both CPU analyses, appendix only, capped at about 2 hours together:**
       - the boredom check as PLAN §13 describes it;
       - GOLD-self after the fact (PLAN §13 A6), plus one post-hoc table: how GOLD-self would have ranked the junk test's mismatched-reply clusters, from the GOLD-ref junk runs' logged probe losses (GOLD-ref was fooled by them because its floor comes from AI2-SFT; a floor from the learner's own curve might not be).
    4. **Page rule: still open** (the user's message kept the template text). Working assumption: 4 pages of main text; references and the appendix don't count.

## Approved after M12 review (Dec 5, 2026)

38. From the user (Dec 5):
    1. **M12 approved;** pushed and tagged `m12` (23389ad). **Page rule:** 4 pages of main text; references and the appendix don't count (closes 37.4). Going a little over is fine; keep everything made so far, since cutting is easier than adding later.
    2. **F3:** keep the 3.0 in column version, and also make a full-width version (about 1.8 in tall), F3-wide, to choose during layout.
    3. **A4 cluster table:** cluster id, size, top source and its share, second source, checkable share, mean tokens and the judge's one-sentence description; `table*` at `\scriptsize`, or split in two if needed.
    4. **F1-alt (column width):** every Part 2 method's final target loss minus RAND, one dot per seed, grouped (Exp 1a, Exp 1b, Exp 3 teachers), with FULL noted as off-scale. F1 and F4 stay as they are; the user chooses during layout.
    5. **Wording in `docs/RESULTS.md`:** "for the best selectors, 20–30× smaller than the effect of 5× more data; 2–7× for the worst"; "memorizing duplicates looks like steady progress to LP-rel"; state the boredom result explicitly (no measure shows boredom beyond what's built into its score; GOLD-ref dropping REPEAT is a specific case caused by its reference floor); add the "two floors fail in opposite places" result, labeled post hoc.
    6. **Paper skeleton in `paper/`:** the latest AAAI author kit (report which version); sections 1 Introduction, 2 Related work, 3 Setup (3.1 Part 1, 3.2 Part 2), 4 Results (4.1 Curiosity doesn't pick better data, 4.2 How curiosity goes wrong, 4.3 Content matters more than order, 4.4 Teachers), 5 Discussion and limitations, with the section text left empty for the user. Every main figure and Table 1 inserted, with M12 §1's caption notes as draft captions in LaTeX comments; the appendix figures and tables after the references. `references.bib` for every paper in PLAN §16 and `docs/RESULTS.md`, built from each paper's official page; any entry that can't be verified gets a TODO instead of a guess. It must compile.

## Paper fixes (Dec 5, 2026)

39. From the user (CPU only):
    1. **F1(a):** MID-PPL and STATIC-E2H dropped from panel (a) only (their curves, up to +0.018, squeezed the others); they stay in (b) and Table 1, and the draft caption says so.
    2. **F1(b) zoomed** to −0.0012…+0.0062, with FULL (−0.031) and MID-PPL (+0.017) shown as off-scale triangles with their values. **F1-alt** had a milder form of the problem (MID-PPL stretched its axis), so it is zoomed too (−0.0016…+0.0118, MID-PPL off-scale; the LLM judges stay on scale).
    3. **No copyright line:** the kit's own `preprint` option of `aaai2027.sty` (this is not an AAAI publication).
    4. **references.bib:** 17 more papers, all verified from official sources (DOI registration, PMLR, ICLR proceedings and virtual site, NeurIPS proceedings, ACL Anthology, arXiv): human curiosity (Kidd et al. 2012; Oudeyer et al. 2007; Gottlieb et al. 2013; Kidd and Hayden 2015; Gureckis and Markant 2012), curiosity and curricula in ML (Bengio et al. 2009; Schmidhuber 2010; Pathak et al. 2017; Burda et al. 2019), benchmarks and tools (HumanEval, MBPP, EvalPlus, MATH, Lightman et al. for MATH-500, OLMES, C-Pack for bge, 8-bit optimizers). SlimPajama-6B is cited as Hugging Face shows it ("DKYoon"), so no TODO is left. 44 entries.

## Overnight plan (Dec 6, 2026)

40. From the user (Dec 6, about 05:00; run unattended while the user slept, labeled "follow-ups after Exp 3", all exploratory):
    1. **GPU queue, one job at a time, GPU free by 12:00:** clock check before each run (expected finish = longest measured wall time of the same kind + 15%, before 11:45), hard timeout per run, killed or crashed runs excluded, at most one retry; STOP file and PID in the report.
       - **Part 1:** T-LEARN on junk20 seeds 0–2, then RAND, UNIF, T-LEARN for seeds 3 and 4. Pre-set rule: T-LEARN beats RAND (and, separately, UNIF) if its clean held-out loss is lower on all 5 seeds; fewer than 5 seeds → k/n, nothing declared.
       - **Part 2:** RAND and T-LEARN on the main pool, new seeds 5–9, in pairs. Pre-set rule: T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds, scored on a fresh test set built later; tonight only old held-out scores (secondary, no conclusion); keep every adapter.
       - **Part 3 (if time):** WC-Count on junk20, seeds 3–4.
    2. **CPU analyses** (E T-LEARN cost and input ablation with a pre-set choice rule; A mid-run gaps; D cluster exhaustion; C small clusters; B gaps as equivalent data). Anything needing a GPU evaluation is listed for the next day.
    3. **No changes to existing methods' code;** new code only for the queue and analyses. Commit, don't push.
    - **Done** Dec 6 05:18–09:54, 21/21 runs. Deviation (noted in the report): T-LEARN needed cluster features for junk20, built on CPU by `scripts/overnight_junk_features.py` with the main pool's rule; `configs/junk20/t-learn.yaml` from the existing generator.


## Follow-up batch (Dec 6 afternoon, 2026)

41. From the user (Dec 6, about 15:15; run unattended, labeled "follow-ups after Exp 3", all exploratory; commit, don't push):
    1. **Prep (CPU):**
       - P1: fresh test sets from unused Tulu/KodCode data (same filters and decontamination; disjoint from everything; existing centroids): a natural-mix set (2,000) and a balanced companion set (100 per real cluster).
       - P2: new samplers PRETRAIN-T (the pre-set ablation pick), MIX-T (T-LEARN's average per-cluster mix, fixed) and RAND-short (random, tilted to T-LEARN's mean length), with unit tests.
       - P3: which clusters T-LEARN over-weights.
    2. **Scoring, fixed before any fresh-test score was seen:**
       - Main loss: primary = fresh natural-mix set; secondary = old held-out set.
       - Cluster-balanced loss: primary = balanced set; also reported on the fresh natural-mix and old sets.
       - Junk-pool runs: primary = last night's clean held-out loss; secondary = the fresh sets.
    3. **GPU items in priority order** (one queue, one job at a time, hard timeouts, STOP file, incomplete runs excluded, no changes to existing methods' code):
       1. RAND/T-LEARN seeds 0–9 on the fresh sets. Pre-set: T-LEARN beats RAND on the cluster-balanced loss if lower on all 5 new seeds.
       2. PRETRAIN-T, main pool, s5–9 (5/5 rules on both losses vs RAND).
       3. PRETRAIN-T, junk20, s0–4 (5/5 rule on the clean held-out loss vs RAND).
       4. MIX-T, s5–9. Same rules; within ±0.0005 of T-LEARN on the cluster-balanced loss → its gain is explained by its mix alone.
       5. RAND-short, s5–9. Within ±0.0005 of T-LEARN on both losses → its edge is explained by length.
       6. RAND at 0.5×F, s0–2; analysis B redone with it as a third anchor.
       7. Score every other saved main-pool adapter on the fresh sets.
    - Implementation notes:
      - The new selectors are in a new module, `selectors/followups.py`, plus 3 registry entries; no existing method changed.
      - "Within ±0.0005" is read as the mean paired difference over seeds 5–9 on the primary set (fixed before scoring).
41.1 **Power outage, Dec 6 16:44:31** (the machine came back at 16:53).
   - **Lost:** only the queue's running job, PRETRAIN-T main s5 (85% done). It was moved to `runs/_incomplete_poweroutage/` and rerun from scratch.
   - **Intact:** git (`fsck` clean, no locks, 4b1765f pushed), the 26 other runs dated today (last night's 21 + this afternoon's), all 121 files written since 14:30, the 24 fresh-set score files, all older run summaries, and the tests (155 passed).
   - The damage check is at the top of the report.
41.2 **Fresh test sets after the outage** (the user's decision, Dec 6 18:05):
   - **Primary:** the original files in `data/fresh_tests/`. They are intact: they match the hashes recorded at 15:34. Their 24 scores are kept.
   - **Why a rebuild differs:** a same-seed rebuild differs in 3 code clusters (61/2,000 and 123/3,200 examples), because the KodCode sandbox filter's 10-s timeout depends on machine load. That is a property of the build, not outage damage.
   - **The rebuild:** kept in `data/fresh_tests_rebuild/`. Item 1's 20 adapters are also scored on it (item 1R, after item 5, before item 7), as a robustness check.
   - **Fixed now:** the originals stay primary whatever the rebuild shows. If item 1's verdict differs on the rebuild, both are reported and the result is called fragile.
   - **Reproducibility note** (for the paper): the test sets and the main pool are defined by their saved files and example lists, not by rerunning the builders. A fresh rebuild can differ slightly because of the KodCode sandbox's 10-s timeout. Lists and hashes: `results/followups/example_lists/`.
41.3 **Restart-safe queue** (from 18:17):
   - A run counts only with a done marker (`DONE.json`), written after the run passes the completeness check and its files are synced to disk (temporary file, then rename).
   - On restart, runs without a valid marker are moved to `runs/_incomplete/` and rerun from scratch with the same seed, never resumed from a checkpoint.
   - Score files are written durably and count only if they match their per-example arrays.
   - Tested with a real kill and restart (`tests/test_followup_queue.py`).

42. **Experiments wrapped up** (the user, Dec 6 about 20:15, with additions until Dec 7 00:40; the queue finished Dec 7 03:31; report `docs/reports/followups_2026-12-06.md`).
   1. **Cancelled for scope**, decided before the user saw results from items 2–4: PRETRAIN-T and MIX-T depend on logs or mixes from earlier runs on the same pool, so even a win would not generalize.
      - **Item 3, PRETRAIN-T on junk20:** 3 of 5 runs finished; seed 3 was stopped after 19 s; no analysis and no verdict.
      - **Item 4, MIX-T:** not run; the code and mix file are kept, unused.
      - **Item 7, scoring the other adapters:** not run.
   2. **Kept, and reported by their pre-set rules:**
      - **Item 2, PRETRAIN-T beats RAND on both losses:** main −0.0018 and topic-balanced −0.0050, 5/5 each.
      - **Item 5, RAND-short:** the rule is **not met, because RAND-short is better on the main test**. Plain numbers: matched on the topic-balanced test (+0.0001); better on the main test (−0.0020, 5/5).
      - **Item 1R:** item 1's verdict holds on the rebuilt sets (−0.0040, 5/5), so the result is not fragile.
   3. **Added post hoc** (the user's requests; labeled post hoc; readings fixed before their runs):
      - **WC-ONCE** (WC-Count measured only at round 1): not within ±0.0005 of WC-Count, because it is better (main −0.0021, topic-balanced −0.0029, 5/5).
      - **SHORT-N** (RAND-short stopped at RAND's example count): "the number of examples is what counts" (main −0.0001 vs RAND).
      - **RAND-STEPS** (RAND with RAND-short's step count): not within ±0.0005 of RAND-short (+0.0011), so more steps do not explain RAND-short's gain. RAND-STEPS is still −0.0009 vs RAND.
      - **C, RAND-short on junk20:** "T-LEARN's junk win goes beyond length" (T-LEARN −0.0022 vs RAND-short, 5/5).
      - **E2, WC-Count's length pull:** a built-in pull toward short text (24 of 27 clusters, both seeds), and cluster differences mostly content (rank correlation 0.71–0.72).
      - **CPU analyses** (post hoc, exploratory): the averaging check, gaps by test reply length, length and count per method, D and E1.
      - **The deadline:** a watchdog enforced the GPU-free deadline of 09:00 Dec 7; the queue ended at 03:31.
   4. **Figures and tables:**
      - slide figures S1–S3 in `figures/slides/` (12 pt, Open Sans: Lato isn't installed, and the user kept Open Sans);
      - paper figures v2 P1–P3 in `figures/paper_v2/` (8–9 pt, per CLAUDE.md); the old figures are kept;
      - Table 1 v2 in `results/tables/table1_v2.{tex,csv}`: n column, cluster-balanced gap, equivalent data, and Teachers and Follow-ups blocks; the old Table 1 is kept;
      - a review bundle in `exports/` (gitignored), rebuilt by `scripts/figs_v2.py`.
      - **"One number per method everywhere":** all available seeds per method, each paired with RAND on the same seed. Analysis B's anchors also use all RAND seeds. T-LEARN's main gap is +0.0001 (10 seeds) and 0.99×F.
   5. **For the paper (the user writes it):**
      - T-LEARN's confirmed topic-balanced gain is matched by RAND-short.
      - Gains concentrate on short test replies, and averaging the loss per example instead of per token makes them 2–4× larger.
      - The WC-based selectors lean toward short-reply clusters, partly through a built-in pull of the score.
      - These are post hoc readings except where a pre-set rule is named.

## Paper (Dec 9, 2026)

43. **Paper typeset from the user's draft** (the user, Dec 9). For this task the user's text replaces "the user writes the paper":
    the text is `paper/draft.md`, kept in wording and order; Claude Code filled the ⟦fill⟧ slots from results/reports/STATUS/PLAN,
    corrected numbers that disagreed with the results (listed in the build report), and marked claims that no longer hold with red `\todo`s.
    1. Part 2 only: the Part 1 panels, the joint-experiments appendix and the Part 1/Part 2 setup split are removed; their files are
       copied to `exports/part1_handoff/` (gitignored) for the teammate.
    2. Figures 1–4 and the appendix H figures: `figures/paper_final/`; Table 1 from `results/tables/table1_v2.csv`; new appendix
       tables in `results/tables/paper/`; the skeleton's appendix tables reused (only A4 changed: NOISE and REPEAT rows added).
    3. Four new references fetched from their official sources (Crossref DOI records, arXiv, PMLR).
    4. Main text runs to about 6 pages; the user decides what to cut.
    5. **Draft v3** (the user, Dec 9): PRETRAIN-T goes in the main text under a reframed headline ("curiosity measured during
       training did not beat random; measuring less did better"); target about 4.5 pages of main text. New Figure 1 = equivalent
       data vs share of the budget spent measuring; the old bar chart moved to Appendix A, the old Figure 4 and the short-random
       table to Appendix H; every results caption names its test set and seeds. PRETRAIN-T's numbers in the text are the original
       held-out set's (−0.0013 / −0.0043, seeds 5–9, as in Table 1); its pre-set rule's new-set numbers are −0.0018 / −0.0050.
    6. **Reproducible outputs:** figure PDFs are saved without a creation date (`style.meta`), and `main.pdf` without date,
       trailer ID or pdfTeX info, so rebuilds of unchanged sources are byte-identical; `paper/main.pdf` is committed.
    7. **Cuts and fixes** (the user, Dec 9): `paper/main.tex` is the source of truth from v3 on (`draft.md` marked superseded).
       Table 1 kept; Figure 2 (what vs when) moved to Appendix F; Related Work is one paragraph; the "why the score leans short"
       paragraph shortened (its open question moved to Appendix H). Benchmark limitation: 4 gains and 19 losses held on every
       seed (strict; `results/paper_final/benchmarks_every_seed.csv`). Main text ≈ 4.6 pages; no `\todo` left.

## GPU-hour estimate and day plan (updated Dec 3 after decision 27)

Per-run times from M2 measurements (`results/main/time_estimate.json`): ≈ 17 min for a full-budget LoRA run (training + logging + vLLM eval); ≈ 20 min with solve-rate generation.

| Work | Runs | GPU-hours (est.) |
|---|---|---|
| M3 Exp 1a | 30 | 8.5 |
| M3 extra seeds 3–4 (RAND, UNIF, LP-rel, best) | 6–8 | 2.3 |
| M3 τ sensitivity (best at 0.25, 1.0) | 4 | 1.2 |
| M3 secondary budget (best, exactly 10k examples) | 2 | 0.6 |
| M3 FULL (50k pool) | 1 | 0.8 |
| M4 Exp 1b (3 seeds) | 6 | 2.0 |
| M6 Exp 2 (4 orders × 3 seeds) + constant-LR arm (2 × 2) | 16 | 4.0 |
| Junk-cluster stress test (decision 30.1) | 18 | 3.8 |
| M7 Exp 3: T-LEARN, T-EXCESS (+ 7B teacher one-time) | 6 | 1.9 |
| M7 Exp 3: T-LLM, T-LLM-BLIND (+ cluster descriptions) | 6 | 2.8 (judge load/unload per round; to be measured) |
| M5 full-FT repeat | 6 | 2.2 |
| Exp 2 follow-ups (decision 32.2) | 8 | ≈ 1.7 |
| M5 full-FT LR search + GPU gate (decision 32.3) | 3 | ≈ 1.0 |
| M8 J1 + J2 on the teammate's code (decision 31.2; `docs/proposals/m8_joint.md`) | 8 | ≈ 12.5 (1.3–1.8 h per run; measured first) |
| M9 7B QLoRA scale check | 6 | ≈ 7 (very rough; measured first) |
| **Total** | | **≈ 53** |

| Day | Date | Plan |
|---|---|---|
| 1 | Thu Dec 3 | M2 approved; M3 queue (done 13:57, 10.2 h); M3 report; build M4/M6/M7 on the branch (decision 28); M3 approved; merge, tests, M4 runs (done 21:38); M4 report |
| 2 | Fri Dec 4 | M6 runs (done 01:38); junk test (01:42–05:39); M7 runs (05:44–08:20); Exp 2 follow-ups (08:24–10:03) with the SlimPajama prep; M7 end-of-run measurement (10:03–10:15); M7 and follow-up reports; M5 setup (10:19–13:00, 7 attempts); M7 approved and tagged; M5 runs 13:22–15:19; T-LEARN seeds 3–4 15:19–15:45; T-LLM-SHUFFLED 15:55–16:35; M8 phase 1 16:35–20:12 (4 runs, 3.6 h) → natural-warmup ablation 20:12–21:15 (decision 34.4; reading: the warmup isn't the explanation) → M8 phase 2 from 21:15 (≈ 3.6 h); M5 report (approved, tagged); Exp 3 follow-ups report; `docs/RESULTS.md` started |
| 3 | Sat Dec 5 | M8 phase 2 done 00:44 → J2 control 00:44–02:28 → LP-abs order replay 02:27–03:04 (reading: its order doesn't matter either); M8 and the LP-abs replay approved (decision 36), M8 tagged; M9 cut (decision 36.5); M12 proposal, then final figures and tables |
| 4 | Sun Dec 6 | M9 (if approved); M12 figures and tables |
| 5 | Mon Dec 7 | M12 paper assets, RESULTS.md complete |
| 6 | Tue Dec 8 | Buffer; anything the paper needs |
| 7 | Wed Dec 9 | Buffer |

Every milestone still stops for approval; delays in approvals push this plan back.

## Engineering settings for M5 (full FT; not tuned hyperparameters)

- 8-bit AdamW (bitsandbytes), fp32 weights, bf16 autocast; the final model is saved in bf16 for the vLLM eval.
- **Gradient checkpointing on, 2,048-token micro-batches** (Dec 4). Full FT holds about 16.6 GiB before any activations (fp32 weights 5.5, gradients 5.5, 8-bit Adam states 2.8, autocast's bf16 weight copies 2.8). Without checkpointing, the first GPU gate ran out of memory (21.4 GiB in use plus fragmentation). With checkpointing and 4,096-token micro-batches, the gate passed (fast-dev peak 20.3 GB), but the first real LR-search run (1e-5) ran out of memory at step 3 in the loss's logits (4,096 tokens of 100k-way logits). The 2e-5 run was stopped by hand at step 1, as it would hit the same batch. Both are kept in `runs/_failed/`. M0 measured checkpointing at about 13% slower. Full FT only; LoRA settings unchanged.
- GPU tests for full FT write their temp dirs to `cache/` on disk (one session writes about 20 GB, more than the 31 GB `/tmp` RAM disk holds across pytest's 3 kept sessions).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the M5 queues: without it, 3–5 GiB sat reserved but unusable (fragmentation) and the LR runs ran out of memory in the WC logging and the generation eval. An allocator setting only; the Exp 1a regression stays bit-exact under it.
- The LR-search runs' dev generation eval (500 GSM8K-train problems) uses vLLM on the saved bf16 model, as the M5 runs will: the HF generation with the fp32 model and the optimizer still in memory ran out of memory. (M2's LoRA search used HF; the GSM8K-dev numbers are side information only.)
- **WC pass for full FT** (`loop.py`, `_wc_cluster_full`; the LoRA path is unchanged): a cluster's WC probes in one batch with gradients didn't fit, so they go through in the training micro-batches, in train mode (checkpointing; OLMo 2 has no dropout, so train and eval mode are bit-identical), with the gradient accumulated as the mean over all the cluster's WC-probe tokens. FlashAttention is excluded there. Test: same batch shapes in bf16 and small micro-batches in fp32 both match the one-batch path tightly.
- **Finding (Dec 4): bf16 gradients of the embeddings and layer-0 attention can be far off on some examples**, depending on the attention kernel PyTorch picks (FlashAttention for one unpadded sequence, memory-efficient for a padded batch). `scripts/bf16_grad_check.py` → `results/diagnostics/`:
  - LoRA, as the runs computed WC gradients (Exp 1a WC-Count s0 final adapter, one padded batch per cluster): LoRA-A gradient norms within 0.3% of fp32 (median; max 3%), cluster ranking 0.999. **The LoRA results are not affected in any way that matters.**
  - Full FT (base model, the new WC pass): median error 0.2%, but 2 of 34 clusters (both code) 44–58% too small; cluster ranking 0.96.
  - **Decision 33.1: option B** — the full-FT WC pass runs in fp32 (training stays bf16; the same charged FLOPs; about 22 GPU-s per WC pass on real data, peak 19.2 GB). Tested against the fp32 one-batch path.

## Engineering settings from M2

- Evaluation: separate vLLM environment (`envs/vllm`, vLLM 0.34) for generation; LoRA adapters merged in fp32, saved once in bf16 to a temporary dir. HF backend available as the fallback.
- OLMES environment (`envs/olmes`): built with `CFLAGS="-std=gnu17 -Wno-error=incompatible-pointer-types"` (pytrec_eval) and `pyarrow<20` (OLMES pins numpy<2); OLMES's vLLM path is broken (lm_eval 0.4.3 vs vLLM 0.11), so its HF backend is used (bf16, batch 8).
- EvalPlus test suites run in our sandbox (not the evalplus package); HumanEval/32 and MBPP/590 excluded (their canonical solutions fail in our harness).
- Config loader converts numeric fields to floats (YAML reads `5e-5` as a string).

## Engineering settings from M1

- Strict `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` (deterministic SDPA backward; ≈ 5% slower training). Same config + seed → identical selection sequence, also across resume.
- Checkpoint after every scoring round; deleted when the run finishes.
- Probe loss per cluster = token-pooled mean assistant-token loss over its 8 loss probes.

## Frozen hyperparameters

- **τ = 0.5** (decision 22; deliberate deviation from the rule's 1.0).
- **LR = 4e-4** (decision 21: the extra point won by the pre-set dev-loss rule, 0.9153 vs 0.9210 at 2e-4; frozen without further extension, although again at the edge of the grid). GSM8K-dev: 40.6% (vs 40.8% at 2e-4).
- **WC-Count variant:** `wc_count_x1_A` (decision 23).
- Fixed by PLAN: ε = 0.1, effective batch 64, warmup 3% then linear decay to 10%, LoRA r = 64 / α = 128 / all linear layers / dropout 0, max length 1,024, AdamW (0.9, 0.999), weight decay 0, grad clip 1.0.

## GPU-hours used

| Milestone | GPU-hours |
|---|---|
| M0 | ≈ 0.3 (learnability, benchmark, pool embedding, smoke + timing runs) |
| M1 | ≈ 0.8 (6 MVP runs, GPU determinism tests ×2, 4k debugging run, smoke tests) |
| M2 | ≈ 2.2 (6 tuning runs 1.1, one-time caches 0.2, reference/check evals 0.3, OLMES, smoke + GPU tests) |
| M3 | ≈ 10.7 (45 runs 10.2 h at 12.3 min per full-budget run, FULL 44 min; finalist evals 0.4 h; MID-PPL finalists 0.1 h after approval) |
| M4 | ≈ 3.0 (6 runs 1.93 h at 19.3 min; full test suite incl. GPU tests + reruns ≈ 1.0 h; one-time M7 inputs + solve probes ≈ 0.05 h) |
| M6 | ≈ 3.2 (16 replay runs at 12.1 min, incl. vLLM eval) |
| Junk-cluster stress test | ≈ 3.9 (18 runs at 12–13 min incl. one-time probe losses; first start failed after 11 s) |
| Repeat-evaluation check | ≈ 0.1 (3 vLLM evaluations) |
| M7 | ≈ 2.8 (12 runs 2.6 h at 12.6–13.8 min; end-of-run subset measurement for the curve views 0.2 h) |
| Exp 2 follow-ups | ≈ 1.6 (GPU check 2 min; 8 replay runs at 11.5–12.4 min) |
| M5 setup | ≈ 2.5 (Dec 4 10:19–13:00: 7 failed attempts and their GPU gates ≈ 1.5 h, bf16-gradient diagnostics and tests ≈ 0.4 h, final gate + LR search + WC check ≈ 0.65 h; estimate was ≈ 1.0) |
| M5 runs | ≈ 1.95 (6 full-FT runs Dec 4 13:22–15:19 at 16.9–22.1 min incl. vLLM eval; estimate was 2.2) |
| Exp 3 follow-ups | ≈ 1.2 (T-LEARN seeds 3–4, 26 min; T-LLM-SHUFFLED seeds 0–2, 40 min; GPU tests ≈ 5 min) |
| M8 phase 1 | ≈ 3.6 (4 nanoGPT runs Dec 4 16:35–20:12 at 53–56 min; estimate was ≈ 6) |
| M8 phase 2 | ≈ 3.5 (4 nanoGPT runs Dec 4 21:15 – Dec 5 00:44 at 51–54 min) |
| M8 J2 control (decision 35.3) | ≈ 1.7 (2 nanoGPT runs Dec 5 00:44–02:28 at 52 min) |
| LP-abs order replay (decision 35.5) | ≈ 0.6 (3 replay runs Dec 5 02:27–03:04 at 12.1–12.2 min incl. vLLM eval) |
| Natural-warmup ablation (decision 34.4) | ≈ 1.05 (Exp 1a GPU regression 20:12–20:31; 2 full-FT runs 20:31–21:15) |
| Overnight Dec 6 follow-ups (decision 40) | ≈ 4.65 (21 runs 05:18–09:54 at 12.7–13.5 min incl. vLLM eval; junk20 T-LEARN smoke test 2 min) |
| Follow-ups Dec 6–7 (decisions 41–42) | ≈ 10.6 (queue Dec 6 15:21 – Dec 7 03:31: 72 jobs = 36 training runs at 9.4–14.8 min (the 0.5F runs are the short ones), 7 smoke tests, 2 E2 jobs, 27 scoring jobs covering 74 adapters at ≈ 100 s each; 9 min lost to the power outage) |
