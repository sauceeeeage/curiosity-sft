# CLAUDE.md — Curiosity-driven data selection for LLM fine-tuning (Part 2)

Rules for Claude Code in this repo. The full experimental protocol is in `docs/PLAN.md`.

- **At the start of every session:** read `docs/STATUS.md` to see where things stand.
- **Before starting or resuming a milestone:** read the relevant sections of `docs/PLAN.md`. Milestones and their acceptance checks are in PLAN §14.
- **The one-week profile in PLAN §0 is active.** Its settings and scope override the full-plan values elsewhere in PLAN.md.
- **If the repo is empty:** start with M0.

## 1. Project in brief

Part 2 of a group final project for CSCI 1952A (Human-AI Interaction, Brown, fall 2026). Deliverable: a 4-page AAAI-format paper. **The user writes the paper. You build the code, run the experiments, and produce results, figures and tables.**

Question: when an LLM picks its own fine-tuning data "out of curiosity" (data clusters it is learning fastest on, or only partly knows), does it beat simple baselines at equal compute, and which definition of curiosity works?

- **RQ1:** Which curiosity measure works (loss-based, plus correctness-based on math and code)?
- **RQ2:** Does the order of the selected data matter?
- **RQ3:** Does a teacher choose better than the learner itself?
- Also: full fine-tuning vs LoRA.

Framing: learning-progress-driven selection over data clusters already exists (PROGRESS, SPaCe, SEC, ODM, ADO, MAGELLAN; PLAN §16). Our contribution is a careful, compute-matched comparison with diagnostics, not a new method. Never overclaim novelty.

The user is not comfortable with heavy math. Write in plain language and explain every formula in words.

**Timeline:** about one week, starting Dec 2, 2026, for building, running and testing, and the user also needs time to write. Finishing the one-week scope (PLAN §0) matters more than breadth. If you fall behind the day targets in PLAN §0.3, say so and propose the next cut from PLAN §12.

## 2. Working rules

1. **MVP first, one milestone at a time.** Don't build a later milestone's features until the current milestone passes its acceptance checks and the user approves. Only exception: the interfaces and config fields listed under M1.
2. **At the end of every milestone:** run tests and acceptance checks → write `docs/reports/M<k>.md` → update `docs/STATUS.md` → commit → summarize for the user → **stop and wait for approval**. Push and tag after approval.
3. **Don't change the protocol on your own** (models, data, measures, baselines, budgets, metrics, seeds). Explain what and why, then ask. Record approved changes in `docs/STATUS.md`.
4. **Ask before:**
   - adding dependencies beyond §4
   - new infrastructure (DeepSpeed, multi-GPU)
   - any `sudo` or `pacman` command
   - renting a GPU
   - any single job expected to take more than 12 GPU-hours
   - applying a cut from PLAN §12
   - touching the teammate's repo
   - creating the GitHub repo or the first push
   - any destructive git operation
5. **Fair comparisons:** methods in a comparison share all hyperparameters. Tune shared hyperparameters once, on dev/validation data, then freeze them in `docs/STATUS.md`. Never tune on test benchmarks.
6. **Honesty:** report every run, including crashes and negative results. Never cherry-pick seeds. Every reported number must trace back to files in `runs/` or `results/`.
7. **Keep it simple:** plain PyTorch, small modules, no speculative abstractions or unused options.

## 3. Fixed decisions (don't relitigate)

| Item | Decision |
|---|---|
| Scope | Text only. Supervised fine-tuning (SFT) only; RL (GRPO) is a Tier 3 extra. No human-subject study. |
| Learner | `allenai/OLMo-2-0425-1B` (base). LoRA runs the main grid in the one-week profile; full fine-tuning is an optional repeat. The same model for both. |
| Reference model | `allenai/OLMo-2-0425-1B-SFT`: source of the chat template, floor for GOLD-ref, and an external reference point. |
| Data pool | About 90% `allenai/tulu-3-sft-mixture` plus about 10% KodCode-V1 (easy/medium Python problems with unit tests). See PLAN §2. |
| Clusters | `BAAI/bge-small-en-v1.5` embeddings of the first user message, then k-means: K = 16 (MVP), 32 (main, one-week profile). Plus planted NOISE and REPEAT clusters. |
| Budget | Coreset = 20% of the pool (10k examples from a 50k pool in the one-week profile). Primary: equal total FLOPs per run, including the run's own selection overhead. Work that's identical in every run (round-0 probe losses, reference and teacher scoring, MID-PPL's pool scoring) is computed once, reported separately and not charged per run. Exp 3 adds two views read from the logged curves (wall-clock, and one-time costs added). Other views only if time. See PLAN §0 and §8. |
| Seeds | Per PLAN §0.1: 3 for Exp 1a and Exp 3; 2 for the MVP, Exp 1b, Exp 2 and the full-FT repeat. |
| Hardware | 1× RTX 4090 (24 GB) on Arch Linux. Renting a bigger GPU is allowed after asking. |
| Logging | Local files are the source of truth. wandb (the user has a free account) is an optional mirror, off until M1 passes. |
| Paper | 4 main figures fixed up front (PLAN §13). Everything else is appendix material. |
| Teammate | Part 1 (nanoGPT from scratch on SlimPajama-6B) is theirs; don't duplicate it. The joint experiments (M8) are run by the teammate on their own setup where possible (PLAN §0.2, §15). |

## 4. Environment and engineering

- **Python 3.12 via uv** (`uv python install 3.12`, `uv sync`). Never use Arch's system Python, `pip install --user` or `sudo pip`. The NVIDIA driver comes from the system; CUDA comes with the PyTorch wheels.
- **Approved dependencies:** torch, transformers, peft, datasets, bitsandbytes, sentence-transformers, scikit-learn, scipy, numpy, pandas, matplotlib, pyyaml, sympy, evalplus, an IFEval checker (e.g. via lm-eval), pytest, tqdm, wandb (optional).
  - **vLLM** is approved for evaluation only, in a separate environment, once it passes the check in PLAN §10.
  - **OLMES** also gets its own environment.
  - **TRL** only if M10 is approved.
- **Training loop:** custom PyTorch, no HF `Trainer`. Selection and compute accounting happen at every step.
- **Config-driven:** `uv run python -m curiosity.run --config configs/<x>.yaml --seed <s>`. No hyperparameters hardcoded. `--fast-dev-run` runs a ~2-minute smoke test.
- **Run directories:** `runs/<YYYYMMDD>_<exp>_<method>_s<seed>/`, with the files listed in PLAN §8.3. Log peak GPU memory in every run, and call `torch.cuda.empty_cache()` between the training, probing and teacher phases.
- **Deterministic and resumable:** same config + same seed → same selection sequence. Checkpoints hold the model or adapters, the optimizer, the selector state and the RNG states, and a resumed run must reproduce the same selection sequence.
- **Tests:** `pytest` must pass at the end of every milestone, and after any change to data splits, selectors, compute accounting, answer checkers or the sandbox.
- **Generated code** runs only in the sandbox: a subprocess in a temp dir outside the repo, with a timeout, a memory limit and no network if possible. Never `exec` model output in-process.
- **Long jobs** run in `tmux` with logs written to files. Tell the user how to monitor them; don't block waiting.
- **Disk:** check free space before big downloads or outputs. Keep only final checkpoints.
- **Secrets** (`HF_TOKEN`, `WANDB_API_KEY`) come from environment variables only and are never written to files.

```
CLAUDE.md  README.md  pyproject.toml  uv.lock  .gitignore
configs/            # one YAML per experiment/method
src/curiosity/
  data/             # pool, clusters, planted clusters, splits, generated math
  selectors/        # baselines, curiosity measures, teachers
  train/            # custom PyTorch loop (HF model + PEFT), checkpointing
  compute.py        # FLOPs + GPU-time accounting
  eval/             # target loss, math checker, code sandbox, benchmark wrappers
  runlog.py         # run dirs, JSONL writers, environment capture
  analysis/         # aggregation, figures, tables
scripts/            # thin CLI entry points
tests/
docs/PLAN.md        # experimental protocol
docs/STATUS.md      # milestone checklist, frozen hyperparameters, approved changes
docs/reports/       # M0.md, M1.md, ...
runs/               # raw run outputs (gitignored)
cache/              # one-time computations, e.g. round-0 and teacher probe losses (gitignored)
results/            # small aggregated CSV/JSON + LaTeX tables (committed)
figures/            # PDF/PNG (committed)
```

## 5. Git and GitHub

- In M0: `git init`, `.gitignore`, first commit. Ask the user for the GitHub remote, or for permission to run `gh repo create <name> --private`.
- Small commits with clear messages.
- **Never commit:** data, checkpoints, `runs/`, caches, `.env`, tokens, any file over 5 MB.
- **Do commit:** code, configs, tests, docs, `results/`, `figures/`.
- Push after each approved milestone and whenever the user asks. Tag milestones (`m0`, `m1`, …). Never force-push or rewrite pushed history.

## 6. Reports, figures and tables

- **Reports** are in plain language: the question, what was run, the numbers (mean ± std over seeds), what they mean, caveats, and GPU-hours used.
- **Figures and tables** are made only by scripts reading `runs/` and `results/`. Never hand-type numbers.
- **AAAI two-column format:** one column ≈ 3.3 in, full width ≈ 7 in (check against the AAAI author kit); 8–9 pt fonts; vector PDF plus PNG; colorblind-safe palette; one fixed color per method in every figure.

## 7. Milestones (details and acceptance checks: PLAN §14; one-week scope: PLAN §0.2)

Execution order in the one-week profile:

- **Tier 1 (must):** M0 setup and pilot → M1 MVP → M2 full-scale pipeline → M3 Exp 1a → M4 Exp 1b
- **Tier 2 (reduced):** M6 Exp 2 (order) → M7 Exp 3 (T-LEARN and T-EXCESS only) → M5 full-FT repeat if time → M8 joint experiments, run by the teammate where possible
- **Tier 3:** deferred (M9 7B scale check, M10 RL (GRPO) track, M11 Part 1 comparability extras)
- **Final:** M12 paper assets
