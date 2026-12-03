# curiosity-sft

Part 2 of a CSCI 1952A final project: does letting an LLM pick its own fine-tuning
data "out of curiosity" beat simple baselines at equal compute, and which definition
of curiosity works? Learner: `allenai/OLMo-2-0425-1B` (LoRA). Data: Tulu 3 SFT
mixture + KodCode.

- Protocol: [`docs/PLAN.md`](docs/PLAN.md) (one-week profile, §0, is active)
- Status, approved decisions, frozen hyperparameters: [`docs/STATUS.md`](docs/STATUS.md)
- Milestone reports: [`docs/reports/`](docs/reports/)
- Rules for the coding agent: [`CLAUDE.md`](CLAUDE.md)

## Setup

```bash
uv python install 3.12
uv sync
(cd envs/vllm && uv sync)               # separate vLLM environment (evaluation only)
hf auth login                          # token stays in the HF cache; never in files
uv run python scripts/download.py      # models + datasets into the HF cache
uv run pytest
```

## Running

```bash
# build a pool and its splits (once; data/ is gitignored)
uv run python scripts/build_pool.py --config configs/pool_mvp.yaml

# one run
uv run python -m curiosity.run --config configs/mvp/rand.yaml --seed 0

# ~2-minute smoke test
uv run python -m curiosity.run --config configs/mvp/rand.yaml --seed 0 --fast-dev-run

# a whole experiment queue (seed-major; skips finished runs, resumes crashed ones)
tmux new -s mvp "uv run python scripts/run_queue.py --exp mvp --methods rand high-loss lp-rel --seeds 0 1"

# figures and acceptance checks, from runs/ alone
uv run python scripts/make_figures.py --exp mvp
uv run python scripts/m1_checks.py --exp mvp

# one-time reference-model probe losses (cached; costs in results/one_time_costs.csv)
uv run python scripts/one_time_ref.py --pool-dir data/pools/mvp

# evaluate a model or a finished run on a tier (vLLM runs in its own env: envs/vllm)
uv run python scripts/eval_model.py --model allenai/OLMo-2-0425-1B-SFT --tier every_run --backend vllm
uv run python scripts/eval_model.py --run-dir runs/<dir> --tier finalists --backend vllm

# experiment configs from one set of shared settings
uv run python scripts/make_exp_configs.py --exp exp1a --lr 2e-4 --tau 1.0 --wc-variant wc_count_x1_A --backend vllm --tier every_run

# Exp 1b / Exp 2 / Exp 3 one-time inputs (once per pool)
uv run python scripts/build_solve_probes.py --pool-dir data/pools/main          # Exp 1b solve probes
uv run python scripts/one_time_teacher.py --pool-dir data/pools/main            # T-EXCESS (7B teacher)
uv run python scripts/one_time_cluster_features.py --pool-dir data/pools/main   # T-LEARN features
uv run python scripts/one_time_cluster_descriptions.py --pool-dir data/pools/main  # T-LLM judge

# configs: Exp 1b, Exp 2 (order replay of the best measure), Exp 3 (teachers)
uv run python scripts/make_exp_configs.py --exp exp1b --methods lp-solve gold-solve --lr 4e-4 --tau 0.5 --wc-variant wc_count_x1_A --backend vllm --tier every_run
uv run python scripts/make_exp_configs.py --exp exp2 --methods order-original order-shuffled order-reversed order-easy-to-hard --replay-source wc-count --lr 4e-4 --tau 0.5 --wc-variant wc_count_x1_A --backend vllm --tier every_run
uv run python scripts/make_exp_configs.py --exp exp3 --methods t-learn t-excess t-llm t-llm-blind --teacher-target wc-count --lr 4e-4 --tau 0.5 --wc-variant wc_count_x1_A --backend vllm --tier every_run

# opt-in GPU tests: determinism and checkpoint/resume (~4 min); regression of shared-code
# changes against the finished Exp 1a runs (~20 min); Exp 1b / 2 / 3 smoke + resume
RUN_GPU_TESTS=1 uv run pytest tests/test_determinism_gpu.py tests/test_regression_exp1a_gpu.py \
    tests/test_exp1b_gpu.py tests/test_exp2_gpu.py tests/test_exp3_gpu.py
```

Each run writes `runs/<YYYYMMDD>_<exp>_<method>_s<seed>/` with `config.yaml`,
`env.json`, `metrics.jsonl`, `selection.jsonl`, `scores.jsonl`, `compute.jsonl`,
`eval.jsonl` and `summary.json` (PLAN §8.3). Long jobs run in `tmux` with logs in
`logs/`.

## Layout

```
configs/            one YAML per experiment/method (and per pool)
src/curiosity/
  data/             Tulu + KodCode loading, chat template, pool/cluster/split building
  selectors/        selector interface, baselines, curiosity measures, teachers
  train/            model loading (LoRA / full FT), batching, losses, training loop
  compute.py        FLOPs + GPU-time accounting
  eval/             math checker, code sandbox, generation
  runlog.py         run dirs, JSONL logs, environment capture
  analysis/         aggregation, figures, tables
scripts/            CLI entry points (downloads, M0 reports, pool building)
tests/              pytest
results/, figures/  small committed outputs
```
