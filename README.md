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
