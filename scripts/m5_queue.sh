#!/usr/bin/env bash
# M5 queue: the full-FT repeat (PLAN §0.1, one-week profile): RAND, LP-rel and WC-Count
# (the best Exp 1a measure) x seeds 0-1, full fine-tuning at LR 2e-5 (decision 32.3 search),
# WC-Count = wc_count_x1 (decision 32.4: not saturated in full FT). Seed-major.
# Starts only after the user's go-ahead on the LR and WC result (decision 32.4).
# Skips runs that already have a summary.json. Usage: bash scripts/m5_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# full FT leaves little GPU headroom; an allocator setting only (see m5_tune_queue.sh)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

for seed in 0 1; do
  say "M5 full FT: seed $seed"
  uv run python scripts/run_queue.py --exp m5-full --seeds "$seed" --methods rand lp-rel wc-count
done
say "M5_QUEUE_DONE"
