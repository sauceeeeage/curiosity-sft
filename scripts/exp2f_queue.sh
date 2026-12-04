#!/usr/bin/env bash
# Exp 2 follow-ups queue (added after M6, STATUS decision 32.2; plan in
# docs/proposals/exp2_followups.md). Runs after M7 (decision 32.9).
#   0. GPU check: the cleaned easy-to-hard replay runs and serves the offline order (~2 min)
#   1. easy-to-hard-clean, hard-to-easy-clean x seeds 0-2 (source LR), seed-major
#   2. easy-to-hard-clean x seeds 0-1 under the constant LR of the M6 constant-LR arm
# Skips runs that already have a summary.json. Usage: bash scripts/exp2f_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

say "GPU check: cleaned easy-to-hard replay up to round 1"
RUN_GPU_TESTS=1 uv run pytest tests/test_exp2_gpu.py -k clean > logs/pytest_gpu_exp2f.log 2>&1 \
  || { say "GPU check FAILED"; tail -20 logs/pytest_gpu_exp2f.log; exit 1; }
tail -1 logs/pytest_gpu_exp2f.log

say "Exp 2 follow-ups: easy-to-hard-clean, hard-to-easy-clean x seeds 0-2 (source LR)"
uv run python scripts/run_queue.py --exp exp2-followup --seeds 0 1 2 \
  --methods order-easy-to-hard-clean order-hard-to-easy-clean

say "Exp 2 follow-ups: easy-to-hard-clean x seeds 0-1 (constant LR)"
uv run python scripts/run_queue.py --exp exp2-followup-constlr --seeds 0 1 --methods order-easy-to-hard-clean

say "EXP2F_QUEUE_DONE"
