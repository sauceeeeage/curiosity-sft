#!/usr/bin/env bash
# Exp 3 follow-up (STATUS decision 33.3): T-LEARN seeds 3-4, to pair with RAND's and
# WC-Count's existing Exp 1a seeds 3-4 (5 paired seeds). Pre-set reading: T-LEARN "beats
# RAND" only if it is lower on all 5 paired seeds; otherwise it is reported as a tie (the
# same rule for the macro loss, labeled exploratory). LoRA, so no M5 allocator setting.
# Skips runs that already have a summary.json. Usage: bash scripts/exp3_tlearn_s34.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
say "Exp 3: T-LEARN seeds 3-4"
uv run python scripts/run_queue.py --exp exp3 --methods t-learn --seeds 3 4
say "TLEARN_S34_DONE"
