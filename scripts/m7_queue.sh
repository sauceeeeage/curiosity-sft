#!/usr/bin/env bash
# M7 queue (run in tmux): Exp 3, teachers (PLAN §11; decision 27: + T-LLM, T-LLM-BLIND).
# T-LEARN, T-EXCESS, T-LLM, T-LLM-BLIND x seeds 0-2, seed-major. One-time inputs (7B teacher
# probe losses, cluster descriptions) are cached (M4). Exp 3's wall-clock view uses these
# runs' times, so nothing else may use the GPU, and no heavy CPU or disk work, while it runs.
# Skips runs that already have a summary.json. Usage: bash scripts/m7_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
say "Exp 3: T-LEARN, T-EXCESS, T-LLM, T-LLM-BLIND x seeds 0-2"
uv run python scripts/run_queue.py --exp exp3 --seeds 0 1 2 --methods t-learn t-excess t-llm t-llm-blind
say "M7_QUEUE_DONE"
