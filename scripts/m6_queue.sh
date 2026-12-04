#!/usr/bin/env bash
# M6 queue (run in tmux): Exp 2 order replay of the best measure (WC-Count, decision 26).
#   1. 4 orders (original, shuffled, reversed, easy-to-hard) x seeds 0-2, seed-major
#   2. constant-LR arm (decision 27.1; LR per decision 29.7): original and shuffled x seeds 0-1
# Skips runs that already have a summary.json. Usage: bash scripts/m6_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "Exp 2: 4 orders x seeds 0-2"
uv run python scripts/run_queue.py --exp exp2 --seeds 0 1 2 \
  --methods order-original order-shuffled order-reversed order-easy-to-hard

say "Exp 2 constant-LR arm: original, shuffled x seeds 0-1"
uv run python scripts/run_queue.py --exp exp2-constlr --seeds 0 1 --methods order-original order-shuffled

say "M6_QUEUE_DONE"
