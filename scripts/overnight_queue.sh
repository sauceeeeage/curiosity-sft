#!/usr/bin/env bash
# Overnight Dec 6 GPU queue (scripts/overnight_queue.py has the rules). Launched in tmux:
#   tmux new-session -d -s overnight "bash scripts/overnight_queue.sh"
# Stop after the current run: touch logs/overnight/STOP
# Stop now: kill $(cat logs/overnight/queue.pid)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/overnight
export CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run python scripts/overnight_queue.py >> logs/overnight/stdout.log 2>&1
