#!/usr/bin/env bash
# Follow-up GPU queue, Dec 6 afternoon (scripts/followup_queue.py has the rules). Launched in tmux:
#   tmux new-session -d -s followups "bash scripts/followup_queue.sh"
# Stop after the current job: touch logs/followups/STOP
# Stop now: kill $(cat logs/followups/queue.pid)
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/followups
export CUBLAS_WORKSPACE_CONFIG=:4096:8
uv run python scripts/followup_queue.py >> logs/followups/stdout.log 2>&1
