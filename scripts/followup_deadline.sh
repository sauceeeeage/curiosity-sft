#!/usr/bin/env bash
# Hard deadline for the follow-up queue (the user's rule: the GPU completely free by 09:00 on Dec 7).
#   08:30  create logs/followups/STOP: the queue starts no new job
#   08:50  SIGTERM to the queue, if it still runs: it stops its job's process group and marks the job
#          incomplete (scripts/followup_queue.py, on_term); then the GPU state is logged
# Exits as soon as the queue has exited. Only signals the PID in logs/followups/queue.pid, and only if
# that process is scripts/followup_queue.py. Log: logs/followups/deadline.log
# Launched in tmux:  tmux new-session -d -s deadline "bash scripts/followup_deadline.sh"
set -uo pipefail
cd "$(dirname "$0")/.."
STOP_AT=$(date -d "2026-12-07 08:30" +%s)
KILL_AT=$(date -d "2026-12-07 08:50" +%s)
LOG=logs/followups/deadline.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
qpid=$(cat logs/followups/queue.pid)
alive() { kill -0 "$qpid" 2>/dev/null && grep -q followup_queue.py "/proc/$qpid/cmdline" 2>/dev/null; }
log "watchdog started for queue PID $qpid (STOP at 08:30, SIGTERM at 08:50 on 2026-12-07)"
while true; do
  if ! alive; then
    log "queue PID $qpid has exited; watchdog done"
    exit 0
  fi
  now=$(date +%s)
  if [ "$now" -ge "$KILL_AT" ]; then
    log "08:50 deadline: SIGTERM to queue PID $qpid"
    kill -TERM "$qpid"
    sleep 60
    log "GPU after the deadline: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | grep -iE 'python|vllm' || echo 'no python/vllm process')"
    exit 0
  fi
  if [ "$now" -ge "$STOP_AT" ] && [ ! -f logs/followups/STOP ]; then
    touch logs/followups/STOP
    log "08:30: STOP file created (no new job starts)"
  fi
  sleep 30
done
