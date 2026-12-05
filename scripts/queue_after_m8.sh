#!/usr/bin/env bash
# Decision 35, after M8 phase 2 (scripts/queue_after_tlearn.sh, which ends with QUEUE_AFTER_TLEARN_DONE):
#   1. J2 control: natural without noise on our GPU, seeds 1337 and 1338
#      (../nanoGPT-joint, PHASE=3 bash run_joint.sh; the teammate's natural command, 7 domains);
#   2. LP-abs order replay: the Exp 1a LP-abs runs (seeds 0-2) in shuffled order with the source
#      LR schedule (configs/exp2-lpabs/order-shuffled.yaml); the source runs are the original order.
# Usage (tmux): bash scripts/queue_after_m8.sh > logs/queue_after_m8.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "waiting for M8 phase 2 to end"
until grep -q "QUEUE_AFTER_TLEARN_DONE" logs/queue_after_tlearn.log 2>/dev/null; do sleep 60; done
tail -3 logs/m8_phase2.log
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

say "M8 J2 control: natural without noise, seeds 1337 and 1338 -> logs/m8_phase3.log"
(cd ../nanoGPT-joint && PHASE=3 bash run_joint.sh) > logs/m8_phase3.log 2>&1 \
  || say "J2 control had failures (continuing to the LP-abs replay)"
tail -3 logs/m8_phase3.log

say "LP-abs order replay: shuffled, seeds 0-2"
uv run python scripts/run_queue.py --exp exp2-lpabs --methods order-shuffled --seeds 0 1 2 \
  || say "LP-abs replay had failures"
say "QUEUE_AFTER_M8_DONE"
