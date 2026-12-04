#!/usr/bin/env bash
# Chain after the junk test (decision 32.9): wait for JUNK_QUEUE_DONE, then the
# repeat-evaluation check (≈ 5 GPU-min), then the M7 queue.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "waiting for the junk queue to finish"
until grep -q "JUNK_QUEUE_DONE" logs/junk_queue.log 2>/dev/null; do sleep 30; done
bash scripts/eval_repeat.sh
bash scripts/m7_queue.sh
