#!/usr/bin/env bash
# After the Exp 2 follow-ups queue: the end-of-run subset target loss of the Exp 3 runs and
# the RAND / SELF (WC-Count) runs they are compared with (scripts/end_subset_loss.py, about
# 15 GPU-min, logging only). Then stops; M5 starts only after the M5 branch is merged.
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date +%H:%M:%S)] $*"; }
say "waiting for the Exp 2 follow-ups queue to finish"
until grep -qE "EXP2F_QUEUE_DONE|GPU check FAILED" logs/exp2f_queue.log 2>/dev/null; do sleep 60; done
say "end-of-run subset target loss: Exp 3 runs + Exp 1a RAND and WC-Count, seeds 0-2"
uv run python scripts/end_subset_loss.py runs/20261203_exp1a_rand_s[012] runs/20261203_exp1a_wc-count_s[012] \
  runs/20261204_exp3_*_s[012] && say "END_SUBSET_DONE" || say "END_SUBSET_FAILED"
