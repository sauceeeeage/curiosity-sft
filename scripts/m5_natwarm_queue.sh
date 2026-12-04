#!/usr/bin/env bash
# Decision 34.4 (post-hoc ablation): WC-Count with a natural-mix warmup, full FT, seeds 0-1.
# Runs between M8 phase 1 and phase 2:
#   1. waits until M8 phase 1 is over: either phase 2 has started and is held by the hold file
#      ../nanoGPT-joint/out_m8/phase2.hold (run_joint.sh waits while it exists), or phase 1 stopped;
#   2. GPU regression: the Exp 1a prefixes of all 10 methods must be reproduced with the
#      current code (the warmup option touches the shared selector code; default unchanged);
#   3. the two runs (only if the regression passed);
#   4. removes the hold file in every case, so phase 2 starts.
# Usage (tmux): bash scripts/m5_natwarm_queue.sh > logs/m5_natwarm_queue.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # full FT (see m5_queue.sh)
say() { echo "[$(date +%H:%M:%S)] $*"; }
HOLD=../nanoGPT-joint/out_m8/phase2.hold
release() { rm -f "$HOLD"; say "hold released: M8 phase 2 may start"; }
trap release EXIT

[[ -e "$HOLD" ]] || { say "no hold file $HOLD: phase 2 isn't held, so not starting"; trap - EXIT; exit 1; }
say "waiting for M8 phase 1 to end"
until grep -q "M8 phase 1 stopped" logs/queue_after_tlearn.log 2>/dev/null \
      || grep -q "waiting: out_m8/phase2.hold exists" logs/m8_phase2.log 2>/dev/null; do
  sleep 60
done
tail -3 logs/m8_phase1.log
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

say "GPU regression: Exp 1a prefixes, all 10 methods"
if ! RUN_GPU_TESTS=1 uv run pytest -q --basetemp=cache/pytest_natwarm_regression \
     tests/test_regression_exp1a_gpu.py > logs/pytest_gpu_natwarm_regression.log 2>&1; then
  say "regression FAILED: no ablation runs"; tail -30 logs/pytest_gpu_natwarm_regression.log; exit 1
fi
tail -1 logs/pytest_gpu_natwarm_regression.log

say "WC-Count with a natural-mix warmup, full FT, seeds 0-1"
uv run python scripts/run_queue.py --exp m5-natwarm --methods wc-count --seeds 0 1 \
  || say "ablation had failures"
say "M5_NATWARM_DONE"
