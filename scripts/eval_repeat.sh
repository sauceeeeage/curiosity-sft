#!/usr/bin/env bash
# Repeat-evaluation check (STATUS decision 32.1): evaluate one finished run's adapter 3 more
# times with the same vLLM every-run tier the training loop uses (merge in fp32, save bf16,
# greedy vLLM). Together with the run's own evaluation and the M6 original replay's (same
# adapter bytes), that gives 5 evaluations of one model. Analysis: scripts/eval_repeat_results.py.
# Runs only when nothing else uses the GPU (between the junk test and M7).
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
RUN=${RUN:-runs/20261203_exp1a_wc-count_s0}
for k in 1 2 3; do
  say "repeat evaluation $k of $RUN"
  uv run python scripts/eval_model.py --run-dir "$RUN" --tier every_run --backend vllm \
    --out-dir results/eval_repeat --suffix "__rep$k" > "logs/eval_repeat_$k.log" 2>&1 \
    || { say "repeat $k FAILED"; tail -5 "logs/eval_repeat_$k.log"; }
done
say "EVAL_REPEAT_DONE"
