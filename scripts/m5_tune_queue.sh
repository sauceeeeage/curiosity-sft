#!/usr/bin/env bash
# M5 setup queue (STATUS decisions 32.3-32.4), after the Exp 2 follow-ups:
#   0. GPU gate: full-FT tests (8-bit AdamW, WC numbers, bf16 save + vLLM eval, determinism)
#      and the Exp 1a regression for the WC methods (LoRA WC numbers unchanged)
#   1. full-FT LR search: RAND, half budget, LR 1e-5 / 2e-5 / 4e-5 (dev loss; no extension)
#   2. WC check on the 2e-5 run (PLAN §4 saturation rule)
# Then STOP: the result goes to the user before the M5 runs (decision 32.4).
# pytest temp dirs go to cache/ on disk: one full-FT test session writes ~20 GB (8.4 GB
# round-1 checkpoints), more than the /tmp RAM disk holds; pytest clears --basetemp itself.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Full FT leaves little headroom: without this, 3-5 GiB of GPU memory sat reserved but unusable
# (fragmentation) and the LR runs ran out of memory in the WC logging and the HF generation
# eval. An allocator setting only: it doesn't change any computation (the gate's bit-exact
# Exp 1a regression and the vLLM smoke eval run under it too).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

if [ "${SKIP_GATE:-0}" = 1 ]; then
  say "GPU gate skipped (SKIP_GATE=1): it passed earlier with the same code and settings"
else
say "GPU gate: full-FT tests"
RUN_GPU_TESTS=1 uv run pytest --basetemp=cache/pytest_m5 tests/test_full_ft_gpu.py > logs/pytest_gpu_m5.log 2>&1 \
  || { say "full-FT GPU tests FAILED"; tail -30 logs/pytest_gpu_m5.log; exit 1; }
tail -1 logs/pytest_gpu_m5.log
say "GPU gate: Exp 1a regression for the WC methods"
RUN_GPU_TESTS=1 REGRESSION_METHODS="wc-count wc-adam" uv run pytest --basetemp=cache/pytest_m5_regression tests/test_regression_exp1a_gpu.py \
  > logs/pytest_gpu_m5_regression.log 2>&1 \
  || { say "regression FAILED"; tail -30 logs/pytest_gpu_m5_regression.log; exit 1; }
tail -1 logs/pytest_gpu_m5_regression.log
fi

for lr in 1e-5 2e-5 4e-5; do
  say "full-FT LR search: $lr"
  uv run python scripts/run_queue.py --exp "tune-full-lr$lr" --methods rand --seeds 0 \
    --configs-dir configs/tune-full --config-name "lr$lr" \
    || { say "LR run $lr FAILED"; exit 1; }
done
uv run python scripts/m5_lr_choice.py
d=$(ls -d runs/*_tune-full-lr2e-5_rand_s0 | tail -1)
uv run python scripts/m2_wc_check.py --run-dir "$d" --out results/m5/wc_check_full | tail -40
say "M5_TUNE_DONE"
