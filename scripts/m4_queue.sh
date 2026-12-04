#!/usr/bin/env bash
# M4 queue (run in tmux), after M3 approval and the merge of m4-m7-build (STATUS decision 29):
#   1. full test suite including the GPU tests (stops here on any failure)
#   2. one-time inputs for M7 once the 7B downloads are done: the 7B teacher's probe losses
#      (bf16, decision 29.9; nothing else on the GPU) and the judge's cluster descriptions,
#      then the Exp 3 GPU tests that needed them
#   3. finalist benchmarks for MID-PPL, seeds 0-2 (decision 29.4)
#   4. Exp 1b: LP-solve and GOLD-solve x seeds 0-2
# Every step skips finished work, so the script can be re-run after an interruption.
# START=<stage> skips the stages before it: tests, onetime, exp3tests, finalists, exp1b.
# Usage: bash scripts/m4_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
STAGES=(tests onetime exp3tests finalists exp1b)
START=${START:-tests}
at() {  # true if stage $1 is at or after START
  local i j
  for i in "${!STAGES[@]}"; do [[ ${STAGES[$i]} == "$START" ]] && break; done
  for j in "${!STAGES[@]}"; do [[ ${STAGES[$j]} == "$1" ]] && break; done
  [[ $j -ge $i ]]
}

if ! at tests; then
  rc=0
elif [[ "${SKIP_FULL_SUITE:-0}" == 1 ]]; then
  # after a full-suite run whose only failures were in the Exp 1b/3 GPU tests: rerun those
  say "rerun of the Exp 1b GPU tests (Exp 3 GPU tests run below)"
  RUN_GPU_TESTS=1 uv run pytest -rs tests/test_exp1b_gpu.py > logs/pytest_gpu_exp1b.log 2>&1
  rc=$?
  tail -5 logs/pytest_gpu_exp1b.log
else
  say "full test suite incl. GPU tests"
  RUN_GPU_TESTS=1 uv run pytest -rs > logs/pytest_gpu_full.log 2>&1
  rc=$?
  tail -15 logs/pytest_gpu_full.log
fi
if [[ $rc -ne 0 ]]; then say "TESTS FAILED (rc=$rc); stopping"; exit 1; fi

if at onetime; then
say "waiting for the 7B downloads"
until [[ $(grep -c "rc=" logs/download_done.log 2>/dev/null) -ge 2 ]]; do sleep 30; done
cat logs/download_done.log
if grep -q "rc=[1-9]" logs/download_done.log; then say "a download failed; stopping"; exit 1; fi

say "one-time: 7B teacher probe losses (bf16)"
uv run python scripts/one_time_teacher.py --pool-dir data/pools/main --precision bf16 \
  > logs/one_time_teacher.log 2>&1 || { say "teacher scoring failed"; tail logs/one_time_teacher.log; exit 1; }
tail -3 logs/one_time_teacher.log

say "one-time: cluster descriptions (judge, 4-bit)"
uv run python scripts/one_time_cluster_descriptions.py --pool-dir data/pools/main \
  > logs/cluster_descriptions.log 2>&1 || { say "descriptions failed"; tail logs/cluster_descriptions.log; exit 1; }
tail -3 logs/cluster_descriptions.log
fi

if at exp3tests; then
say "Exp 3 GPU tests (${EXP3_K:-all four teachers})"
RUN_GPU_TESTS=1 uv run pytest -rs tests/test_exp3_gpu.py ${EXP3_K:+-k "$EXP3_K"} > logs/pytest_gpu_exp3.log 2>&1
rc=$?
tail -8 logs/pytest_gpu_exp3.log
if [[ $rc -ne 0 ]]; then say "EXP 3 GPU TESTS FAILED (rc=$rc); stopping"; exit 1; fi
fi

if at finalists; then
say "finalists: MID-PPL seeds 0-2"
bash scripts/m3_finalists.sh mid-ppl
fi

say "Exp 1b: LP-solve, GOLD-solve x seeds 0-2"
uv run python scripts/run_queue.py --exp exp1b --seeds 0 1 2 --methods lp-solve gold-solve

say "M4_QUEUE_DONE"
