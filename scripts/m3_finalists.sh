#!/usr/bin/env bash
# M3 finalist benchmarks (PLAN §10): MATH-500, HumanEval+ and MBPP+ for the top 3 Exp 1a
# methods (other than RAND) by mean final target loss over seeds 0-2 -- the same ranking
# as the best-measure rule -- plus RAND. AI2-SFT's numbers are already in results/evals/.
# Skips evals that already have a result file. Usage: bash scripts/m3_finalists.sh <m1> <m2> <m3>
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date +%H:%M:%S)] $*"; }
fails=()
for m in rand "$@"; do
  for s in 0 1 2; do
    d=$(ls -d runs/*_exp1a_${m}_s${s} | tail -1)
    out="results/evals/$(basename "$d")__finalists__vllm.json"
    if [[ -f "$out" ]]; then say "skip $m s$s (done)"; continue; fi
    say "start $m s$s"
    if uv run python scripts/eval_model.py --run-dir "$d" --tier finalists --backend vllm \
        > "logs/finalists_${m}_s${s}.log" 2>&1; then say "ok $m s$s"; else say "FAIL $m s$s"; fails+=("$m/s$s"); fi
  done
done
say "finalists done; failures: ${fails[*]:-none}"
