#!/usr/bin/env bash
# Junk-cluster stress test queue (STATUS decision 30.1; design docs/proposals/junk_stress.md).
# Runs right after M6, then M7 follows (decision 30.1). Steps:
#   0. wait until the M6 queue is done (no GPU use before that)
#   1. one-time: AI2-SFT reference probe losses on the junk20 probes (GOLD-ref)
#   2. smoke test: fast-dev runs of GOLD-ref and WC-Count on junk20 (catches pool problems
#      before the long queue; fast-dev runs write to runs/*_junk20-fastdev_*, never used)
#   3. RAND, UNIF, HIGH-LOSS, LP-rel, GOLD-ref, WC-Count x seeds 0-2, seed-major
# Skips finished runs. Usage: bash scripts/junk_queue.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }

if [[ "${NO_WAIT:-0}" != 1 ]]; then
  say "waiting for the M6 queue to finish"
  until grep -q "M6_QUEUE_DONE" logs/m6_queue.log 2>/dev/null; do sleep 30; done
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

say "one-time: AI2-SFT reference probe losses on junk20"
uv run python scripts/one_time_ref.py --pool-dir data/pools/junk20 > logs/one_time_ref_junk20.log 2>&1 \
  || { say "reference losses failed"; tail logs/one_time_ref_junk20.log; exit 1; }
tail -3 logs/one_time_ref_junk20.log

for m in gold-ref wc-count; do
  say "smoke: fast-dev $m on junk20"
  uv run python -m curiosity.run --config configs/junk20/$m.yaml --seed 0 --fast-dev-run \
    > logs/junk20_smoke_$m.log 2>&1 || { say "smoke $m FAILED"; tail logs/junk20_smoke_$m.log; exit 1; }
done

say "junk20: 6 methods x seeds 0-2"
uv run python scripts/run_queue.py --exp junk20 --seeds 0 1 2 \
  --methods rand unif high-loss lp-rel gold-ref wc-count

say "JUNK_QUEUE_DONE"
