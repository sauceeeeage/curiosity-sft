#!/usr/bin/env bash
# Queue after the T-LEARN seeds (STATUS decision 33.6): the optional T-LLM-SHUFFLED ablation
# (seeds 0-2), then M8 phase 1 and phase 2 (../nanoGPT-joint, its own environment).
# Launched after the exp3-tllm-shuffled branch is merged and its GPU test has passed.
#   - A failed ablation run doesn't stop M8 (the ablation is optional).
#   - M8 phase 1 stops itself if J1(a)'s replication check fails; phase 2 then doesn't run.
# Usage (tmux): bash scripts/queue_after_tlearn.sh > logs/queue_after_tlearn.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
say() { echo "[$(date +%H:%M:%S)] $*"; }
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader

say "Exp 3 ablation: T-LLM-SHUFFLED x seeds 0-2"
uv run python scripts/run_queue.py --exp exp3 --methods t-llm-shuffled --seeds 0 1 2 \
  || say "ablation had failures (continuing to M8)"
say "TLLM_SHUFFLED_DONE"

say "M8 phase 1 (seed 1337) -> logs/m8_phase1.log"
(cd ../nanoGPT-joint && PHASE=1 bash run_joint.sh) > logs/m8_phase1.log 2>&1
rc=$?
tail -3 logs/m8_phase1.log
if [[ $rc != 0 ]]; then say "M8 phase 1 stopped (exit $rc): no phase 2; report first"; exit 1; fi

say "M8 phase 2 (seed 1338) -> logs/m8_phase2.log"
(cd ../nanoGPT-joint && PHASE=2 bash run_joint.sh) > logs/m8_phase2.log 2>&1
tail -3 logs/m8_phase2.log
say "QUEUE_AFTER_TLEARN_DONE"
