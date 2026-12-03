#!/usr/bin/env bash
# M2 harness check (PLAN §10): OLMES gsm8k::tulu on AI2-SFT, in OLMES's own environment,
# with raw requests saved so our prompts can be compared with OLMES's exactly.
# Usage: bash scripts/olmes_check.sh   (writes results/olmes/gsm8k_tulu_ai2sft/)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/olmes/gsm8k_tulu_ai2sft
mkdir -p "$OUT"
envs/olmes/.venv/bin/olmes \
  --model allenai/OLMo-2-0425-1B-SFT \
  --model-type vllm \
  --model-args '{"gpu_memory_utilization": 0.6, "max_length": 4096}' \
  --task gsm8k::tulu \
  --save-raw-requests true \
  --output-dir "$OUT"
