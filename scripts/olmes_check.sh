#!/usr/bin/env bash
# M2 harness check (PLAN §10): OLMES gsm8k::tulu on AI2-SFT, in OLMES's own environment,
# with raw requests saved so our prompts can be compared with OLMES's exactly.
# OLMES's vLLM path fails (its pinned lm_eval 0.4.3 calls a vLLM API removed in 0.11),
# so this uses OLMES's HF backend.
# Usage: bash scripts/olmes_check.sh   (writes results/olmes/gsm8k_tulu_ai2sft/)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/olmes/gsm8k_tulu_ai2sft
mkdir -p "$OUT"
# the OLMES launcher starts `python -m oe_eval.run_eval`, so its env must come first on PATH
export VIRTUAL_ENV="$PWD/envs/olmes/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
olmes \
  --model allenai/OLMo-2-0425-1B-SFT \
  --model-type hf \
  --model-args '{"max_length": 4096, "trust_remote_code": false, "dtype": "bfloat16"}' \
  --batch-size 8 \
  --task gsm8k::tulu \
  --save-raw-requests true \
  --output-dir "$OUT"
