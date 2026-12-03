#!/usr/bin/env bash
# M2 GPU work after tuning (run in tmux): one-time caches for the main pool, reference
# evals for the base model and AI2-SFT, the OLMES harness check, and the vLLM-vs-HF check
# on a trained LoRA run (merge fidelity). Each step logs to logs/m2_after_tune/.
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/m2_after_tune
mkdir -p "$L"
step() { echo "[$(date +%H:%M:%S)] $1"; shift; "$@" > "$L/$(echo "$1 $2 $3 $4 $5" | md5sum | cut -c1-8).log" 2>&1 && echo "   ok" || echo "   FAILED"; }
step "AI2-SFT reference probe losses (main)" uv run python scripts/one_time_ref.py --pool-dir data/pools/main
step "MID-PPL pool scores (main)" uv run python scripts/one_time_pool_scores.py --pool-dir data/pools/main
for m in allenai/OLMo-2-0425-1B allenai/OLMo-2-0425-1B-SFT; do
  step "every_run eval (vLLM) $m" uv run python scripts/eval_model.py --model $m --tier every_run --backend vllm
  step "finalists eval (vLLM) $m" uv run python scripts/eval_model.py --model $m --tier finalists --backend vllm
done
step "OLMES gsm8k::tulu (AI2-SFT)" bash scripts/olmes_check.sh
BEST=$(ls -d runs/*_tune-lr*_rand_s0 | head -1)
BEST=$(uv run python -c "
import glob, json
best = None
for d in glob.glob('runs/*_tune-lr*_rand_s0'):
    ev = [json.loads(l) for l in open(f'{d}/eval.jsonl')]
    loss = [e for e in ev if e.get('task') == 'target_loss' and e['final']][-1]['target_loss']
    if best is None or loss < best[0]: best = (loss, d)
print(best[1])")
step "vLLM check on trained LoRA run, vLLM ($BEST)" uv run python scripts/eval_model.py --run-dir "$BEST" --tier vllm_check --backend vllm
step "vLLM check on trained LoRA run, HF unmerged ($BEST)" uv run python scripts/eval_model.py --run-dir "$BEST" --tier vllm_check --backend hf
echo AFTER_TUNE_DONE
