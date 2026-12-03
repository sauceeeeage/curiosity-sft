#!/usr/bin/env bash
# M2 tuning (PLAN §5, §9): LR search with RAND, then τ search with LP-rel at the chosen LR.
# Both at half budget on the main pool; selection by the lowest final dev-split loss
# (dev data only). Run inside tmux; logs in logs/tune-*/.
set -euo pipefail
cd "$(dirname "$0")/.."
for lr in 5e-5 1e-4 2e-4; do
  uv run python scripts/run_queue.py --exp "tune-lr$lr" --methods rand --seeds 0 --configs-dir configs/tune --config-name "lr$lr"
done
BEST_LR=$(uv run python - <<'EOF'
import glob, json, yaml
best = None
for d in glob.glob("runs/*_tune-lr*_rand_s0"):
    ev = [json.loads(l) for l in open(f"{d}/eval.jsonl")]
    loss = [e for e in ev if e.get("task") == "target_loss" and e["final"]][-1]["target_loss"]
    lr = yaml.safe_load(open(f"{d}/config.yaml"))["optim"]["lr"]
    if best is None or loss < best[0]:
        best = (loss, lr)
print(best[1])
EOF
)
echo "chosen LR: $BEST_LR"
for tau in 0.25 0.5 1.0; do
  sed -i "s/lr: LR_FROM_SEARCH/lr: $BEST_LR/" "configs/tune/tau$tau.yaml"
  uv run python scripts/run_queue.py --exp "tune-tau$tau" --methods lp-rel --seeds 0 --configs-dir configs/tune --config-name "tau$tau"
done
echo TUNING_DONE
