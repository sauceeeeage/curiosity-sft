#!/usr/bin/env bash
# M3 queue (run in tmux): Exp 1a (30 runs, seed-major), then the additions approved on
# Dec 3 (STATUS decision 27), in this order:
#   extra seeds 3-4 (RAND, UNIF, LP-rel, best measure) -> tau sensitivity (best at 0.25
#   and 1.0, 2 seeds) -> secondary budget (best, exactly 10k examples, 2 seeds) -> FULL.
# The best measure is picked by scripts/best_measure.py (decision 26) once Exp 1a is done.
# Every step skips finished runs, so the script can be re-run after an interruption.
# Usage: bash scripts/m3_queue.sh <frozen LR>
set -uo pipefail
cd "$(dirname "$0")/.."
LR=$1
TAU=0.5
COMMON=(--lr "$LR" --wc-variant wc_count_x1_A --backend vllm --tier every_run)
say() { echo "[$(date +%H:%M:%S)] $*"; }

say "Exp 1a: 10 methods x seeds 0-2"
uv run python scripts/run_queue.py --exp exp1a --seeds 0 1 2 \
  --methods rand unif high-loss mid-ppl static-e2h lp-rel lp-abs wc-adam wc-count gold-ref

BEST=$(uv run python scripts/best_measure.py 2>/dev/null | tail -1)
case "$BEST" in
  lp-rel|lp-abs|wc-adam|wc-count|gold-ref) say "best measure: $BEST" ;;
  *) say "best measure not available (Exp 1a incomplete?); stopping before the additions"; exit 1 ;;
esac

say "extra seeds 3-4: RAND, UNIF, LP-rel, $BEST"
METHODS=$(printf "%s\n" rand unif lp-rel "$BEST" | awk '!seen[$0]++' | tr '\n' ' ')
uv run python scripts/run_queue.py --exp exp1a --seeds 3 4 --methods $METHODS

for T in 0.25 1.0; do
  say "tau sensitivity: $BEST at tau=$T"
  uv run python scripts/make_exp_configs.py --exp "tau-sens$T" --methods "$BEST" --tau "$T" "${COMMON[@]}"
  uv run python scripts/run_queue.py --exp "tau-sens$T" --seeds 0 1 --methods "$BEST"
done

say "secondary budget: $BEST on exactly 10k examples"
uv run python scripts/make_exp_configs.py --exp secondary --methods "$BEST" --tau "$TAU" \
  --budget-mode examples --budget 10000 "${COMMON[@]}"
uv run python scripts/run_queue.py --exp secondary --seeds 0 1 --methods "$BEST"

say "FULL: one pass over the whole 50k pool"
uv run python scripts/make_exp_configs.py --exp full --methods full --tau "$TAU" \
  --budget-mode examples --budget 50000 "${COMMON[@]}"
uv run python scripts/run_queue.py --exp full --seeds 0 --methods full

say "M3_QUEUE_DONE"
