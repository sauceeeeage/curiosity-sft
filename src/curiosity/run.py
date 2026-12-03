"""Entry point: uv run python -m curiosity.run --config configs/<x>.yaml --seed <s> [--fast-dev-run]"""

import argparse
import json

from curiosity.config import load_config
from curiosity.train.loop import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-dev-run", action="store_true",
                    help="tiny budget, few probes and eval examples (~2 min smoke test)")
    args = ap.parse_args()
    cfg = load_config(args.config, fast_dev_run=args.fast_dev_run)
    path = run(cfg, args.seed)
    with open(f"{path}/summary.json") as f:
        s = json.load(f)
    print(f"run dir: {path}")
    print(json.dumps({k: s[k] for k in ["steps", "examples_trained", "charged_over_budget",
                                        "final_target_loss", "wall_clock_s", "peak_mem_gb"]},
                     indent=2))


if __name__ == "__main__":
    main()
