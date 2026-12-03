"""Entry point: uv run python -m curiosity.run --config configs/<x>.yaml --seed <s> [--fast-dev-run]"""

import argparse
import json
import os

# Deterministic cuBLAS (must be set before CUDA initializes); see torch reproducibility docs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from curiosity.config import load_config  # noqa: E402
from curiosity.train.loop import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-dev-run", action="store_true",
                    help="tiny budget, few probes and eval examples (~2 min smoke test)")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)  # strict: SDPA backward then uses deterministic kernels
    cfg = load_config(args.config, fast_dev_run=args.fast_dev_run)
    path = run(cfg, args.seed)
    with open(f"{path}/summary.json") as f:
        s = json.load(f)
    print(f"run dir: {path}")
    print(json.dumps({k: s[k] for k in ["steps", "examples_trained", "charged_over_budget",
                                        "final_target_loss", "generation_evals", "wall_clock_s",
                                        "peak_mem_gb"]},
                     indent=2))


if __name__ == "__main__":
    main()
