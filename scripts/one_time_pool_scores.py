"""One-time: the base model's response loss on every pool example (PLAN §8.2).
Used by MID-PPL (middle band) and Exp 2's easy→hard order. Not charged to any run.

Cached under cache/one_time/ (item `pool_loss_base`, keyed by the pool's token-id hash);
cost logged in results/one_time_costs.csv.

Usage: uv run python scripts/one_time_pool_scores.py --pool-dir data/pools/main
"""

import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from curiosity import onetime  # noqa: E402
from curiosity.compute import forward_flops, matmul_params  # noqa: E402
from curiosity.data.dataset import load_split  # noqa: E402
from curiosity.train.loop import measure_losses  # noqa: E402

BASE = "allenai/OLMo-2-0425-1B"
TOK = "allenai/OLMo-2-0425-1B-SFT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", required=True)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    pool = load_split(args.pool_dir, "pool", tok)
    key = onetime.tokens_hash(pool, {"max_len": args.max_len})
    if onetime.load("pool_loss_base", BASE, key) is not None:
        print("already cached")
        return
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    n_mm = matmul_params(model)
    torch.cuda.synchronize()
    t = time.time()
    s, c = measure_losses(model, pool, 16384, tok.pad_token_id)
    torch.cuda.synchronize()
    tokens = int(pool.n_tokens.sum())
    onetime.save("pool_loss_base", BASE, key,
                 {"sums": s.tolist(), "counts": c.tolist(), "ids": pool.ids,
                  "flops": forward_flops(n_mm, tokens), "gpu_s": time.time() - t, "tokens": tokens,
                  "n_examples": len(pool), "matmul_params": n_mm},
                 used_by="MID-PPL (middle band); Exp 2 easy-to-hard order")
    loss = s / np.maximum(c, 1)
    print(f"scored {len(pool)} examples in {time.time() - t:.0f}s; "
          f"mean response loss {loss.mean():.3f}, median {np.median(loss):.3f}")


if __name__ == "__main__":
    main()
