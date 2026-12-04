"""One-time: AI2-SFT's (or another reference model's) loss on every loss probe (PLAN §8.2).
Used by GOLD-ref (its "floor") and, in M1, to report AI2-SFT's loss on the NOISE probes.

Cached under cache/one_time/ (item `probe_loss_ref`) and logged in
results/one_time_costs.csv. Writes results/<pool>/ref_probe_losses.csv with, per cluster,
the reference model's loss next to the base model's cached round-0 loss.

Usage: uv run python scripts/one_time_ref.py --pool-dir data/pools/mvp
"""

import argparse
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from curiosity import onetime  # noqa: E402
from curiosity.compute import forward_flops, matmul_params  # noqa: E402
from curiosity.data.dataset import load_split  # noqa: E402
from curiosity.train.loop import by_cluster, measure_losses  # noqa: E402

REF = "allenai/OLMo-2-0425-1B-SFT"
BASE = "allenai/OLMo-2-0425-1B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/mvp")
    ap.add_argument("--model", default=REF)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    tok = AutoTokenizer.from_pretrained(REF, local_files_only=True)
    probes = load_split(args.pool_dir, "probes", tok, max_len=args.max_len)
    probes = probes.subset(probes.frame["loss_probe"].to_numpy())
    key = onetime.tokens_hash(probes, {"max_len": args.max_len})

    hit = onetime.load("probe_loss_ref", args.model, key)
    if hit is None:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa",
                                                     local_files_only=True).cuda().eval()
        n_mm = matmul_params(model)
        torch.cuda.synchronize()
        t = time.time()
        s, c = measure_losses(model, probes, 16384, tok.pad_token_id)
        torch.cuda.synchronize()
        tokens = int(probes.n_tokens.sum())
        hit = {"sums": s.tolist(), "counts": c.tolist(), "ids": probes.ids,
               "flops": forward_flops(n_mm, tokens), "gpu_s": time.time() - t,
               "tokens": tokens, "n_examples": len(probes), "matmul_params": n_mm}
        onetime.save("probe_loss_ref", args.model, key, hit,
                     used_by="GOLD-ref floor; M1 NOISE diagnostic")
    ref = by_cluster(probes, np.array(hit["sums"]), np.array(hit["counts"]))

    base_hit = onetime.load("probe_loss_round0", BASE, key)
    base = by_cluster(probes, np.array(base_hit["sums"]), np.array(base_hit["counts"])) \
        if base_hit else {}
    with open(os.path.join(args.pool_dir, "manifest.json")) as f:
        man = json.load(f)
    kind = {c: "real" for c in man["cluster_ids"]["real"]}
    kind[man["cluster_ids"]["noise"]] = "NOISE"
    kind[man["cluster_ids"]["repeat"]] = "REPEAT"
    for c, k in man["cluster_ids"].get("junk_kind", {}).items():  # junk20 pool (decision 30.1)
        kind[int(c)] = f"junk-{k}"
    df = pd.DataFrame([{"cluster": c, "kind": kind[c], "ref_loss": ref[c],
                        "base_round0_loss": base.get(c, np.nan),
                        "base_minus_ref": base.get(c, np.nan) - ref[c]} for c in sorted(ref)])
    out = os.path.join("results", man["spec"]["name"])
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "ref_probe_losses.csv"), index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(f"uniform-guessing loss: {man['uniform_guess_loss']:.4f}")


if __name__ == "__main__":
    main()
