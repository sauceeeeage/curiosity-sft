"""One-time (PLAN §7, §8.2): the 7B teacher's loss on every loss probe, for T-EXCESS.

The teacher (allenai/OLMo-2-1124-7B-SFT) uses the same tokenizer and chat template as the
1B models (checked: identical token ids on all 544 probes), so it scores exactly the
learner's probe tokens. Precision: bf16 by default (approved, decision 29.9; about 15 GB,
fits for forward-only scoring); `--precision 4bit` (bitsandbytes NF4) is PLAN §7's original.
Run it while no other job uses the GPU.
N for the FLOPs count follows decision 15: matmul weights only, no input embedding.

Cached under cache/one_time/ (item `probe_loss_teacher`) and logged in
results/one_time_costs.csv. Writes results/<pool>/teacher_probe_losses.csv.

Usage: uv run python scripts/one_time_teacher.py --pool-dir data/pools/main [--precision 4bit]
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

TEACHER = "allenai/OLMo-2-1124-7B-SFT"
TOK = "allenai/OLMo-2-0425-1B-SFT"
BASE = "allenai/OLMo-2-0425-1B"


def load_teacher(name: str, precision: str):
    kw = {"attn_implementation": "sdpa", "local_files_only": True}
    if precision == "4bit":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForCausalLM.from_pretrained(name, device_map="cuda", **kw).eval()
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, **kw).cuda().eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/main")
    ap.add_argument("--model", default=TEACHER)
    ap.add_argument("--precision", choices=["4bit", "bf16"], default="bf16")
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True, warn_only=args.precision == "4bit")
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    probes = load_split(args.pool_dir, "probes", tok, max_len=args.max_len)
    probes = probes.subset(probes.frame["loss_probe"].to_numpy())
    key = onetime.tokens_hash(probes, {"max_len": args.max_len, "precision": args.precision})

    hit = onetime.load("probe_loss_teacher", args.model, key)
    if hit is None:
        t_load = time.time()
        model = load_teacher(args.model, args.precision)
        load_s = time.time() - t_load
        n_mm = matmul_params(model) if args.precision == "bf16" else None
        if n_mm is None:  # 4-bit weights are packed; count from the config's shapes instead
            from accelerate import init_empty_weights
            from transformers import AutoConfig

            with init_empty_weights():
                meta = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(args.model))
            n_mm = matmul_params(meta)
        torch.cuda.synchronize()
        t = time.time()
        s, c = measure_losses(model, probes, 8192, tok.pad_token_id)
        torch.cuda.synchronize()
        tokens = int(probes.n_tokens.sum())
        hit = {"sums": s.tolist(), "counts": c.tolist(), "ids": probes.ids,
               "flops": forward_flops(n_mm, tokens), "gpu_s": time.time() - t, "load_s": load_s,
               "tokens": tokens, "n_examples": len(probes), "matmul_params": n_mm,
               "precision": args.precision, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        onetime.save("probe_loss_teacher", args.model, key, hit, used_by="T-EXCESS (Exp 3)")
    teacher = by_cluster(probes, np.array(hit["sums"]), np.array(hit["counts"]))

    bkey = onetime.tokens_hash(probes, {"max_len": args.max_len})
    base_hit = onetime.load("probe_loss_round0", BASE, bkey)
    base = by_cluster(probes, np.array(base_hit["sums"]), np.array(base_hit["counts"])) if base_hit else {}
    with open(os.path.join(args.pool_dir, "manifest.json")) as f:
        man = json.load(f)
    kind = {c: "real" for c in man["cluster_ids"]["real"]}
    kind[man["cluster_ids"]["noise"]], kind[man["cluster_ids"]["repeat"]] = "NOISE", "REPEAT"
    df = pd.DataFrame([{"cluster": c, "kind": kind[c], "teacher_loss": teacher[c],
                        "base_round0_loss": base.get(c, np.nan),
                        "base_minus_teacher": base.get(c, np.nan) - teacher[c]} for c in sorted(teacher)])
    out = os.path.join("results", man["spec"]["name"])
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "teacher_probe_losses.csv"), index=False, float_format="%.4f")
    print(df.to_string(index=False))
    print(json.dumps({k: hit[k] for k in ("flops", "gpu_s", "load_s", "precision", "peak_mem_gb",
                                          "matmul_params") if k in hit}))


if __name__ == "__main__":
    main()
