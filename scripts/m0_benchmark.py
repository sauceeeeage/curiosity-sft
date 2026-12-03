"""M0 GPU benchmark: OLMo 2 1B, LoRA and full FT, at max length 1,024 and 2,048.

For each setting: largest micro-batch that fits (powers of two), training tokens/s
(forward + backward + optimizer step), peak memory, with and without gradient
checkpointing. Full FT tries 32-bit AdamW first, then 8-bit AdamW (bitsandbytes).
Also forward-only tokens/s (probing / eval). Sequences are full-length random tokens
(worst case: no padding savings).

Writes results/m0/benchmark.json. Usage: uv run python scripts/m0_benchmark.py
"""

import gc
import json
import os
import subprocess
import time

import torch

from curiosity.train.losses import per_example_loss_sums, token_losses
from curiosity.train.model import load_learner, precision_info

MODEL = "allenai/OLMo-2-0425-1B"
MAX_MEM_GB = 21.0  # leave room for the desktop on the same GPU
BATCHES = [1, 2, 4, 8, 16, 32]


def other_gpu_mem_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def make_opt(model, kind):
    params = [p for p in model.parameters() if p.requires_grad]
    if kind == "adamw32":
        return torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    import bitsandbytes as bnb
    return bnb.optim.AdamW8bit(params, lr=1e-5, betas=(0.9, 0.999), weight_decay=0.0)


def train_step(model, opt, bs, seqlen):
    """Same loss path as the training loop (chunked CE on labeled positions); every
    position is labeled here, the worst case for memory."""
    ids = torch.randint(0, 100000, (bs, seqlen), device="cuda")
    mask = torch.ones_like(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses, _ = token_losses(model, ids, mask, ids)
    loss = losses.mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return loss.item()


def bench_train(mode, seqlen, gc_on, opt_kind):
    """Largest power-of-two micro-batch under MAX_MEM_GB, and its throughput."""
    best = None
    for bs in BATCHES:
        model = opt = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model = load_learner(MODEL, mode, grad_checkpointing=gc_on)
            model.train()
            opt = make_opt(model, opt_kind)
            train_step(model, opt, bs, seqlen)  # warmup (allocates optimizer state)
            torch.cuda.synchronize()
            t = time.time()
            n = 4
            for _ in range(n):
                train_step(model, opt, bs, seqlen)
            torch.cuda.synchronize()
            dt = (time.time() - t) / n
            peak = torch.cuda.max_memory_allocated() / 1e9
            res = {"micro_batch": bs, "tokens_per_s": bs * seqlen / dt, "peak_mem_gb": peak,
                   "step_s": dt}
            if peak > MAX_MEM_GB:
                print(f"  bs={bs}: peak {peak:.1f} GB > {MAX_MEM_GB} GB cap", flush=True)
                break
            best = res
            print(f"  bs={bs}: {res['tokens_per_s']:.0f} tok/s, peak {peak:.1f} GB", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs}: OOM", flush=True)
            break
        finally:
            del model, opt
            gc.collect()
            torch.cuda.empty_cache()
    return best


@torch.no_grad()
def bench_forward(seqlen, bs=16):
    model = load_learner(MODEL, "lora").eval()
    ids = torch.randint(0, 100000, (bs, seqlen), device="cuda")
    mask = torch.ones_like(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        per_example_loss_sums(model, ids, mask, ids)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(4):
            per_example_loss_sums(model, ids, mask, ids)
        torch.cuda.synchronize()
    dt = (time.time() - t) / 4
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"micro_batch": bs, "tokens_per_s": bs * seqlen / dt}


def bench_generation(n_prompts=128, max_new_tokens=384):
    """HF greedy generation throughput on GSM8K train questions (AI2-SFT)."""
    import glob
    import pandas as pd
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    from curiosity.eval.generate import generate_greedy
    sft = "allenai/OLMo-2-0425-1B-SFT"
    root = snapshot_download("openai/gsm8k", repo_type="dataset", local_files_only=True)
    q = pd.read_parquet(sorted(glob.glob(f"{root}/main/train-*.parquet"))[0])["question"][:n_prompts]
    convs = [[{"role": "user", "content": x}] for x in q]
    tok = AutoTokenizer.from_pretrained(sft, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(sft, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True).cuda().eval()
    out = []
    for bs in [32, 64, 128]:
        torch.cuda.reset_peak_memory_stats()
        _, st = generate_greedy(model, tok, convs, max_new_tokens, bs)
        st.update(batch_size=bs, max_new_tokens=max_new_tokens,
                  peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        print(f"generation bs={bs}: {st['gen_tokens_per_s']:.0f} gen tok/s, {st['seconds']:.0f}s", flush=True)
        out.append(st)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main():
    os.makedirs("results/m0", exist_ok=True)
    results = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "mem_cap_gb": MAX_MEM_GB,
               "other_gpu_mem_mb_at_start": other_gpu_mem_mb(), "runs": []}
    m = load_learner(MODEL, "lora")
    results["precision_lora"] = precision_info(m)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    settings = [("lora", "adamw32"), ("full", "adamw32"), ("full", "adamw8")]
    for seqlen in [1024, 2048]:
        for mode, opt_kind in settings:
            for gc_on in [False, True]:
                print(f"{mode} {opt_kind} seqlen={seqlen} grad_ckpt={gc_on}", flush=True)
                best = bench_train(mode, seqlen, gc_on, opt_kind)
                results["runs"].append({"mode": mode, "optimizer": opt_kind, "seqlen": seqlen,
                                        "grad_checkpointing": gc_on, "best": best})
        results.setdefault("forward_only", {})[seqlen] = bench_forward(seqlen)
        print(f"forward-only seqlen={seqlen}: {results['forward_only'][seqlen]}", flush=True)
    results["generation_hf"] = bench_generation()
    with open("results/m0/benchmark.json", "w") as f:
        json.dump(results, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
