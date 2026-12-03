"""Run a generation-eval tier (suite.py) on a model with the HF or vLLM backend.

vLLM runs in its own environment (envs/vllm), as a subprocess, and only for evaluation
(PLAN §10). For a LoRA run, the adapter is first merged into the base model: weights are
merged in fp32 and saved once in bf16 to a temporary directory, which is deleted after.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

import torch

from curiosity.data.chat import prompt_ids
from curiosity.eval.generate import generate_ids
from curiosity.eval.suite import build_requests, score

VLLM_PYTHON = "envs/vllm/.venv/bin/python"
TMP_ROOT = "cache/tmp"


def merge_lora(base: str, adapter_dir: str, tokenizer: str) -> str:
    """Merge a LoRA adapter into its base model; returns a temporary model directory."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(TMP_ROOT, exist_ok=True)
    out = tempfile.mkdtemp(prefix="merged_", dir=TMP_ROOT)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, local_files_only=True)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(tokenizer, local_files_only=True).save_pretrained(out)
    del model
    return out


def vllm_generate(model_dir: str, tokenizer: str, prompts: list[list[int]], reqs: list[dict],
                  gpu_memory_utilization: float = 0.6) -> tuple[list[str], dict]:
    os.makedirs(TMP_ROOT, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TMP_ROOT) as d:
        rin, rout = os.path.join(d, "requests.jsonl"), os.path.join(d, "out.jsonl")
        with open(rin, "w") as f:
            for p, r in zip(prompts, reqs):
                f.write(json.dumps({"prompt_token_ids": p, "max_tokens": r["max_tokens"],
                                    "stop": r["stop"]}) + "\n")
        cmd = [VLLM_PYTHON, "scripts/vllm_generate.py", "--model", model_dir, "--tokenizer",
               tokenizer, "--requests", rin, "--out", rout,
               "--gpu-memory-utilization", str(gpu_memory_utilization)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"vLLM generation failed:\n{proc.stderr[-3000:]}")
        stats = json.loads(proc.stdout.strip().splitlines()[-1])
        with open(rout) as f:
            outs = [json.loads(line) for line in f]
    stats["prompt_tokens"] = sum(len(p) for p in prompts)
    return [o["text"] for o in outs], stats


def hf_generate(model, tok, prompts, reqs, batch_size: int = 64) -> tuple[list[str], dict]:
    """HF generation, grouped by task (each task has its own max tokens and stop strings)."""
    replies = [""] * len(reqs)
    stats = {"n": 0, "prompt_tokens": 0, "generated_tokens": 0, "seconds": 0.0}
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(reqs):
        groups.setdefault((r["max_tokens"], tuple(r["stop"])), []).append(i)
    model.eval()
    for (max_tokens, stop), idx in groups.items():
        out, st = generate_ids(model, tok, [prompts[i] for i in idx], max_tokens, batch_size,
                               list(stop) or None)
        for i, t in zip(idx, out):
            replies[i] = t
        for k in ("n", "prompt_tokens", "generated_tokens", "seconds"):
            stats[k] += st[k]
    stats["gen_tokens_per_s"] = stats["generated_tokens"] / max(stats["seconds"], 1e-9)
    return replies, stats


def evaluate(tier: str, pool_dir: str, tok, backend: str, model=None, model_dir: str | None = None,
             tokenizer_name: str | None = None, generations_path: str | None = None) -> tuple[dict, dict]:
    """Generate and score one tier. HF needs `model` (in memory); vLLM needs `model_dir`."""
    reqs = build_requests(tier, pool_dir)
    prompts = [prompt_ids(r["messages"], tok, r["assistant_prefix"]) for r in reqs]
    if backend == "vllm":
        replies, stats = vllm_generate(model_dir, tokenizer_name or model_dir, prompts, reqs)
    elif backend == "hf":
        replies, stats = hf_generate(model, tok, prompts, reqs)
    else:
        raise ValueError(backend)
    results = score(reqs, replies)
    if generations_path:
        with open(generations_path, "w") as f:
            for r, y in zip(reqs, replies):
                f.write(json.dumps({"task": r["task"], "id": r["id"], "reply": y}) + "\n")
    return results, stats


def cleanup(model_dir: str) -> None:
    """Delete a temporary merged model (only ever something under cache/tmp)."""
    if model_dir and os.path.abspath(model_dir).startswith(os.path.abspath(TMP_ROOT) + os.sep):
        shutil.rmtree(model_dir, ignore_errors=True)
