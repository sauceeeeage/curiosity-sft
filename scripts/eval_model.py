"""Evaluate a model on a generation tier (eval/suite.py) with the HF or vLLM backend.

    # a Hugging Face model (base model, AI2-SFT), e.g. reference numbers or the vLLM check
    uv run python scripts/eval_model.py --model allenai/OLMo-2-0425-1B-SFT --tier every_run --backend vllm
    # a finished run (merges its saved LoRA adapter), e.g. finalist benchmarks
    uv run python scripts/eval_model.py --run-dir runs/<dir> --tier finalists --backend vllm

Writes results/evals/<name>__<tier>__<backend>.json (scores + generation stats) and the
raw generations next to it (…_generations.jsonl, gitignored via cache/ if large).
"""

import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
import yaml  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from curiosity.eval.runner import cleanup, evaluate, merge_lora  # noqa: E402

TOK = "allenai/OLMo-2-0425-1B-SFT"


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--model")
    g.add_argument("--run-dir")
    ap.add_argument("--tier", required=True)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--pool-dir", default="data/pools/main")
    ap.add_argument("--out-dir", default="results/evals")
    ap.add_argument("--suffix", default="", help="appended to the output names (repeat evaluations)")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOK, local_files_only=True)
    pool_dir = args.pool_dir
    adapter = None
    if args.run_dir:
        with open(os.path.join(args.run_dir, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        name, base, pool_dir = os.path.basename(args.run_dir.rstrip("/")), cfg["model"], cfg["pool_dir"]
        adapter = os.path.join(args.run_dir, "final")
        # vLLM needs merged weights; HF evaluates the unmerged adapter, exactly as trained
        model_dir = merge_lora(base, adapter, TOK) if args.backend == "vllm" else base
    else:
        name, model_dir = args.model.replace("/", "__"), args.model
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs("cache/generations", exist_ok=True)
    stem = f"{name}__{args.tier}__{args.backend}{args.suffix}"
    gen_path = os.path.join("cache/generations", stem + ".jsonl")
    try:
        if args.backend == "vllm":
            results, stats = evaluate(args.tier, pool_dir, tok, "vllm", model_dir=model_dir,
                                      tokenizer_name=TOK if args.model else model_dir,
                                      generations_path=gen_path)
        else:
            torch.use_deterministic_algorithms(True)
            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                         attn_implementation="sdpa",
                                                         local_files_only=True)
            if adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, adapter)
            model = model.cuda().eval()
            results, stats = evaluate(args.tier, pool_dir, tok, "hf", model=model,
                                      generations_path=gen_path)
    finally:
        if args.run_dir and args.backend == "vllm":
            cleanup(model_dir)
    summary = {"model": args.model or args.run_dir, "tier": args.tier, "backend": args.backend,
               "pool_dir": pool_dir, "generation": stats,
               "scores": {t: {k: v for k, v in r.items() if k != "items"} for t, r in results.items()},
               "items": {t: r["items"] for t, r in results.items()}}
    with open(os.path.join(args.out_dir, stem + ".json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"scores": summary["scores"], "generation": stats}, indent=1))


if __name__ == "__main__":
    main()
