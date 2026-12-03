"""Greedy generation with vLLM, run inside the separate vLLM environment (PLAN §10):

    envs/vllm/.venv/bin/python scripts/vllm_generate.py --model DIR_OR_ID \\
        --requests in.jsonl --out out.jsonl

Each request line: {"prompt_token_ids": [...], "max_tokens": int, "stop": [...]}.
Each output line: {"text": str, "n_generated": int, "finish_reason": str}, in input order.
Imports only vLLM and the standard library (it does not import the curiosity package).
"""

import argparse
import json
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    with open(args.requests) as f:
        reqs = [json.loads(line) for line in f]
    llm = LLM(model=args.model, tokenizer=args.tokenizer or args.model, dtype="bfloat16",
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, enable_prefix_caching=True, seed=0)
    params = [SamplingParams(temperature=0.0, max_tokens=r["max_tokens"], stop=r["stop"] or None,
                             skip_special_tokens=True) for r in reqs]
    prompts = [{"prompt_token_ids": r["prompt_token_ids"]} for r in reqs]
    t = time.time()
    outs = llm.generate(prompts, params, use_tqdm=False)
    secs = time.time() - t
    with open(args.out, "w") as f:
        for o in outs:
            c = o.outputs[0]
            f.write(json.dumps({"text": c.text, "n_generated": len(c.token_ids),
                                "finish_reason": c.finish_reason}) + "\n")
    n_gen = sum(len(o.outputs[0].token_ids) for o in outs)
    print(json.dumps({"n": len(outs), "generated_tokens": n_gen, "seconds": secs,
                      "gen_tokens_per_s": n_gen / secs}))


if __name__ == "__main__":
    main()
