"""M2 harness check (PLAN §10): compare OLMES's gsm8k::tulu score for AI2-SFT with ours at
matched settings, and check that our prompts are identical to OLMES's saved requests.

Reads results/olmes/gsm8k_tulu_ai2sft/ (OLMES output) and our full-GSM8K evals of AI2-SFT
(results/evals/allenai__OLMo-2-0425-1B-SFT__vllm_check_full__{vllm,hf}.json).
Writes results/main/olmes_check.json.
"""

import argparse
import glob
import json
import os

from transformers import AutoTokenizer

from curiosity.data.chat import render
from curiosity.eval.suite import gsm8k_messages

OUT = "results/olmes/gsm8k_tulu_ai2sft"


def _find(pattern, root):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--olmes-dir", default=OUT)
    ap.add_argument("--requests-dir", default=None, help="where OLMES's saved requests are")
    args = ap.parse_args()
    metrics_path = _find("task-*-metrics.json", args.olmes_dir)
    olmes_score = None
    if metrics_path:
        m = json.load(open(metrics_path))
        mm = m.get("metrics", m)
        olmes_score = mm.get("exact_match", mm.get("primary_score"))
    ours = {b: json.load(open(f"results/evals/allenai__OLMo-2-0425-1B-SFT__vllm_check_full__{b}.json"))
            ["scores"]["gsm8k_test"]["score"] for b in ("vllm", "hf")}

    # Prompt identity: render OLMES's saved request contexts with the chat template and
    # compare with ours for the same GSM8K test items.
    req_path = _find("*requests.jsonl", args.requests_dir or args.olmes_dir)
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)
    from curiosity.data.benchmarks import gsm8k_test

    test = gsm8k_test()
    n_cmp = n_same = 0
    example_diff = None
    if req_path:
        for line in open(req_path):
            r = json.loads(line)
            ctx = r.get("request", {}).get("context", r.get("context"))
            doc_id = r.get("doc_id", r.get("native_id"))
            if not isinstance(ctx, dict) or doc_id is None:
                continue
            olmes_text = tok.apply_chat_template(ctx["messages"], tokenize=False,
                                                 add_generation_prompt=True) + (ctx.get("assistant_prefix") or "")
            our_text = render(gsm8k_messages(test.iloc[int(doc_id)]["prompt"]),
                              add_generation_prompt=True) + "Answer:"
            n_cmp += 1
            n_same += olmes_text == our_text
            if olmes_text != our_text and example_diff is None:
                i = next((j for j in range(min(len(olmes_text), len(our_text)))
                          if olmes_text[j] != our_text[j]), None)
                example_diff = {"doc_id": doc_id, "first_diff_char": i,
                                "olmes": olmes_text[max(0, (i or 0) - 60):(i or 0) + 60],
                                "ours": our_text[max(0, (i or 0) - 60):(i or 0) + 60]}
    out = {"olmes_metrics_file": metrics_path, "olmes_exact_match": olmes_score,
           "ours_vllm": ours["vllm"], "ours_hf": ours["hf"],
           "diff_points_vllm": None if olmes_score is None else 100 * (ours["vllm"] - olmes_score),
           "diff_points_hf": None if olmes_score is None else 100 * (ours["hf"] - olmes_score),
           "prompts_compared": n_cmp, "prompts_identical": n_same, "example_prompt_diff": example_diff}
    json.dump(out, open("results/main/olmes_check.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
