"""M3 check (CPU only, asked for by the user on Dec 3): IFEval barely moves after SFT
(RAND s0: 20.9% vs base 19.8%) although GSM8K doubles. Is a missing end-of-text token to
blame? Checks the saved IFEval replies (how many hit the 1,024-token cap, loops, role
markers), and whether every SFT target ends with a trained EOS label.

vLLM strips special tokens from the text and finish_reason was not saved, so a reply's
token count is recovered by re-tokenizing it. With stop=[] for IFEval, a reply ends either
at the end-of-text token or at the 1,024-token cap, so "hit the cap" <=> "no EOS".
"""
import json
import sys

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, "src")
from curiosity.data.chat import IGNORE  # noqa: E402
from curiosity.data.dataset import tokenize_record  # noqa: E402
from curiosity.eval.suite import build_requests, score  # noqa: E402

# Usage: uv run python scripts/m3_ifeval_eos_check.py  (writes results/exp1a/ifeval_eos_check.json)
tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)
EOS = tok.eos_token_id
CAP = 1024

SOURCES = {
    "base": "cache/generations/allenai__OLMo-2-0425-1B__every_run__vllm.jsonl",
    "rand_s0": "runs/20261203_exp1a_rand_s0/generations_every_run.jsonl",
    "rand_s1": "runs/20261203_exp1a_rand_s1/generations_every_run.jsonl",
    "wc-count_s0": "runs/20261203_exp1a_wc-count_s0/generations_every_run.jsonl",
    "full_s0": "runs/20261203_full_full_s0/generations_every_run.jsonl",
    "ai2_sft": "cache/generations/allenai__OLMo-2-0425-1B-SFT__every_run__vllm.jsonl",
}

reqs = build_requests("every_run", "data/pools/main")
req_by_id = {r["id"]: r for r in reqs if r["task"] == "ifeval"}

ROLE_MARKERS = ["<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>"]


def repeated_tail(text: str) -> bool:
    """Crude loop detector: the last 100 characters occur at least 3 times in the reply."""
    t = text[-100:]
    return len(text) > 300 and text.count(t) >= 3 if t.strip() else False


out = {}
for name, path in SOURCES.items():
    if not path:
        continue
    rows = [json.loads(l) for l in open(path)]
    by_task = {}
    for task in ("ifeval", "gsm8k_test", "genmath", "kodcode_heldout"):
        rs = [r for r in rows if r["task"] == task]
        n_tok = np.array([len(tok(r["reply"], add_special_tokens=False)["input_ids"]) for r in rs])
        by_task[task] = {"n": len(rs), "mean_tokens": float(n_tok.mean()),
                         "median_tokens": float(np.median(n_tok)),
                         "at_cap_ge1020": int((n_tok >= 1020).sum()) if task == "ifeval" else None,
                         "at_cap_ge500": int((n_tok >= 500).sum()) if task != "ifeval" else None}
    ifr = [r for r in rows if r["task"] == "ifeval"]
    n_tok = np.array([len(tok(r["reply"], add_special_tokens=False)["input_ids"]) for r in ifr])
    capped = n_tok >= 1020
    sub_reqs = [req_by_id[r["id"]] for r in ifr]
    res = score(sub_reqs, [r["reply"] for r in ifr])["ifeval"]
    items = res.get("items") or res.get("rows")
    loose = np.array([it["loose"] for it in items], dtype=float) if items and "loose" in items[0] else None
    markers = {m: sum(m in r["reply"] for r in ifr) for m in ROLE_MARKERS}
    loops = int(sum(repeated_tail(r["reply"]) for r in ifr))
    empty = int(sum(len(r["reply"].strip()) == 0 for r in ifr))
    d = {"tasks": by_task, "ifeval_score": {k: v for k, v in res.items() if k not in ("items", "rows")},
         "ifeval_capped": int(capped.sum()), "ifeval_capped_with_loop": int(sum(
             repeated_tail(r["reply"]) for r, c in zip(ifr, capped) if c)),
         "ifeval_loops_any_length": loops, "ifeval_empty": empty, "role_markers_in_text": markers}
    if loose is not None:
        d["ifeval_loose_capped"] = float(loose[capped].mean()) if capped.any() else None
        d["ifeval_loose_uncapped"] = float(loose[~capped].mean())
    out[name] = d

# SFT targets: does every training example end with EOS as a trained label?
pool = pd.read_parquet("data/pools/main/pool.parquet")
last_is_eos = n_eos_trained = 0
n_multi = 0
for rec in pool.to_dict("records"):
    ids, labels = tokenize_record(rec, tok)
    last_is_eos += labels[-1] == EOS and ids[-1] == EOS
    n_eos_trained += sum(1 for y in labels[1:] if y == EOS)
    n_multi += sum(1 for m in rec["messages"] if m["role"] == "assistant") > 1
lens = np.array([len(tokenize_record(r, tok)[0]) for r in pool.to_dict("records")])
out["sft_targets"] = {"pool_examples": len(pool), "last_token_is_trained_eos": int(last_is_eos),
                      "trained_eos_labels_total": int(n_eos_trained),
                      "multi_turn_examples": int(n_multi), "max_len_tokens": int(lens.max()),
                      "over_1024": int((lens > 1024).sum()), "eos_id": EOS}
with open("results/exp1a/ifeval_eos_check.json", "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
