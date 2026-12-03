"""KodCode learnability check (PLAN §2.1): AI2-SFT, greedy, on 200 easy and 200
medium problems (after the KodCode filters), tests run in the sandbox.

Only problems whose reference solution passes its tests in our sandbox are used
(this drops broken or network-dependent tests). Replies cached from an earlier run
(cache/m0/learnability_<diff>.jsonl) are reused, so re-scoring needs no regeneration.

Decision rule: < 5% solved on medium -> easy only; < 5% on easy -> Tulu-only pool.
Writes results/m0/kodcode_learnability.json.
Usage: uv run python scripts/m0_learnability.py [--n 200] [--max-new-tokens 768]
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from curiosity.data.kodcode import annotate, load_kodcode, reference_passes, test_file, to_messages
from curiosity.eval.generate import generate_greedy
from curiosity.eval.sandbox import extract_code, run_tests

MODEL = "allenai/OLMo-2-0425-1B-SFT"


def load_cached(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {d["question_id"]: d["reply"] for d in map(json.loads, f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()
    os.makedirs("results/m0", exist_ok=True)
    os.makedirs("cache/m0", exist_ok=True)

    df = annotate(load_kodcode(["style", "subset", "question_id", "question", "solution", "test",
                                "test_info", "gpt_difficulty"]))
    df = df[df["keep_base"]]
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = None

    summary = {"model": MODEL, "n_per_difficulty": args.n, "max_new_tokens": args.max_new_tokens,
               "decoding": "greedy", "harness": "from solution import * + test; 10 s timeout"}
    pool = ThreadPoolExecutor(max_workers=16)
    for diff in ["easy", "medium"]:
        # pandas sample() is a permutation prefix, so a larger n extends the earlier sample
        cand = df[df["gpt_difficulty"] == diff].sample(n=int(args.n * 1.3), random_state=0)
        ok = list(pool.map(lambda a: reference_passes(a[0], a[1]),
                           zip(cand["solution"], cand["test"])))
        valid = cand[ok]
        s = valid.iloc[: args.n]
        n_checked = int(cand.index.get_loc(s.index[-1]) + 1)
        n_ref_fail = n_checked - len(s)

        cache_path = f"cache/m0/learnability_{diff}.jsonl"
        cached = load_cached(cache_path)
        todo = [i for i, q in enumerate(s["question_id"]) if q not in cached]
        gstats = None
        if todo:
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
                ).cuda().eval()
            convs = [to_messages(s.iloc[i]["question"], s.iloc[i]["signature"]) for i in todo]
            torch.cuda.reset_peak_memory_stats()
            new, gstats = generate_greedy(model, tok, convs, args.max_new_tokens, args.batch_size)
            gstats["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            for i, rep in zip(todo, new):
                cached[s.iloc[i]["question_id"]] = rep
        replies = [cached[q] for q in s["question_id"]]
        codes = [extract_code(r) for r in replies]
        res = list(pool.map(lambda a: run_tests(a[0], test_file(a[1])), zip(codes, s["test"])))
        rate = sum(r.passed for r in res) / len(res)
        status: dict[str, int] = {}
        for r in res:
            status[r.status] = status.get(r.status, 0) + 1
        summary[diff] = {"solve_rate": rate, "n": len(res), "status": status,
                         "reference_failed_and_skipped": n_ref_fail,
                         "newly_generated": len(todo), "generation": gstats,
                         "no_code_block": sum("```" not in r for r in replies)}
        with open(cache_path, "w") as f:
            for qid, subset, rep, r in zip(s["question_id"], s["subset"], replies, res):
                f.write(json.dumps({"question_id": qid, "subset": subset, "passed": r.passed,
                                    "status": r.status, "reply": rep}) + "\n")
        print(diff, json.dumps(summary[diff]), flush=True)

    easy, med = summary["easy"]["solve_rate"], summary["medium"]["solve_rate"]
    if easy < 0.05:
        decision = "Tulu-only pool (easy < 5%)"
    elif med < 0.05:
        decision = "easy only (medium < 5%)"
    else:
        decision = "easy + medium"
    summary["decision"] = decision
    with open("results/m0/kodcode_learnability.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("DECISION:", decision)


if __name__ == "__main__":
    main()
