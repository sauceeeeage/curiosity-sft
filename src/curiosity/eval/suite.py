"""Generation evaluation suite (PLAN §10): which prompts each task uses, and how replies
are scored. All decoding is greedy.

Tiers:
- every_run: GSM8K test (1,319), generated math (500), IFEval (541), held-out KodCode (200).
- every_run_subset: the HF fallback, fixed subsets of the same tasks (GSM8K 500, generated
  math 300, IFEval 300, KodCode 100), identical for all runs.
- finalists: MATH-500, HumanEval+, MBPP+.
- vllm_check: 200 GSM8K test problems (vLLM vs HF agreement check).

Prompts:
- GSM8K and generated math use OLMES's `gsm8k::tulu` format: 8 worked examples as chat
  turns ("Question: …" / "Answer: …"), the question as the last user turn, and the reply
  pre-filled with "Answer:". Generation stops at "Question:". The prediction is the last
  number in the reply (OLMES's rule), compared numerically with the reference.
- IFEval: the prompt as one user turn; scored with lm-eval's IFEval checker (prompt-level
  loose accuracy is primary, as in OLMES's `ifeval::tulu`; strict is also reported).
- KodCode: our prompt format (question + required signature), tests run in our sandbox.
- MATH-500: the problem plus "put your final answer in \\boxed{}"; our math checker.
- HumanEval+ / MBPP+: EvalPlus's own test suites (from their HF datasets), run in our
  sandbox rather than with the evalplus package, because model code may only run there.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from curiosity.data import benchmarks
from curiosity.data.genmath import generate as generate_genmath
from curiosity.data.kodcode import test_file
from curiosity.eval.fewshot import GSM8K_8SHOT
from curiosity.eval.math_checker import extract_answer, is_equiv
from curiosity.eval.sandbox import extract_code, run_tests

# tier -> {task: number of items (None = all)}; subsets are fixed (seeded) and identical
# for every run.
TIERS = {
    "every_run": {"gsm8k_test": None, "genmath": None, "ifeval": None, "kodcode_heldout": None},
    "every_run_subset": {"gsm8k_test": 500, "genmath": 300, "ifeval": 300, "kodcode_heldout": 100},
    "finalists": {"math500": None, "humanevalplus": None, "mbppplus": None},
    "vllm_check": {"gsm8k_test": 200},
    "vllm_check_full": {"gsm8k_test": None},  # extra evidence for the vLLM check (M2)
    "dev": {"gsm8k_dev": None},  # tuning runs: 500 GSM8K *train* problems (PLAN §2.4)
    "smoke": {"gsm8k_test": 8, "genmath": 4, "ifeval": 4, "kodcode_heldout": 4, "math500": 2,
              "humanevalplus": 2, "mbppplus": 2},
}
MAX_TOKENS = {"gsm8k_test": 512, "gsm8k_dev": 512, "genmath": 512, "ifeval": 1024,
              "kodcode_heldout": 768, "math500": 1024, "humanevalplus": 768, "mbppplus": 768}


# EvalPlus test suites are module-level scripts that call the function by name; we run
# the script with the solution's names in scope, inside the sandbox.
EVALPLUS_TEST = """import runpy
import solution


def test_evalplus():
    g = {k: v for k, v in vars(solution).items() if not k.startswith("__")}
    runpy.run_path("evalplus_body.py", init_globals=g)
"""
EVALPLUS_TIMEOUT_S = 30.0
# Canonical solutions of these fail in our harness (EvalPlus special-cases them), so they
# are left out of HumanEval+ / MBPP+ scores (M2 report).
EVALPLUS_EXCLUDE = {"humanevalplus:HumanEval/32", "mbppplus:590"}


def evalplus_prompt_and_body(task: str, r) -> tuple[str, str]:
    if task == "humanevalplus":
        q = ("Complete the following Python function. Write the complete function in a single "
             "Python code block.\n\n```python\n" + r.prompt.strip() + "\n```")
        body = r.test + f"\n\ncheck({r.entry_point})\n"
    else:
        q = (r.prompt.strip() + "\nYour code should pass this test:\n" + r.test_list[0]
             + "\nWrite your solution in a single Python code block.")
        body = "\n".join(list(r.test_imports)) + "\n" + r.test
    return q, body


def gsm8k_messages(question: str) -> list[dict]:
    """OLMES gsm8k::tulu: 8-shot chain of thought as a multi-turn chat."""
    msgs = []
    for ex in GSM8K_8SHOT:
        msgs.append({"role": "user", "content": "Question: " + ex["question"]})
        msgs.append({"role": "assistant", "content": "Answer: " + ex["answer"].strip()})
    msgs.append({"role": "user", "content": "Question: " + question})
    return msgs


def _subset(df: pd.DataFrame, n: int | None, seed: int = 0) -> pd.DataFrame:
    if n is None or n >= len(df):
        return df.reset_index(drop=True)
    idx = np.sort(np.random.default_rng(seed).permutation(len(df))[:n])
    return df.iloc[idx].reset_index(drop=True)


def build_requests(tier: str, pool_dir: str) -> list[dict]:
    """One dict per prompt: task, id, messages, assistant_prefix, max_tokens, stop, meta."""
    out = []

    def n_for(task):
        return TIERS[tier][task]

    for task in TIERS[tier]:
        if task == "gsm8k_dev":
            df = _subset(pd.read_parquet(f"{pool_dir}/gsm8k_dev.parquet"), n_for(task))
            for r in df.itertuples():
                out.append(dict(task=task, id=r.id, messages=gsm8k_messages(r.question),
                                assistant_prefix="Answer:", stop=["Question:"],
                                meta={"answer": r.answer_final}))
        elif task == "gsm8k_test":
            df = _subset(benchmarks.gsm8k_test(), n_for(task))
            for r in df.itertuples():
                out.append(dict(task=task, id=r.id, messages=gsm8k_messages(r.prompt),
                                assistant_prefix="Answer:", stop=["Question:"],
                                meta={"answer": r.answer}))
        elif task == "genmath":
            df = _subset(pd.DataFrame(generate_genmath(500, 0)), n_for(task))
            for r in df.itertuples():
                out.append(dict(task=task, id=r.id, messages=gsm8k_messages(r.question),
                                assistant_prefix="Answer:", stop=["Question:"],
                                meta={"answer": r.answer}))
        elif task == "ifeval":
            df = _subset(benchmarks.ifeval(), n_for(task))
            for r in df.itertuples():
                out.append(dict(task=task, id=r.id,
                                messages=[{"role": "user", "content": r.prompt}],
                                assistant_prefix="", stop=[],
                                meta={"prompt": r.prompt, "key": int(r.id.split(":")[1]),
                                      "instruction_id_list": list(r.instruction_id_list),
                                      "kwargs": list(r.kwargs)}))
        elif task == "kodcode_heldout":
            df = _subset(pd.read_parquet(f"{pool_dir}/kodcode_heldout.parquet"), n_for(task))
            for r in df.itertuples():
                out.append(dict(task=task, id=r.id, messages=[dict(m) for m in r.messages][:1],
                                assistant_prefix="", stop=[], meta={"test": test_file(r.test)}))
        elif task == "math500":
            df = _subset(benchmarks.math500(), n_for(task))
            for r in df.itertuples():
                q = r.prompt.strip() + "\n\nPut your final answer within \\boxed{}."
                out.append(dict(task=task, id=r.id, messages=[{"role": "user", "content": q}],
                                assistant_prefix="", stop=[], meta={"answer": r.answer}))
        elif task in ("humanevalplus", "mbppplus"):
            raw = benchmarks._raw_evalplus(task)
            raw = raw[~(task + ":" + raw["task_id"].astype(str)).isin(EVALPLUS_EXCLUDE)]
            for r in _subset(raw, n_for(task)).itertuples():
                q, body = evalplus_prompt_and_body(task, r)
                out.append(dict(task=task, id=f"{task}:{r.task_id}",
                                messages=[{"role": "user", "content": q}], assistant_prefix="",
                                stop=[], meta={"test": EVALPLUS_TEST,
                                               "extra_files": {"evalplus_body.py": body}}))
    for r in out:
        r["max_tokens"] = MAX_TOKENS[r["task"]]
    return out


def last_number(text: str) -> str | None:
    """OLMES's GSM8K prediction: the last number in the reply (thousands commas removed)."""
    import re

    t = re.sub(r"(\d),(\d)", r"\1\2", text)
    nums = re.findall(r"[-+]?\d*\.\d+|\d+", t)
    return nums[-1] if nums else None


def _score_ifeval(reqs, replies):
    from lm_eval.tasks.ifeval import utils as ifu

    rows = []
    for r, rep in zip(reqs, replies):
        doc = {"key": r["meta"]["key"], "prompt": r["meta"]["prompt"],
               "instruction_id_list": r["meta"]["instruction_id_list"],
               "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in r["meta"]["kwargs"]]}
        rows.append(ifu.process_results(doc, [rep]))
    return rows


def score(reqs: list[dict], replies: list[str]) -> dict:
    """Per-task scores and per-item results."""
    by_task: dict[str, list[int]] = {}
    for i, r in enumerate(reqs):
        by_task.setdefault(r["task"], []).append(i)
    out = {}
    for task, idx in by_task.items():
        R = [reqs[i] for i in idx]
        Y = [replies[i] for i in idx]
        if task in ("gsm8k_test", "gsm8k_dev", "genmath"):
            preds = [last_number(y) for y in Y]
            ok = [is_equiv(p, r["meta"]["answer"]) for p, r in zip(preds, R)]
            out[task] = {"score": float(np.mean(ok)), "n": len(ok), "metric": "exact_match",
                         "items": [{"id": r["id"], "pred": p, "correct": c} for r, p, c in zip(R, preds, ok)]}
        elif task == "math500":
            preds = [extract_answer(y)[0] for y in Y]
            ok = [is_equiv(p, r["meta"]["answer"]) for p, r in zip(preds, R)]
            out[task] = {"score": float(np.mean(ok)), "n": len(ok), "metric": "accuracy",
                         "items": [{"id": r["id"], "pred": p, "correct": c} for r, p, c in zip(R, preds, ok)]}
        elif task == "ifeval":
            rows = _score_ifeval(R, Y)
            loose = [x["prompt_level_loose_acc"] for x in rows]
            out[task] = {"score": float(np.mean(loose)), "n": len(rows),
                         "metric": "prompt_level_loose_acc",
                         "prompt_level_strict_acc": float(np.mean([x["prompt_level_strict_acc"] for x in rows])),
                         "inst_level_loose_acc": float(np.mean([v for x in rows for v in x["inst_level_loose_acc"]])),
                         "inst_level_strict_acc": float(np.mean([v for x in rows for v in x["inst_level_strict_acc"]])),
                         "items": [{"id": r["id"], "loose": x["prompt_level_loose_acc"]} for r, x in zip(R, rows)]}
        else:  # code: kodcode_heldout, humanevalplus, mbppplus
            codes = [extract_code(y) for y in Y]
            tmo = EVALPLUS_TIMEOUT_S if task != "kodcode_heldout" else 10.0
            with ThreadPoolExecutor(max_workers=16) as ex:
                res = list(ex.map(lambda a: run_tests(a[0], a[1]["test"], timeout_s=tmo,
                                                      extra_files=a[1].get("extra_files")),
                                  zip(codes, [r["meta"] for r in R])))
            out[task] = {"score": float(np.mean([x.passed for x in res])), "n": len(res),
                         "metric": "pass@1",
                         "status": pd.Series([x.status for x in res]).value_counts().to_dict(),
                         "items": [{"id": r["id"], "passed": x.passed, "status": x.status} for r, x in zip(R, res)]}
    return out
