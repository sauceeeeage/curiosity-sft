"""End-of-run generation evals (greedy): GSM8K-style math and KodCode-style code."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from curiosity.data.kodcode import test_file
from curiosity.eval.generate import generate_greedy
from curiosity.eval.math_checker import extract_answer, is_equiv
from curiosity.eval.sandbox import extract_code, run_tests


def eval_math(model, tok, questions: list[str], answers: list[str], max_new_tokens: int,
              batch_size: int) -> dict:
    convs = [[{"role": "user", "content": q}] for q in questions]
    replies, stats = generate_greedy(model, tok, convs, max_new_tokens, batch_size)
    preds = [extract_answer(r) for r in replies]
    correct = [is_equiv(p, a) for (p, _), a in zip(preds, answers)]
    return {"accuracy": float(np.mean(correct)), "n": len(correct),
            "extraction": pd.Series([m for _, m in preds]).value_counts().to_dict(),
            "generation": stats, "items": [{"pred": p, "ref": a, "correct": c}
                                           for (p, _), a, c in zip(preds, answers, correct)]}


def eval_code(model, tok, problems: pd.DataFrame, max_new_tokens: int, batch_size: int,
              timeout_s: float = 10.0) -> dict:
    convs = [[dict(m) for m in msgs][:1] for msgs in problems["messages"]]
    replies, stats = generate_greedy(model, tok, convs, max_new_tokens, batch_size)
    codes = [extract_code(r) for r in replies]
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda a: run_tests(a[0], test_file(a[1]), timeout_s=timeout_s),
                          zip(codes, problems["test"])))
    status = pd.Series([r.status for r in res]).value_counts().to_dict()
    return {"pass_rate": float(np.mean([r.passed for r in res])), "n": len(res),
            "status": status, "generation": stats,
            "items": [{"id": i, "passed": r.passed, "status": r.status}
                      for i, r in zip(problems["id"], res)]}
