"""Solve rates for Exp 1b (PLAN §4): s_c(r) = share of cluster c's solve probes that the
current model answers correctly.

Each solve probe is the user turn of a checkable hold-out example (data/solve_probes.py).
The model answers with greedy decoding in the chat template. A math reply is correct if
the answer extracted from it (\\boxed{}, "####", or the last number) matches the reference
answer (eval/math_checker.py); a code reply is correct if its first Python block passes
the problem's KodCode tests in the sandbox. Generation runs in-process with HF (the
learner is already on the GPU); the loop charges it to the `generation` category.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from curiosity.data.chat import prompt_ids
from curiosity.data.kodcode import test_file
from curiosity.eval.generate import generate_ids
from curiosity.eval.math_checker import check_response
from curiosity.eval.sandbox import extract_code, run_tests

MAX_NEW_TOKENS = {"math": 512, "code": 768}  # as the GSM8K and KodCode evals (eval/suite.py)
CODE_TIMEOUT_S = 10.0


@dataclass
class SolveSet:
    ids: list[str]
    clusters: np.ndarray
    kinds: list[str]  # "math" | "code"
    probe_idx: np.ndarray  # position within its cluster (fast-dev keeps the first few)
    prompts: list[list[int]]
    ref_answers: list[str | None]
    tests: list[str | None]

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, mask) -> "SolveSet":
        idx = np.nonzero(np.asarray(mask))[0]
        return SolveSet([self.ids[i] for i in idx], self.clusters[idx], [self.kinds[i] for i in idx],
                        self.probe_idx[idx], [self.prompts[i] for i in idx],
                        [self.ref_answers[i] for i in idx], [self.tests[i] for i in idx])

    def key(self) -> str:
        """Cache key for the one-time round-0 solve rates: a hash of the exact prompts, the
        references and the generation settings, so a changed set can't reuse old results."""
        h = hashlib.sha1()
        for i, p, k, a, t in zip(self.ids, self.prompts, self.kinds, self.ref_answers, self.tests):
            h.update(json.dumps([i, p, k, a, t]).encode())
        h.update(json.dumps({"max_new_tokens": MAX_NEW_TOKENS, "timeout": CODE_TIMEOUT_S}).encode())
        return h.hexdigest()[:16]


def load_solve_set(pool_dir: str, tok) -> SolveSet:
    df = pd.read_parquet(os.path.join(pool_dir, "solve_probes.parquet"))
    prompts = [prompt_ids([dict(m) for m in msgs], tok) for msgs in df["messages"]]
    return SolveSet(df["id"].tolist(), df["cluster"].to_numpy(), df["kind"].tolist(),
                    df["solve_idx"].to_numpy(), prompts, df["ref_answer"].tolist(), df["test"].tolist())


def check(kind: str, reply: str, ref_answer: str | None, test: str | None) -> bool:
    if kind == "math":
        return check_response(reply, ref_answer)
    return run_tests(extract_code(reply), test_file(test), timeout_s=CODE_TIMEOUT_S).passed


def generate_replies(model, tok, sset: SolveSet, batch_size: int = 48) -> tuple[list[str], dict]:
    """Greedy replies for every solve probe (GPU). Stats: token counts and seconds."""
    replies = [""] * len(sset)
    stats = {"n": 0, "prompt_tokens": 0, "generated_tokens": 0, "seconds": 0.0}
    model.eval()
    for kind, max_new in MAX_NEW_TOKENS.items():
        idx = [i for i, k in enumerate(sset.kinds) if k == kind]
        if not idx:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out, st = generate_ids(model, tok, [sset.prompts[i] for i in idx], max_new, batch_size)
        for i, y in zip(idx, out):
            replies[i] = y
        for k in ("n", "prompt_tokens", "generated_tokens", "seconds"):
            stats[k] += st[k]
    return replies, stats


def check_all(sset: SolveSet, replies: list[str]) -> np.ndarray:
    """Whether each reply is correct (CPU: math checker, or KodCode tests in the sandbox)."""
    with ThreadPoolExecutor(max_workers=16) as ex:
        passed = list(ex.map(lambda i: check(sset.kinds[i], replies[i], sset.ref_answers[i],
                                             sset.tests[i]), range(len(sset))))
    return np.array(passed, dtype=bool)


def rates_by_cluster(sset: SolveSet, passed: np.ndarray) -> dict[int, float]:
    return {int(c): float(passed[sset.clusters == c].mean()) for c in np.unique(sset.clusters)}
