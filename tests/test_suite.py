import os

import pytest

from curiosity.eval.suite import TIERS, build_requests, gsm8k_messages, last_number, score

POOL = "data/pools/mvp"
needs_pool = pytest.mark.skipif(not os.path.exists(f"{POOL}/kodcode_heldout.parquet"),
                                reason="MVP pool not built")


def test_gsm8k_prompt_format_matches_olmes_tulu():
    m = gsm8k_messages("What is 2+2?")
    assert len(m) == 17  # 8 shots x (user, assistant) + the question
    assert m[0]["role"] == "user" and m[0]["content"].startswith("Question: There are 15 trees")
    assert m[1]["content"].startswith("Answer: There are 15 trees originally")
    assert m[1]["content"].endswith("So the answer is 6.")
    assert m[-1] == {"role": "user", "content": "Question: What is 2+2?"}


def test_last_number_like_olmes():
    assert last_number("so 1,234 apples. So the answer is 1,250.") == "1250"
    assert last_number("no digits") is None
    assert last_number("It is -3.5 degrees") == "-3.5"


@needs_pool
def test_tier_sizes_and_exclusions():
    every = build_requests("every_run", POOL)
    counts = {t: sum(r["task"] == t for r in every) for t in TIERS["every_run"]}
    assert counts == {"gsm8k_test": 1319, "genmath": 500, "ifeval": 541, "kodcode_heldout": 200}
    sub = build_requests("every_run_subset", POOL)
    assert sum(r["task"] == "gsm8k_test" for r in sub) == 500
    assert {r["id"] for r in sub} <= {r["id"] for r in every}  # fixed subset of the full sets
    assert build_requests("every_run_subset", POOL) == sub  # identical for every run
    fin = build_requests("finalists", POOL)
    assert sum(r["task"] == "humanevalplus" for r in fin) == 163
    assert sum(r["task"] == "mbppplus" for r in fin) == 377
    assert all(r["assistant_prefix"] == "Answer:" for r in every if r["task"] == "gsm8k_test")


@needs_pool
def test_scoring_known_right_and_wrong():
    reqs = build_requests("smoke", POOL)
    replies = []
    for r in reqs:
        if r["task"] in ("gsm8k_test", "genmath"):
            replies.append(f" The total is 3. So the answer is {r['meta']['answer']}.")
        elif r["task"] == "math500":
            replies.append(f"So \\boxed{{{r['meta']['answer']}}}.")
        else:
            replies.append("I don't know.")
    res = score(reqs, replies)
    assert res["gsm8k_test"]["score"] == 1.0 and res["genmath"]["score"] == 1.0
    assert res["math500"]["score"] == 1.0
    assert res["kodcode_heldout"]["score"] == 0.0 and res["humanevalplus"]["score"] == 0.0
    assert 0.0 <= res["ifeval"]["score"] <= 1.0
    wrong = score(reqs, ["So the answer is 999999." for _ in reqs])
    assert wrong["gsm8k_test"]["score"] == 0.0
