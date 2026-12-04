"""Exp 3 teachers on the CPU: T-EXCESS's formula, T-LEARN's ridge teacher and probe choice,
the judge's reply validation, and T-LLM / T-LLM-BLIND with a fake judge (no model)."""

import math

import numpy as np
import pandas as pd
import pytest

from curiosity.selectors.judge import parse_picks
from curiosity.selectors.registry import make_selector
from curiosity.selectors.teachers_learn import ridge_fit
from curiosity.selectors.teachers_llm import build_prompt, sample_prompts

N = 10
TEACHER = {"target": "wc-count", "probe_frac": 0.25, "random_frac": 0.10, "k": 3, "shortlist": 6,
           "excess_model": "x", "excess_precision": "4bit", "judge_model": "j", "judge_precision": "4bit"}


class _Pool:
    def __init__(self, n=N, per=30):
        self.clusters = np.repeat(np.arange(n), per)


def _cfg():
    return {"selection": {"tau": 0.5, "epsilon": 0.1, "wc_count_variant": "wc_count_x1_A"},
            "teacher": TEACHER}


def _stats(loss, wc=None):
    return {"probe_loss": dict(enumerate(loss)), "wc": wc}


# ---------- T-EXCESS ----------
def test_t_excess_scores_removable_loss():
    sel = make_selector("t-excess", _cfg())
    sel.init(_Pool(), np.random.default_rng(0))
    sel.prepare({"teacher_loss": {c: 0.5 for c in range(N)}})
    l0 = np.linspace(1.0, 0.2, N)
    sel.score_round(0, _stats(l0))
    out = sel.score_round(1, _stats(l0))
    assert np.allclose(out["raw"], np.maximum(0, l0 - 0.5))


# ---------- T-LEARN ----------
def test_ridge_recovers_a_linear_function():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 4.0
    predict, flops = ridge_fit(X, y, alpha=1e-6)
    assert np.allclose(predict(X), y, atol=1e-4) and flops > 0


def _tlearn():
    sel = make_selector("t-learn", _cfg())
    sel.init(_Pool(), np.random.default_rng(0))
    sel.prepare({"cluster_pca": np.eye(N, 32)})
    assert sel.needs_wc and sel.uses_rounds
    sel.score_round(0, _stats(np.ones(N)))
    return sel


def _wc(scores, clusters):
    return {c: {"wc_count_x1_A": float(scores[c])} for c in clusters}


def test_t_learn_probes_all_in_round_1_then_a_subset():
    sel = _tlearn()
    true = np.linspace(0.1, 1.0, N)
    assert sel.clusters_to_probe(1) is None
    out = sel.score_round(1, _stats(np.ones(N), _wc(true, range(N))))
    assert np.allclose(out["raw"], true)
    sel.select(32)
    sub = sel.clusters_to_probe(2)
    n_all, n_rand = math.ceil(0.25 * N), math.ceil(0.10 * N)  # 25% in total, 10% of it random
    n_top = n_all - n_rand
    assert len(sub) == n_all
    pred = sel.pred[2]
    top = list(np.argsort(-pred, kind="stable")[:n_top])
    assert set(top) <= set(sub)
    out = sel.score_round(2, _stats(np.ones(N), _wc(true, sub)))
    unprobed = [c for c in range(N) if c not in sub]
    assert np.allclose(out["raw"][sub], true[sub])
    assert np.allclose(out["raw"][unprobed], pred[unprobed])
    assert out["log"]["probed"] == sub
    cost = sel.pop_costs()
    assert cost["teacher"][0] > 0 and sel.pop_costs() == {}


def test_t_learn_resume_reproduces_probe_choice_and_sampling():
    a = _tlearn()
    true = np.linspace(0.1, 1.0, N)
    a.clusters_to_probe(1)
    a.score_round(1, _stats(np.ones(N), _wc(true, range(N))))
    a.select(16)
    st = a.state_dict()
    b = _tlearn()
    b.load_state_dict(st)
    for s in (a, b):
        s.progress = 0.3
    assert a.clusters_to_probe(2) == b.clusters_to_probe(2)
    assert a.select(20) == b.select(20)


# ---------- judge reply validation ----------
@pytest.mark.parametrize("text,ok", [
    ('{"topics": [1, 4, 7]}', True),
    ('Sure! {"topics": [7, 1, 4]} hope this helps', True),
    ("no json here", False),
    ('{"topics": [1, 4]}', False),            # too few
    ('{"topics": [1, 1, 4]}', False),         # duplicate
    ('{"topics": [1, 4, 99]}', False),        # not in the list
    ('{"topics": [true, 4, 7]}', False),      # not integers
    ('{"clusters": [1, 4, 7]}', False),       # wrong key
    ('{"topics": [1, 4, 7}', False),          # broken JSON
])
def test_parse_picks(text, ok):
    picks, err = parse_picks(text, [1, 4, 7, 9], 3)
    assert (picks is not None) == ok and (err == "") == ok


# ---------- T-LLM / T-LLM-BLIND with a fake judge ----------
class FakeJudge:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def ask(self, prompt, shortlist, k):
        self.prompts.append(prompt)
        rep = self.replies.pop(0)
        if rep == "fail":
            return {"picks": None, "attempts": [{"reply": "x", "error": "no JSON object found"}] * 3}
        picks = shortlist[:k] if rep == "first" else rep
        return {"picks": picks, "attempts": [{"reply": str(picks), "error": ""}]}

    def pop_costs(self):
        return {"flops": 1.0, "tokens": 2, "gpu_s": 0.5, "load_s": 3.0}


def _tllm(method, replies):
    sel = make_selector(method, _cfg())
    sel.init(_Pool(), np.random.default_rng(0))
    judge = FakeJudge(replies)
    sel.prepare({"judge": judge, "cluster_descriptions": {c: f"topic {c}" for c in range(N)}})
    return sel, judge


def test_t_llm_prompt_shortlist_and_sampling():
    sel, judge = _tllm("t-llm", ["first", "first"])
    sel.score_round(0, _stats(np.ones(N)))
    out = sel.score_round(1, _stats(np.full(N, 0.9)))
    short = out["log"]["shortlist"]
    assert len(short) == 6 and len(set(short)) == 6
    assert "loss 0.900; change -0.100" in judge.prompts[0]
    picks = out["log"]["picks"]
    assert out["p"][picks].min() > out["p"][[c for c in range(N) if c not in picks]].max()
    assert np.isclose(out["p"].sum(), 1.0) and (out["p"] >= 0.1 / N - 1e-12).all()
    out2 = sel.score_round(2, _stats(np.full(N, 0.8)))
    assert out2["log"]["shortlist"][:3] == picks  # last round's picks lead the shortlist
    costs = sel.pop_costs()
    assert costs["teacher"] == (1.0, 2, 0.5) and costs["_judge_load_s"] == 3.0
    judge.pop_costs = lambda: {"flops": 0.0, "tokens": 0, "gpu_s": 0.0, "load_s": 0.0}
    assert sel.pop_costs() == {}  # rounds where the judge didn't run log nothing


def test_t_llm_blind_has_no_numbers_and_falls_back():
    sel, judge = _tllm("t-llm-blind", ["fail"])
    assert not sel.uses_rounds
    sel.score_round(0, _stats(np.ones(N)))
    out = sel.score_round(1, _stats(np.full(N, 0.9)))
    assert "loss" not in judge.prompts[0].split("id ")[1]
    assert out["log"]["fallback"] and out["log"]["picks"] == out["log"]["shortlist"]
    short = out["log"]["shortlist"]
    assert np.allclose(out["p"][short], out["p"][short][0])  # uniform over the shortlist


def test_t_llm_resume_reproduces_shortlists():
    a, _ = _tllm("t-llm", ["first"] * 3)
    a.score_round(0, _stats(np.ones(N)))
    a.score_round(1, _stats(np.full(N, 0.9)))
    a.select(16)
    b, _ = _tllm("t-llm", ["first"] * 3)
    b.load_state_dict(a.state_dict())
    oa = a.score_round(2, _stats(np.full(N, 0.8)))
    ob = b.score_round(2, _stats(np.full(N, 0.8)))
    assert oa["log"]["shortlist"] == ob["log"]["shortlist"] and np.allclose(oa["p"], ob["p"])


def test_t_llm_shuffled_same_shortlist_in_random_order():
    """The ablation (decision 33.4) shows exactly T-LLM's shortlist (the same recent picks and
    random fill), but shuffled: the previous picks are no longer guaranteed to come first."""
    n_lead = 0
    for seed in range(20):
        outs = {}
        for m in ("t-llm", "t-llm-shuffled"):
            sel = make_selector(m, _cfg())
            sel.init(_Pool(), np.random.default_rng(seed))
            sel.prepare({"judge": FakeJudge(["first"] * 3),
                         "cluster_descriptions": {c: f"topic {c}" for c in range(N)}})
            sel.score_round(0, _stats(np.ones(N)))
            sel.picks[1] = [0, 1, 2]  # the same previous picks for both
            active = sel.sampler.active()
            outs[m] = sel.shortlist(2, active)
        a, b = outs["t-llm"], outs["t-llm-shuffled"]
        assert a[:3] == [0, 1, 2]  # T-LLM: previous picks first (unchanged)
        assert sorted(a) == sorted(b) and len(b) == len(set(b))  # same clusters, a permutation
        n_lead += b[:3] == [0, 1, 2]
    assert n_lead < 5  # shuffled: rarely in front by chance


def test_t_llm_shuffled_uses_numbers_and_the_judge():
    sel, judge = _tllm("t-llm-shuffled", ["first", "first"])
    assert sel.uses_rounds and not sel.blind
    sel.score_round(0, _stats(np.ones(N)))
    out = sel.score_round(1, _stats(np.full(N, 0.9)))
    assert "loss 0.900; change -0.100" in judge.prompts[0]
    assert out["log"]["picks"] == out["log"]["shortlist"][:3]


def test_build_prompt_lists_every_candidate():
    p = build_prompt([3, 5], {3: "algebra", 5: "poems"}, 2, {3: 1.0, 5: 2.0}, {3: None, 5: -0.25})
    assert "id 3: algebra; loss 1.000; change n/a" in p and "id 5: poems; loss 2.000; change -0.250" in p
    assert "exactly 2 different topic ids" in p


def test_sample_prompts_are_distinct_and_fixed():
    msgs = lambda t: [{"role": "user", "content": t}, {"role": "assistant", "content": "a"}]  # noqa: E731
    df = pd.DataFrame({"cluster": [0] * 6 + [1] * 8,
                       "messages": [msgs(f"q{i}") for i in range(6)] + [msgs("rep")] * 4 + [msgs("rep2")] * 4})
    a, b = sample_prompts(df), sample_prompts(df)
    assert a == b and len(a[0]) == 5 and sorted(a[1]) == ["rep", "rep2"]
