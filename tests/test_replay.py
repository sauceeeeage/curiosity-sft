"""Exp 2 order replay: reordering keeps the examples and step sizes; the selector serves
steps, learning rates and progress from the source run; resume; source loading."""

import json
import os

import numpy as np
import pytest

from curiosity.selectors.registry import make_selector
from curiosity.selectors.replay import ORDERS, load_source, reorder

STEPS = [["a", "b", "c"], ["d", "e", "f"], ["g", "h"]]
DIFF = {k: v for k, v in zip("abcdefgh", [5, 1, 7, 3, 2, 8, 6, 4])}


@pytest.mark.parametrize("order", ORDERS)
def test_reorder_keeps_examples_and_step_sizes(order):
    out = reorder(STEPS, order, np.random.default_rng(0), DIFF)
    assert [len(s) for s in out] == [3, 3, 2]
    assert sorted(i for s in out for i in s) == list("abcdefgh")


def test_reorder_orders():
    rng = np.random.default_rng(0)
    assert reorder(STEPS, "original", rng) == STEPS
    assert reorder(STEPS, "reversed", rng) == [["h", "g", "f"], ["e", "d", "c"], ["b", "a"]]
    assert reorder(STEPS, "easy-to-hard", rng, DIFF) == [["b", "e", "d"], ["h", "a", "g"], ["c", "f"]]
    a = reorder(STEPS, "shuffled", np.random.default_rng(1))
    assert a == reorder(STEPS, "shuffled", np.random.default_rng(1))
    assert a != STEPS


class _Pool:
    ids = list("abcdefgh")
    clusters = np.zeros(8, int)


def _source(lrs=(1e-4, 4e-4, 2e-4), progress=(0.3, 0.6, 0.99)):
    return {"dir": "src", "steps": STEPS, "lr": list(lrs), "progress": list(progress)}


def _make(method, lr_mode="source", seed=0, warmup=0.03):
    sel = make_selector(method, {"selection": {"tau": 0.5, "epsilon": 0.1},
                                 "replay": {"lr": lr_mode}, "optim": {"warmup_frac": warmup}})
    sel.init(_Pool(), np.random.default_rng(seed))
    sel.prepare({"replay_source": _source(), "pool_loss": np.array([DIFF[i] for i in _Pool.ids])})
    return sel


def test_replay_serves_source_steps_lr_and_progress():
    sel = _make("order-original")
    assert not sel.uses_rounds
    assert [sel.select(64) for _ in range(4)] == [[0, 1, 2], [3, 4, 5], [6, 7], []]
    assert [sel.lr_at_step(k) for k in range(3)] == [1e-4, 4e-4, 2e-4]
    assert [sel.progress_after(k) for k in range(4)] == [0.0, 0.3, 0.6, 0.99]


def test_constant_lr_arm_warms_up_then_holds_the_mean_source_lr():
    from curiosity.train.loop import lr_at

    c = np.mean([1e-4, 4e-4, 2e-4])
    sel = _make("order-shuffled", lr_mode="constant")  # 3% warmup: only step 0 (progress 0)
    assert np.allclose([sel.lr_at_step(k) for k in range(3)], [lr_at(0.0, c, 0.03, 0.1), c, c])
    sel = _make("order-shuffled", lr_mode="constant", warmup=0.5)  # steps 0-1 start below 50%
    want = [lr_at(f, c, 0.5, 0.1) for f in (0.0, 0.3)] + [c]
    assert np.allclose([sel.lr_at_step(k) for k in range(3)], want) and want[1] == c * 0.3 / 0.5


def test_easy_to_hard_by_base_loss_and_resume():
    a = _make("order-easy-to-hard")
    assert a.select(64) == [_Pool.ids.index(i) for i in "bed"]
    st = a.state_dict()
    b = _make("order-easy-to-hard")
    b.load_state_dict(st)
    assert a.select(64) == b.select(64)


def test_load_source_reads_steps_lr_and_progress(tmp_path):
    with open(tmp_path / "selection.jsonl", "w") as f:
        for k, s in enumerate(STEPS):
            f.write(json.dumps({"step": k, "ids": s, "clusters": [0] * len(s)}) + "\n")
    with open(tmp_path / "metrics.jsonl", "w") as f:
        f.write(json.dumps({"event": "resumed", "step": 1}) + "\n")  # non-step lines are skipped
        for k, (lr, p) in enumerate(zip([1e-4, 4e-4, 2e-4], [0.3, 0.6, 0.99])):
            f.write(json.dumps({"step": k, "loss": 1.0, "lr": lr, "progress": p}) + "\n")
    src = load_source(str(tmp_path))
    assert src["steps"] == STEPS and src["lr"] == [1e-4, 4e-4, 2e-4] and src["progress"][-1] == 0.99


@pytest.mark.skipif(not os.path.isdir("configs/exp2"), reason="no exp2 configs")
def test_exp2_configs_share_exp1a_settings():
    import yaml

    base = yaml.safe_load(open("configs/exp1a/wc-count.yaml"))
    for name in os.listdir("configs/exp2"):
        c = yaml.safe_load(open(os.path.join("configs/exp2", name)))
        assert c["optim"] == base["optim"] and c["eval"] == base["eval"]
        assert c["budget"]["mode"] == "replay" and c["replay"]["source_method"] == "wc-count"
