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
    out = reorder(STEPS, order, np.random.default_rng(0), DIFF, planted={"c", "f"})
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


def test_clean_sorted_orders_sort_the_real_examples_and_scatter_the_planted_ones():
    # decision 32.2: c and f are planted (and the two hardest); the rest is sorted
    for order, real in [("easy-to-hard-clean", list("bedhag")), ("hard-to-easy-clean", list("gahdeb"))]:
        flat = [i for s in reorder(STEPS, order, np.random.default_rng(3), DIFF, {"c", "f"}) for i in s]
        assert [i for i in flat if i not in "cf"] == real
        again = [i for s in reorder(STEPS, order, np.random.default_rng(3), DIFF, {"c", "f"}) for i in s]
        assert flat == again  # seeded
    # with many examples, the planted ones land all over the run, not at one end
    n, k = 2000, 100
    steps = [[f"x{j}" for j in range(i, i + 50)] for i in range(0, n, 50)]
    diff = {f"x{j}": float(j) for j in range(n)}
    planted = {f"x{j}" for j in range(n - k, n)}  # the hardest examples
    for order in ("easy-to-hard-clean", "hard-to-easy-clean"):
        flat = [i for s in reorder(steps, order, np.random.default_rng(0), diff, planted) for i in s]
        pos = np.array([p for p, i in enumerate(flat) if i in planted]) / n
        assert 0.4 < pos.mean() < 0.6 and pos.min() < 0.1 and pos.max() > 0.9
        real = [diff[i] for i in flat if i not in planted]
        assert real == sorted(real, reverse=order.startswith("hard"))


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


def test_clean_order_selector_uses_the_planted_clusters():
    class P(_Pool):
        clusters = np.array([0, 0, 9, 0, 0, 9, 0, 0])  # c and f in a planted cluster
    sel = make_selector("order-easy-to-hard-clean", {"selection": {"tau": 0.5, "epsilon": 0.1},
                                                     "replay": {"lr": "source"}, "optim": {"warmup_frac": 0.03}})
    sel.init(P(), np.random.default_rng(3))
    sel.prepare({"replay_source": _source(), "pool_loss": np.array([DIFF[i] for i in _Pool.ids]),
                 "planted_clusters": [9]})
    flat = [P.ids[k] for s in sel.steps for k in s]
    assert flat == [i for s in reorder(STEPS, "easy-to-hard-clean", np.random.default_rng(3), DIFF, {"c", "f"})
                    for i in s]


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


# ---------- real runs (CPU): the M6 orders are unchanged; the new orders on WC-Count's data ----------
def _real_ctx(seed):
    import glob

    import pandas as pd

    from curiosity.selectors.replay import find_source_run

    path = sorted(glob.glob("cache/one_time/pool_loss_base__allenai__OLMo-2-0425-1B__*.json"),
                  key=os.path.getsize)[-1]  # the main pool's
    with open(path) as f:
        hit = json.load(f)
    pool = pd.read_parquet("data/pools/main/pool.parquet", columns=["id", "cluster"])
    cl = dict(zip(pool["id"], pool["cluster"]))

    class P:
        ids = hit["ids"]
        clusters = np.array([cl[i] for i in hit["ids"]])

    man = json.load(open("data/pools/main/manifest.json"))["cluster_ids"]
    ctx = {"replay_source": load_source(find_source_run("runs", "exp1a", "wc-count", seed)),
           "pool_loss": np.array(hit["sums"]) / np.maximum(np.array(hit["counts"]), 1),
           "planted_clusters": [man["noise"], man["repeat"]]}
    return P, ctx


def _steps(method, seed, lr="source"):
    P, ctx = _real_ctx(seed)
    sel = make_selector(method, {"selection": {"tau": 0.5, "epsilon": 0.1}, "replay": {"lr": lr},
                                 "optim": {"warmup_frac": 0.03}})
    sel.init(P(), np.random.default_rng(seed))
    sel.prepare(ctx)
    return [[P.ids[k] for k in s] for s in sel.steps], P, ctx


real = pytest.mark.skipif(not os.path.exists("data/pools/main/pool.parquet")
                          or not any(d.endswith("_exp2_order-shuffled_s2") for d in os.listdir("runs")),
                          reason="needs the main pool and the M6 runs")


@real
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_m6_orders_still_give_the_m6_runs_selections(seed):
    import glob

    for method in ("order-original", "order-shuffled", "order-reversed", "order-easy-to-hard"):
        run = sorted(glob.glob(f"runs/*_exp2_{method}_s{seed}"))[-1]
        with open(os.path.join(run, "selection.jsonl")) as f:
            logged = [json.loads(line)["ids"] for line in f]
        assert _steps(method, seed)[0] == logged, method


@real
def test_clean_orders_on_wc_counts_data():
    for seed in (0, 1, 2):
        for method in ("order-easy-to-hard-clean", "order-hard-to-easy-clean"):
            steps, P, ctx = _steps(method, seed)
            src = ctx["replay_source"]["steps"]
            assert [len(s) for s in steps] == [len(s) for s in src]
            flat = [i for s in steps for i in s]
            assert sorted(flat) == sorted(i for s in src for i in s)
            idx = {i: k for k, i in enumerate(P.ids)}
            planted = np.array([P.clusters[idx[i]] in ctx["planted_clusters"] for i in flat])
            loss = np.array([ctx["pool_loss"][idx[i]] for i in flat])
            real_loss = loss[~planted]
            assert np.all(np.diff(real_loss) >= 0) if "easy-to-hard" in method else np.all(np.diff(real_loss) <= 0)
            pos = np.flatnonzero(planted) / len(flat)
            assert 200 < planted.sum() < 400 and 0.4 < pos.mean() < 0.6  # spread, not bunched at one end
    # the constant-LR arm of the clean order: the same examples and order as the source-LR one
    assert _steps("order-easy-to-hard-clean", 0, "constant")[0] == _steps("order-easy-to-hard-clean", 0)[0]
