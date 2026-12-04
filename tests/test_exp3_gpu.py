"""GPU smoke tests of the Exp 3 teachers in the training loop, with resume.

Opt-in (~10 min): RUN_GPU_TESTS=1 uv run pytest tests/test_exp3_gpu.py
Each test needs its one-time inputs and skips otherwise:
- T-EXCESS: scripts/one_time_teacher.py (7B teacher probe losses)
- T-LEARN: scripts/one_time_cluster_features.py (cluster_features.npz)
- T-LLM, T-LLM-BLIND: scripts/one_time_cluster_descriptions.py and the judge's weights
"""

import gc
import glob
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from curiosity.config import load_config  # noqa: E402

POOL = "data/pools/main"
NEEDS = {"t-excess": lambda: glob.glob("cache/one_time/probe_loss_teacher__*"),
         "t-learn": lambda: os.path.exists(f"{POOL}/cluster_features.npz"),
         "t-llm": lambda: os.path.exists(f"{POOL}/cluster_descriptions.json"),
         "t-llm-blind": lambda: os.path.exists(f"{POOL}/cluster_descriptions.json"),
         "t-llm-shuffled": lambda: os.path.exists(f"{POOL}/cluster_descriptions.json")}

pytestmark = pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1" or not torch.cuda.is_available(),
                                reason="set RUN_GPU_TESTS=1 (needs a GPU)")


def _cfg(root, method, **over):
    cfg = load_config(f"configs/exp3/{method}.yaml", fast_dev_run=True)
    cfg["runs_root"] = str(root)
    cfg["budget"]["examples"] = 448
    cfg["rounds"] = 3
    # small steps, so rounds fire near r/4 of F as in real runs (where a step is ~0.14% of F);
    # with 64-example steps (13-23% of F here) the last round's probing could overshoot F
    cfg["optim"]["batch_size"] = 16
    cfg["eval"]["tier"] = None
    cfg.update(over)
    return cfg


def _run(cfg, seed=0):
    from curiosity.train.loop import run

    torch.use_deterministic_algorithms(True)
    try:
        return run(cfg, seed)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def _jsonl(path, stream):
    p = os.path.join(path, f"{stream}.jsonl")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("method", ["t-excess", "t-learn", "t-llm", "t-llm-blind", "t-llm-shuffled"])
def test_teacher_runs_and_resumes(method, tmp_path):
    from curiosity.train.loop import SimulatedCrash

    if not NEEDS[method]():
        pytest.skip(f"one-time inputs for {method} missing")
    a = _run(_cfg(tmp_path / "a", method))
    with open(os.path.join(a, "summary.json")) as f:
        s = json.load(f)
    # never over F; under F by at most about one example (~0.2-0.4% of this tiny budget;
    # ~0.01% in real runs, which end at 0.9999-1.0)
    assert 0.99 < s["charged_over_budget"] <= 1.0
    sc = _jsonl(a, "scores")
    if method == "t-learn":
        n_act = 34
        for r in (2, 3):
            probed = [x for x in sc if x["round"] == r and x.get("probed")]
            assert len(probed) == math.ceil(0.25 * n_act)  # 25% in total (decision 29.8)
        assert s["compute"]["flops"]["teacher"] > 0
    if method.startswith("t-llm"):
        tl = _jsonl(a, "teacher")
        assert len(tl) == 3 and all(len(x["picks"]) in (8, 24) for x in tl)
        assert all(x["judge_load_s"] > 0 for x in tl) and s["compute"]["flops"]["teacher"] > 0
        # T-LLM's (and T-LLM-SHUFFLED's) probing is charged; T-LLM-BLIND sees no numbers, so
        # its probing is logging only
        assert (s["compute"]["flops"].get("probe", 0) > 0) == (method != "t-llm-blind")
    with pytest.raises(SimulatedCrash):
        _run(_cfg(tmp_path / "b", method, debug_stop_after_round=2))
    b = _run(_cfg(tmp_path / "b", method))
    assert _jsonl(a, "selection") == _jsonl(b, "selection")
