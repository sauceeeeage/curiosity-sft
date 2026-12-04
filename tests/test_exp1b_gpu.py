"""GPU smoke test of the Exp 1b selectors (solve rates in the loop), with resume.

Opt-in (~6 min): RUN_GPU_TESTS=1 uv run pytest tests/test_exp1b_gpu.py
Needs the main pool's solve probes (scripts/build_solve_probes.py).
"""

import gc
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from curiosity.config import load_config  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1" or not torch.cuda.is_available()
    or not os.path.exists("data/pools/main/solve_probes.parquet"),
    reason="set RUN_GPU_TESTS=1 (needs a GPU and data/pools/main/solve_probes.parquet)")


def _cfg(root, method, **over):
    cfg = load_config(f"configs/exp1b/{method}.yaml", fast_dev_run=True)
    cfg["runs_root"] = str(root)
    cfg["budget"]["examples"] = 448  # 28 steps of 16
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
    with open(os.path.join(path, f"{stream}.jsonl")) as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("method", ["lp-solve", "gold-solve"])
def test_solve_selector_runs_and_resumes(method, tmp_path):
    from curiosity.train.loop import SimulatedCrash

    a = _run(_cfg(tmp_path / "a", method))
    with open(os.path.join(a, "summary.json")) as f:
        s = json.load(f)
    assert s["compute"]["flops"]["generation"] > 0  # solve-rate generation is charged
    # never over F; under F by at most about one example (~0.2-0.4% of this tiny budget;
    # ~0.01% in real runs, which end at 0.9999-1.0)
    assert 0.99 < s["charged_over_budget"] <= 1.0
    sc = _jsonl(a, "scores")
    verif = {r["cluster"] for r in sc if "solve_rate" in r}
    assert len(verif) == 9
    assert {r["round"] for r in sc if "solve_rate" in r} == {0, 1, 2, 3, 4}  # rounds 0-3 + final
    solve = _jsonl(a, "solve")
    assert {r["kind"] for r in solve} <= {"math", "code"} and all("reply" in r for r in solve)

    with pytest.raises(SimulatedCrash):
        _run(_cfg(tmp_path / "b", method, debug_stop_after_round=2))
    b = _run(_cfg(tmp_path / "b", method))
    assert _jsonl(a, "selection") == _jsonl(b, "selection")
    assert [r["passed"] for r in _jsonl(a, "solve")] == [r["passed"] for r in _jsonl(b, "solve")]
