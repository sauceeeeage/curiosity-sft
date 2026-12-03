"""GPU checks of determinism and resume (M1 acceptance check 2; CLAUDE.md §4).

Opt-in because they train the real 1B model 4 times (~3-4 min):
    RUN_GPU_TESTS=1 uv run pytest tests/test_determinism_gpu.py
Uses the MVP pool and the LP-rel selector (selection depends on measured probe losses,
so it also checks that training and probing are numerically repeatable).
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
    or not os.path.exists("data/pools/mvp/manifest.json"),
    reason="set RUN_GPU_TESTS=1 (needs a GPU and the MVP pool)")


def _cfg(root, **over):
    cfg = load_config("configs/mvp/lp-rel.yaml", fast_dev_run=True)
    cfg["runs_root"] = str(root)
    cfg["budget"]["examples"] = 448  # 7 steps
    cfg["rounds"] = 3
    cfg["fast_dev"]["gsm8k_n"] = 0
    cfg["fast_dev"]["kodcode_n"] = 0
    cfg.update(over)
    return cfg


def _run(cfg, seed):
    from curiosity.train.loop import run

    torch.use_deterministic_algorithms(True)
    try:
        return run(cfg, seed)
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def _selection(path):
    with open(os.path.join(path, "selection.jsonl")) as f:
        return [json.loads(line)["ids"] for line in f]


def test_same_seed_same_sequence_and_resume(tmp_path):
    from curiosity.train.loop import SimulatedCrash

    a = _run(_cfg(tmp_path / "a"), 0)
    b = _run(_cfg(tmp_path / "b"), 0)
    assert _selection(a) == _selection(b)
    assert len(_selection(a)) >= 6

    with pytest.raises(SimulatedCrash):
        _run(_cfg(tmp_path / "c", debug_stop_after_round=2), 0)
    c = _run(_cfg(tmp_path / "c"), 0)  # resumes from the round-2 checkpoint
    assert _selection(c) == _selection(a)
    with open(os.path.join(c, "summary.json")) as f:
        assert json.load(f)["examples_trained"] == sum(len(x) for x in _selection(a))
    assert not os.path.exists(os.path.join(c, "ckpt"))


def test_different_seed_different_sequence(tmp_path):
    a = _run(_cfg(tmp_path / "a"), 0)
    d = _run(_cfg(tmp_path / "d"), 1)
    assert _selection(a) != _selection(d)
