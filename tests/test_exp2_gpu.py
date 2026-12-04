"""Exp 2 replication check on the GPU (PLAN §11: the "original" replay should reproduce
the original run). Replays the start of the real Exp 1a WC-Count seed-0 run up to the
checkpoint after round 1 and requires identical per-step training losses, gradient
norms and learning rates, and the same round-1 target loss. The source's probing and
WC passes never touch the weights or the optimizer, so the training is the same.

Opt-in (~2 min): RUN_GPU_TESTS=1 uv run pytest tests/test_exp2_gpu.py
"""

import gc
import glob
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from curiosity.config import load_config  # noqa: E402

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1" or not torch.cuda.is_available()
    or not glob.glob("runs/*_exp1a_wc-count_s0/summary.json"),
    reason="set RUN_GPU_TESTS=1 (needs a GPU and the Exp 1a WC-Count runs)")


def _lines(path, stream):
    with open(os.path.join(path, f"{stream}.jsonl")) as f:
        return [json.loads(line) for line in f]


def test_original_order_replay_reproduces_the_source_run(tmp_path):
    from curiosity.train.loop import SimulatedCrash, run

    cfg = load_config("configs/exp2/order-original.yaml")
    cfg["runs_root"] = str(tmp_path)
    cfg["debug_stop_after_round"] = 1
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(SimulatedCrash):
            run(cfg, 0)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    new = glob.glob(os.path.join(tmp_path, "*_exp2_order-original_s0"))[0]
    src = sorted(glob.glob("runs/*_exp1a_wc-count_s0"))[-1]
    sel = _lines(new, "selection")
    assert len(sel) > 10 and sel == _lines(src, "selection")[: len(sel)]
    m_new = [m for m in _lines(new, "metrics") if "loss" in m]
    m_src = [m for m in _lines(src, "metrics") if "loss" in m][: len(m_new)]
    for a, b in zip(m_new, m_src):
        assert (a["step"], a["loss"], a["grad_norm"], a["lr"]) == (b["step"], b["loss"], b["grad_norm"], b["lr"])
    tl = lambda p: [e["target_loss"] for e in _lines(p, "eval") if e.get("task") == "target_loss"]  # noqa: E731
    assert tl(new) == tl(src)[: len(tl(new))]


def test_clean_easy_to_hard_runs_and_serves_the_offline_order(tmp_path):
    """Decision 32.2: the cleaned easy-to-hard replay runs through the loop (base-model pool
    losses and planted clusters reach the selector) and trains exactly the order computed
    offline in tests/test_replay.py, up to the round-1 checkpoint."""
    import sys

    from curiosity.train.loop import SimulatedCrash, run

    sys.path.insert(0, os.path.dirname(__file__))
    from test_replay import _steps

    cfg = load_config("configs/exp2-followup/order-easy-to-hard-clean.yaml")
    cfg["runs_root"] = str(tmp_path)
    cfg["debug_stop_after_round"] = 1
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(SimulatedCrash):
            run(cfg, 0)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    new = glob.glob(os.path.join(tmp_path, "*_exp2-followup_order-easy-to-hard-clean_s0"))[0]
    sel = [s["ids"] for s in _lines(new, "selection")]
    want = _steps("order-easy-to-hard-clean", 0)[0]
    assert len(sel) > 10 and sel == want[: len(sel)]
