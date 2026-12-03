"""Regression check for shared-code changes made after Exp 1a (STATUS decision 28): rerun
the start of the real Exp 1a runs with the current code and require the identical
selection sequence, training losses, probe scores and target losses.

Each method's Exp 1a config, seed 0, is run until the checkpoint after scoring round 1
(about 1/8 of the budget, ~1.5 min per method) and compared line by line with the
finished run in runs/. Opt-in and slow (~15-20 min for all 10 methods):
    RUN_GPU_TESTS=1 uv run pytest tests/test_regression_exp1a_gpu.py
Pick methods with REGRESSION_METHODS="rand wc-count".
"""

import gc
import glob
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from curiosity.config import load_config  # noqa: E402

METHODS = os.environ.get("REGRESSION_METHODS", "rand unif high-loss mid-ppl static-e2h lp-rel "
                         "lp-abs wc-adam wc-count gold-ref").split()

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_GPU_TESTS") != "1" or not torch.cuda.is_available()
    or not glob.glob("runs/*_exp1a_rand_s0/summary.json"),
    reason="set RUN_GPU_TESTS=1 (needs a GPU and the finished Exp 1a runs)")


def _lines(path, stream):
    with open(os.path.join(path, f"{stream}.jsonl")) as f:
        return [json.loads(line) for line in f]


@pytest.mark.parametrize("method", METHODS)
def test_exp1a_prefix_is_reproduced(method, tmp_path):
    from curiosity.train.loop import SimulatedCrash, run

    orig = sorted(glob.glob(f"runs/*_exp1a_{method}_s0"))[-1]
    cfg = load_config(f"configs/exp1a/{method}.yaml")
    cfg["runs_root"] = str(tmp_path)
    cfg["debug_stop_after_round"] = 1
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(SimulatedCrash):
            run(cfg, 0)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    new = glob.glob(os.path.join(tmp_path, f"*_exp1a_{method}_s0"))[0]

    sel_new, sel_orig = _lines(new, "selection"), _lines(orig, "selection")
    assert len(sel_new) > 10
    assert sel_new == sel_orig[: len(sel_new)]
    met = [m for m in _lines(new, "metrics") if "loss" in m]
    met_o = [m for m in _lines(orig, "metrics") if "loss" in m][: len(met)]
    for a, b in zip(met, met_o):
        for k in ("step", "loss", "grad_norm", "lr", "charged_flops", "tokens"):
            assert a[k] == b[k], (method, a["step"], k, a[k], b[k])
    sc_new = [s for s in _lines(new, "scores") if s["round"] <= 1]
    sc_orig = [s for s in _lines(orig, "scores") if s["round"] <= 1]
    assert sc_new == [{k: s[k] for k in n} for s, n in zip(sc_orig, sc_new)]
    tl_new = [e["target_loss"] for e in _lines(new, "eval") if e.get("task") == "target_loss"]
    tl_orig = [e["target_loss"] for e in _lines(orig, "eval") if e.get("task") == "target_loss"]
    assert tl_new == tl_orig[: len(tl_new)]
