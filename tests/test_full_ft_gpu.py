"""M5 full fine-tuning (STATUS decision 32.3-32.4).

Always (needs CUDA, seconds):
- WC numbers are unchanged for LoRA-sized tensors (exact match with the M3 implementation,
  copied below), and the chunked path for big tensors matches the unchunked one.
- WC numbers read bitsandbytes' 8-bit second moment correctly.
Opt-in (RUN_GPU_TESTS=1, a few minutes):
- a fast-dev full-FT WC-Count run (8-bit AdamW, WC numbers each round, bf16 save, vLLM
  smoke eval) finishes within memory;
- full-FT training is deterministic to the round-1 checkpoint.
"""

import gc
import glob
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest  # noqa: E402
import torch  # noqa: E402

from curiosity.train import wc as wcmod  # noqa: E402
from curiosity.train.wc import THRESHOLDS, _part, wc_numbers  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
opt_in = pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1", reason="set RUN_GPU_TESTS=1")


# ---- the M3 implementation, verbatim (reference) ----
@torch.no_grad()
def wc_numbers_m3(model, opt, lr: float) -> dict:
    """WC numbers from the gradients currently in `.grad` (then cleared by the caller)."""
    group = opt.param_groups[0]
    beta2, eps = group["betas"][1], group["eps"]
    steps, parts, names = [], [], []
    sq_adam = torch.zeros((), device="cuda", dtype=torch.float64)
    sq_sgd = torch.zeros((), device="cuda", dtype=torch.float64)
    counts = {(k, p): 0 for k in THRESHOLDS for p in ("A", "B", "other", "all")}
    totals = {"A": 0, "B": 0, "other": 0, "all": 0}
    s1 = torch.zeros((), device="cuda", dtype=torch.float64)
    s2 = torch.zeros((), device="cuda", dtype=torch.float64)
    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.float()
        st = opt.state.get(p, {})
        if "exp_avg_sq" in st:
            t = float(st["step"])
            vhat = st["exp_avg_sq"].float() / (1.0 - beta2 ** t)
        else:
            vhat = torch.zeros_like(g)
        step = lr * g / (vhat.sqrt() + eps)
        sq_adam += step.double().pow(2).sum()
        sq_sgd += g.double().pow(2).sum()
        s1 += step.double().sum()
        s2 += step.double().pow(2).sum()
        part = _part(name)
        n = step.numel()
        totals[part] += n
        totals["all"] += n
        a, w = step.abs(), p.detach().float().abs()
        for k, mult in THRESHOLDS.items():
            c = int((a > mult * w / 256.0).sum())
            counts[(k, part)] += c
            counts[(k, "all")] += c
        steps.append(step)
    n_all = max(totals["all"], 1)
    mean = s1 / n_all
    std = (s2 / n_all - mean ** 2).clamp_min(0).sqrt()
    sigma_count = sum(int((s.abs() > 2 * std).sum()) for s in steps)
    out = {"wc_adam": float(sq_adam.sqrt()), "wc_sgd": float(sq_sgd.sqrt()),
           "wc_count_sigma": sigma_count / n_all}
    for k in THRESHOLDS:
        out[f"wc_count_{k}"] = counts[(k, "all")] / n_all
        for part in ("A", "B", "other"):
            if totals[part]:
                out[f"wc_count_{k}_{part}"] = counts[(k, part)] / totals[part]
    return out


class _Lora(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base_lora_A = torch.nn.Parameter(torch.randn(64, 512) * 0.02)
        self.base_lora_B = torch.nn.Parameter(torch.zeros(512, 64))
        self.other = torch.nn.Parameter(torch.randn(300) * 0.1)

    def forward(self, x):
        return ((x @ self.base_lora_B @ self.base_lora_A).tanh() * self.other[:1]).pow(2).mean() + (x @ self.base_lora_B).sum() * 0


def _trained(model, opt, steps=3):
    for _ in range(steps):
        model(torch.randn(16, 512, device="cuda")).backward()
        opt.step()
        opt.zero_grad()
    model(torch.randn(16, 512, device="cuda")).backward()


def test_wc_numbers_identical_to_m3_for_lora_tensors():
    torch.manual_seed(0)
    m = _Lora().cuda()
    with torch.no_grad():
        m.base_lora_B.normal_(0, 0.01)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, betas=(0.9, 0.999), eps=1e-8, fused=True)
    _trained(m, opt)
    assert wc_numbers(m, opt, 2e-4) == wc_numbers_m3(m, opt, 2e-4)


def test_chunked_path_matches_unchunked(monkeypatch):
    torch.manual_seed(1)
    m = _Lora().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, fused=True)
    _trained(m, opt)
    whole = wc_numbers(m, opt, 2e-4)
    monkeypatch.setattr(wcmod, "CHUNK", 1000)  # every big tensor in chunks
    chunked = wc_numbers(m, opt, 2e-4)
    assert whole.keys() == chunked.keys()
    for k in whole:
        assert chunked[k] == pytest.approx(whole[k], rel=1e-9, abs=1e-12), k


def test_wc_reads_bnb_8bit_second_moment():
    import bitsandbytes as bnb

    torch.manual_seed(2)
    big = torch.nn.Linear(256, 256, bias=False).cuda()  # 65,536 elements: 8-bit states
    small = torch.nn.Linear(16, 16, bias=False).cuda()  # < 4,096: bnb keeps fp32 states
    for lin in (big, small):
        ref = torch.nn.Linear(lin.in_features, lin.out_features, bias=False).cuda()
        ref.load_state_dict(lin.state_dict())
        o8 = bnb.optim.AdamW8bit(lin.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        o32 = torch.optim.AdamW(ref.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        for _ in range(5):
            x = torch.randn(32, lin.in_features, device="cuda")
            for mod, o in ((lin, o8), (ref, o32)):
                mod(x).pow(2).mean().backward()
                o.step()
                o.zero_grad()
        v8 = wcmod._vhat(o8.state[lin.weight], lin.weight, 0.999)
        v32 = o32.state[ref.weight]["exp_avg_sq"] / (1 - 0.999 ** 5)
        rel = ((v8 - v32).abs() / v32.clamp_min(1e-20)).median().item()
        assert rel < 0.05, (lin.weight.numel(), rel)  # the weights drift apart a little too
        lin(torch.randn(8, lin.in_features, device="cuda")).pow(2).mean().backward()
        out = wc_numbers(lin, o8, 1e-3)
        assert 0 < out["wc_adam"] < 1e3 and 0 <= out["wc_count_x1"] <= 1
        lin.zero_grad()


# ---- opt-in: real full-FT runs ----
def _full_cfg(tmp_path, method="wc-count", fast=True):
    from curiosity.config import load_config

    cfg = load_config(f"configs/exp1a/{method}.yaml", fast_dev_run=fast)
    cfg["mode"] = "full"
    # gradient checkpointing and 2,048-token micro-batches, as in the M5 configs: full FT holds
    # ~16.6 GiB before any activations, and larger micro-batches ran out of memory on real data
    cfg["optim"].update({"lr": 2e-5, "microbatch_tokens": 2048, "optimizer": "adamw8bit",
                         "grad_checkpointing": True})
    cfg["eval"]["microbatch_tokens"] = 8192
    cfg["selection"]["wc_count_variant"] = "wc_count_x1"
    cfg["runs_root"] = str(tmp_path)
    return cfg


@opt_in
def test_full_ft_wc_count_fast_dev_run(tmp_path):
    from curiosity.train.loop import run

    torch.use_deterministic_algorithms(True)
    try:
        run(_full_cfg(tmp_path), 0)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    d = glob.glob(os.path.join(tmp_path, "*_wc-count_s0"))[0]
    s = json.load(open(os.path.join(d, "summary.json")))
    assert max(s["peak_mem_gb"].values()) < 22.5, s["peak_mem_gb"]
    sc = [json.loads(line) for line in open(os.path.join(d, "scores.jsonl"))]
    assert any("wc_count_x1" in r and r.get("wc_count_x1") is not None for r in sc)
    assert s["generation_evals"], "vLLM smoke eval of the saved bf16 model"
    st = glob.glob(os.path.join(d, "final", "*.safetensors"))
    assert st and sum(os.path.getsize(p) for p in st) < 3.5e9  # bf16 (fp32 would be ~5.9 GB)
    env = json.load(open(os.path.join(d, "env.json")))
    assert env["precision"]["trainable_dtypes"] == ["torch.float32"]


@opt_in
def test_full_ft_is_deterministic_to_round_1(tmp_path):
    from curiosity.train.loop import SimulatedCrash, run

    torch.use_deterministic_algorithms(True)
    losses = []
    for k in range(2):
        cfg = _full_cfg(tmp_path / str(k), method="rand")
        cfg["eval"]["tier"] = None
        cfg["debug_stop_after_round"] = 1
        try:
            with pytest.raises(SimulatedCrash):
                run(cfg, 0)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        d = glob.glob(os.path.join(tmp_path / str(k), "*_rand_s0"))[0]
        losses.append([(m["loss"], m["grad_norm"]) for m in map(json.loads, open(os.path.join(d, "metrics.jsonl")))
                       if "loss" in m])
    # the fast-dev budget has 2 steps in all; step 2's loss already depends on step 1's
    # 8-bit AdamW update, so 2 steps cover the optimizer
    assert len(losses[0]) >= 2 and losses[0] == losses[1]


@opt_in
def test_full_ft_wc_microbatched_matches_one_batch(tmp_path, monkeypatch):
    """The full-FT WC pass (train mode, checkpointing, training micro-batches, gradient
    accumulated as the mean over the cluster's WC-probe tokens) gives the same probe losses
    and gradient as the one-batch path. Short fast-dev probes, so the one-batch path fits.
    - bf16 (as in the runs), micro-batches big enough for a whole cluster (the same batch
      shapes): a tight match. This checks the bookkeeping (indices, token counts, scaling).
    - fp32 (autocast off), small micro-batches (probes split across several): a tight match.
      This checks the accumulation itself. It can't be checked in bf16: there, the gradients
      of the embeddings and layer-0 attention depend on the batch shape, because PyTorch
      picks a different attention kernel for a padded batch than for one sequence (Dec 4,
      one wildjailbreak cluster: layer-0 gradient norm 0.70 in fp32, 0.89 padded, 3.5 alone).
    Train vs eval mode is bit-identical (no dropout in OLMo 2)."""
    import contextlib

    import numpy as np

    from curiosity.train.loop import Run

    torch.use_deterministic_algorithms(True)
    cfg = _full_cfg(tmp_path, method="wc-count")
    r = Run(cfg, 0, str(tmp_path / "run"))
    out = {}
    try:
        r.setup()
        for name, mode, mb, fp32 in (("bf16_one_batch", "lora", 2048, False),
                                     ("bf16_same_shape", "full", 1 << 16, False),
                                     ("fp32_one_batch", "lora", 2048, True),
                                     ("fp32_small_mb", "full", 256, True)):
            r.cfg["mode"], r.cfg["optim"]["microbatch_tokens"] = mode, mb  # "lora": one-batch path
            with monkeypatch.context() as m:
                if fp32:
                    m.setattr(torch, "autocast", lambda *a, **k: contextlib.nullcontext())
                out[name] = r._losses_with_wc("logging")
            torch.cuda.empty_cache()
    finally:
        del r
        gc.collect()
        torch.cuda.empty_cache()
    for ref, name in (("bf16_one_batch", "bf16_same_shape"), ("fp32_one_batch", "fp32_small_mb")):
        s0, c0, wc0 = out[ref]
        s, c, wc = out[name]
        assert c0.sum() > 0 and len(wc0) > 0
        assert np.array_equal(c, c0), name
        np.testing.assert_allclose(s, s0, rtol=1e-4, err_msg=name)
        assert wc.keys() == wc0.keys(), name
        for cl in wc0:
            for k in ("wc_adam", "wc_sgd"):
                assert wc[cl][k] == pytest.approx(wc0[cl][k], rel=1e-3), (name, cl, k)
