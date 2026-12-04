"""Weight-change (WC) numbers for one cluster (PLAN §4).

Given the gradient g of the mean token loss on a cluster's 4 WC probes (trainable weights
only; for LoRA, the adapters), and the optimizer's current second moment v (bias-corrected,
as Adam uses it), the Adam-style step Adam would take is

    step = lr · g / (√v̂ + ε)          (the optimizer state is not changed)

and, in words:
- wc_adam: the size (L2 norm) of that step over all trainable weights.
- wc_count_x1: the share of trainable weights whose step is big enough to change the bf16
  copy used in the next forward pass: |step| > |w| / 256 (bf16 keeps ~8 significant bits).
  wc_count_x01 / wc_count_x10 use 0.1× and 10× that threshold.
  Each count is also split by LoRA's A and B matrices (B starts at zero, so its threshold
  starts at zero and its count can saturate).
- wc_count_sigma: the share of weights whose |step| is more than 2 standard deviations of
  the step values across all trainable weights.
- wc_sgd: the size of the plain gradient, ‖g‖₂ (logged only, never a selector).

Full FT (M5) uses bitsandbytes' 8-bit AdamW: its v is stored block-wise quantized and is
dequantized here. Tensors with more than CHUNK elements (only in full FT) are processed in
chunks, and the sigma count recomputes each step in a second pass instead of keeping every
step in memory (the recomputed values are identical, so LoRA's numbers don't change).
"""

from __future__ import annotations

import torch

THRESHOLDS = {"x01": 0.1, "x1": 1.0, "x10": 10.0}
CHUNK = 1 << 24  # elements; LoRA tensors are far smaller, so their path is unchanged


def _vhat(st: dict, like: torch.Tensor, beta2: float) -> torch.Tensor:
    """Bias-corrected second moment as the optimizer uses it (torch AdamW or bnb 8-bit)."""
    if "exp_avg_sq" in st:  # torch AdamW
        v = st["exp_avg_sq"].float()
    elif "state2" in st:  # bitsandbytes AdamW8bit (8-bit block-wise, or fp32 for small tensors)
        v = st["state2"]
        if v.dtype == torch.uint8:
            import bitsandbytes.functional as bnbF

            v = bnbF.dequantize_blockwise(v, absmax=st["absmax2"], code=st["qmap2"], blocksize=256)
        v = v.float().view_as(like)
    else:
        return torch.zeros_like(like)
    return v / (1.0 - beta2 ** float(st["step"]))


def _part(name: str) -> str:
    if "lora_A" in name:
        return "A"
    if "lora_B" in name:
        return "B"
    return "other"


@torch.no_grad()
def wc_numbers(model, opt, lr: float) -> dict:
    """WC numbers from the gradients currently in `.grad` (then cleared by the caller)."""
    group = opt.param_groups[0]
    beta2, eps = group["betas"][1], group["eps"]
    seen = []  # the tensors visited, for the second pass
    sq_adam = torch.zeros((), device="cuda", dtype=torch.float64)
    sq_sgd = torch.zeros((), device="cuda", dtype=torch.float64)
    counts = {(k, p): 0 for k in THRESHOLDS for p in ("A", "B", "other", "all")}
    totals = {"A": 0, "B": 0, "other": 0, "all": 0}
    s1 = torch.zeros((), device="cuda", dtype=torch.float64)
    s2 = torch.zeros((), device="cuda", dtype=torch.float64)
    def pieces(p):  # (gradient, v̂, weight) of a tensor, in chunks if it is large
        g = p.grad.float()
        vhat = _vhat(opt.state.get(p, {}), g, beta2)
        w = p.detach().float()
        if g.numel() <= CHUNK:
            yield g, vhat, w
            return
        g, vhat, w = g.reshape(-1), vhat.reshape(-1), w.reshape(-1)
        for i in range(0, g.numel(), CHUNK):
            yield g[i:i + CHUNK], vhat[i:i + CHUNK], w[i:i + CHUNK]

    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        part = _part(name)
        for g, vhat, w in pieces(p):
            step = lr * g / (vhat.sqrt() + eps)
            sq_adam += step.double().pow(2).sum()
            sq_sgd += g.double().pow(2).sum()
            s1 += step.double().sum()
            s2 += step.double().pow(2).sum()
            n = step.numel()
            totals[part] += n
            totals["all"] += n
            a, w = step.abs(), w.abs()
            for k, mult in THRESHOLDS.items():
                c = int((a > mult * w / 256.0).sum())
                counts[(k, part)] += c
                counts[(k, "all")] += c
        seen.append(p)
    n_all = max(totals["all"], 1)
    mean = s1 / n_all
    std = (s2 / n_all - mean ** 2).clamp_min(0).sqrt()
    # second pass: recompute each step (identical values) rather than keeping them all
    sigma_count = sum(int(((lr * g / (vhat.sqrt() + eps)).abs() > 2 * std).sum())
                      for p in seen for g, vhat, _ in pieces(p))
    out = {"wc_adam": float(sq_adam.sqrt()), "wc_sgd": float(sq_sgd.sqrt()),
           "wc_count_sigma": sigma_count / n_all}
    for k in THRESHOLDS:
        out[f"wc_count_{k}"] = counts[(k, "all")] / n_all
        for part in ("A", "B", "other"):
            if totals[part]:
                out[f"wc_count_{k}_{part}"] = counts[(k, part)] / totals[part]
    return out
