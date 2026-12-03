"""Compute accounting (PLAN §8): analytic FLOPs from actual token counts, plus
measured GPU-seconds, both split by category.

The formulas, in words. Let N be the number of parameters that take part in matrix
multiplications for one token (all weights except the input embedding table, which
is a lookup; LoRA adapters included for a LoRA learner). Then, per token:
- a forward pass costs about 2·N FLOPs (one multiply and one add per weight),
- a backward pass costs about 4·N for full fine-tuning (gradients for the
  activations *and* for every weight) but only 2·N for LoRA (gradients for the
  activations; the frozen weights get no gradient, and the small adapters are
  folded into N),
- generating a token, or reading a prompt token during generation, costs 2·N.
Padding tokens are not counted.

Categories charged to a run: train, probe, wc_backward, generation, teacher.
Not charged: one_time (cached, shared by all runs) and logging (evaluation and
measurements that don't select anything).
"""

from __future__ import annotations

import json
from collections import defaultdict

import torch

CHARGED = ("train", "probe", "wc_backward", "generation", "teacher")
UNCHARGED = ("logging", "one_time")


def matmul_params(model) -> int:
    """Parameters used in matmuls per token: everything except the input embedding."""
    emb = model.get_input_embeddings().weight
    return sum(p.numel() for p in model.parameters() if p is not emb)


def forward_flops(n_params: int, n_tokens: int) -> float:
    """Forward pass: 2·N per token."""
    return 2.0 * n_params * n_tokens


def backward_flops(n_params: int, n_tokens: int, mode: str) -> float:
    """Backward pass: 4·N per token for full fine-tuning, 2·N for LoRA."""
    per_tok = {"full": 4.0, "lora": 2.0}[mode]
    return per_tok * n_params * n_tokens


def train_flops(n_params: int, n_tokens: int, mode: str) -> float:
    """One training pass (forward + backward) over n_tokens."""
    return forward_flops(n_params, n_tokens) + backward_flops(n_params, n_tokens, mode)


def generation_flops(n_params: int, n_prompt_tokens: int, n_generated_tokens: int) -> float:
    """Generation: 2·N per prompt token and per generated token."""
    return 2.0 * n_params * (n_prompt_tokens + n_generated_tokens)


def budget_flops(n_params: int, n_examples: int, mean_tokens: float, mode: str) -> float:
    """Primary budget F: training once on `n_examples` of the pool's mean length."""
    return train_flops(n_params, n_examples * mean_tokens, mode)


class Accountant:
    """Running totals of FLOPs and measured GPU-seconds per category."""

    def __init__(self):
        self.flops: dict[str, float] = defaultdict(float)
        self.gpu_s: dict[str, float] = defaultdict(float)
        self.tokens: dict[str, int] = defaultdict(int)

    def add(self, category: str, flops: float, tokens: int = 0) -> None:
        if category not in CHARGED + UNCHARGED:
            raise ValueError(f"unknown category {category!r}")
        self.flops[category] += flops
        self.tokens[category] += tokens

    def charged(self) -> float:
        return sum(self.flops[c] for c in CHARGED)

    def timer(self, category: str) -> "_CudaTimer":
        return _CudaTimer(self, category)

    def state_dict(self) -> dict:
        return {"flops": dict(self.flops), "gpu_s": dict(self.gpu_s), "tokens": dict(self.tokens)}

    def load_state_dict(self, d: dict) -> None:
        self.flops = defaultdict(float, d["flops"])
        self.gpu_s = defaultdict(float, d["gpu_s"])
        self.tokens = defaultdict(int, d["tokens"])

    def summary(self) -> dict:
        return {**self.state_dict(), "charged_flops": self.charged()}

    def __repr__(self) -> str:
        return json.dumps(self.summary())


class _CudaTimer:
    """Measures GPU time of a block with CUDA events; adds it to a category."""

    def __init__(self, acct: Accountant, category: str):
        self.acct, self.category = acct, category

    def __enter__(self):
        if torch.cuda.is_available():
            self.start = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            self.start.record()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            self.end.record()
            self.end.synchronize()
            self.acct.gpu_s[self.category] += self.start.elapsed_time(self.end) / 1000.0
        return False
