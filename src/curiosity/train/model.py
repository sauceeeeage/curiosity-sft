"""Building the learner (PLAN §9).

Precision setup:
- LoRA: frozen base weights in bf16; LoRA adapters (the trainable weights) in fp32.
- Full FT: all weights in fp32.
- Both: the forward/backward run under bf16 autocast, with PyTorch SDPA attention.
"""

from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM


def load_learner(model_name: str, mode: str, lora_r: int = 64, lora_alpha: int = 128,
                 lora_dropout: float = 0.0, grad_checkpointing: bool = False,
                 device: str = "cuda"):
    if mode == "lora":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
        model.config.use_cache = False
        cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules="all-linear", bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
    elif mode == "full":
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True)
        model.config.use_cache = False
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if mode == "lora":
            model.enable_input_require_grads()
    return model.to(device)


def precision_info(model) -> dict:
    trainable = {str(p.dtype) for p in model.parameters() if p.requires_grad}
    frozen = {str(p.dtype) for p in model.parameters() if not p.requires_grad}
    return {
        "trainable_dtypes": sorted(trainable),
        "frozen_dtypes": sorted(frozen),
        "n_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_total": sum(p.numel() for p in model.parameters()),
        "autocast": "bfloat16",
        "attention": "sdpa",
    }
