"""Run configuration: YAML file merged over defaults. No hyperparameters live in code
other than these defaults, and every run writes its resolved config to its run dir."""

from __future__ import annotations

import copy

import yaml

DEFAULTS: dict = {
    "exp": "dev",
    "method": "rand",
    "model": "allenai/OLMo-2-0425-1B",
    "tokenizer": "allenai/OLMo-2-0425-1B-SFT",  # source of the chat template
    "mode": "lora",  # lora | full
    "lora": {"r": 64, "alpha": 128, "dropout": 0.0},
    "pool_dir": "data/pools/mvp",
    "max_len": 1024,
    "budget": {
        "mode": "flops",  # flops (primary: charged FLOPs = F) | examples (secondary, deferred)
        "examples": 2000,  # coreset size that defines F
    },
    "optim": {
        "lr": 1.0e-4,
        "betas": [0.9, 0.999],
        "eps": 1.0e-8,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "warmup_frac": 0.03,
        "final_lr_frac": 0.1,
        "batch_size": 64,
        "microbatch_tokens": 4096,  # M0 benchmark: 4×1024 peaks at 17.8 GB (LoRA, no ckpt)
        "grad_checkpointing": False,
    },
    "rounds": 7,  # scoring rounds during training (at 1/8 ... 7/8 of F)
    "selection": {
        "measure": None,  # lp_rel | lp_abs | wc_adam | wc_count | gold_ref | ... (M1+)
        "tau": 0.5,
        "epsilon": 0.1,
        "teacher": None,  # t_learn | t_excess (M7)
    },
    "eval": {
        "microbatch_tokens": 16384,  # forward-only, M0 benchmark
        "gsm8k_n": 100,  # GSM8K train (dev) problems at the end of the run (M1)
        "kodcode_n": 50,  # held-out KodCode problems at the end of the run (M1)
        "max_new_tokens_math": 512,
        "max_new_tokens_code": 768,
        "gen_batch_size": 64,
    },
    "debug_stop_after_round": None,  # tests only: simulate a crash after this round's checkpoint
    "save_final": False,
    "wandb": False,
    "runs_root": "runs",
}

FAST_DEV = {
    "budget": {"examples": 256},
    "rounds": 2,
    "fast_dev": {"eval_examples": 64, "probes_per_cluster": 2, "gsm8k_n": 8, "kodcode_n": 4},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | None, fast_dev_run: bool = False) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if fast_dev_run:
        cfg = _merge(cfg, FAST_DEV)
        cfg["exp"] = f"{cfg['exp']}-fastdev"
    return cfg
