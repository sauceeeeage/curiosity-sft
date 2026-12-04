"""Diagnostic (added Dec 4 during M5, logging only): how accurate are the bf16 gradients the
WC measures use?

While building the full-FT WC pass we found that, under bf16 autocast, the gradients of the
embeddings and layer-0 attention can be far off for some examples. The error depends on
which attention kernel PyTorch picks (FlashAttention for one unpadded sequence,
memory-efficient for a padded batch). Deeper layers are accurate. This script measures what
that means for the LoRA runs: for one trained adapter (default: Exp 1a WC-Count, seed 0,
final), it computes each cluster's WC-probe gradient two ways:
  - as in the runs: bf16 base, fp32 LoRA weights, bf16 autocast, the cluster's WC probes in
    one padded batch, default attention kernels;
  - reference: the same, with the base model in fp32 and autocast off (fp32 throughout;
    gradient checkpointing on, which doesn't change the values, so that it fits).
It compares the LoRA gradients per cluster: the norm over all A matrices (WC-Count's variant
counts A only) and over B, the layer-0 part, and the ranking of clusters by gradient norm.

The WC numbers themselves also need the optimizer's second moments, which final adapters
don't keep, so this compares gradients, not WC-Count scores.

With --full (M5): the same comparison for full fine-tuning, on the base model (fp32 weights),
with the cluster's WC probes in 2,048-token micro-batches, train mode with gradient
checkpointing and FlashAttention excluded, as in the full-FT WC pass (loop.py,
_wc_cluster_full). The fp32 reference uses the same micro-batches (in fp32 the result
doesn't depend on how the probes are batched). Gradient norms are compared for the whole
model, the embeddings and layer 0.

Writes results/diagnostics/bf16_grad_check.csv (--full: bf16_grad_check_full.csv) and prints
a summary.
Usage: uv run python scripts/bf16_grad_check.py [--run runs/<dir>] [--full]
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import yaml
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from curiosity.data.dataset import load_split
from curiosity.train.batching import collate
from curiosity.train.losses import token_losses
from curiosity.train.model import load_learner

OUT = "results/diagnostics/bf16_grad_check.csv"
OUT_FULL = "results/diagnostics/bf16_grad_check_full.csv"


def grad_norms(model, P, idx, pad_id, bf16: bool) -> dict:
    ids, mask, lab = collate([P.input_ids[i] for i in idx], [P.labels[i] for i in idx], pad_id)
    # bf16: eval mode, as the runs' WC pass. fp32: train mode, so gradient checkpointing applies
    # (fp32 activations don't fit otherwise); OLMo 2 has no dropout, so the values are the same.
    model.train(not bf16)
    if bf16:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, _ = token_losses(model, ids, mask, lab)
    else:
        losses, _ = token_losses(model, ids, mask, lab)
    (losses.sum() / losses.numel()).backward()
    sq = {"A": 0.0, "B": 0.0, "A_layer0": 0.0, "B_layer0": 0.0}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        part = "A" if "lora_A" in n else "B" if "lora_B" in n else None
        if part is None:
            continue
        v = float(p.grad.double().pow(2).sum())
        sq[part] += v
        if ".layers.0." in n:
            sq[f"{part}_layer0"] += v
    model.zero_grad(set_to_none=True)
    out = {k: v ** 0.5 for k, v in sq.items()}
    out["loss"] = float(losses.detach().float().mean())
    return out


def full_grad_norms(model, P, idx, pad_id, bf16: bool, mb_tokens: int = 2048) -> dict:
    """As loop.py's _wc_cluster_full: micro-batches, train mode, no FlashAttention."""
    import contextlib

    from torch.nn.attention import SDPBackend, sdpa_kernel

    from curiosity.train.batching import pack_microbatches

    n_tok = sum(int((np.asarray(P.labels[i][1:]) != -100).sum()) for i in idx)
    model.train()
    tot = 0.0
    for g in pack_microbatches([int(P.n_tokens[i]) for i in idx], mb_tokens):
        sel = idx[np.asarray(g)]
        ids, mask, lab = collate([P.input_ids[i] for i in sel], [P.labels[i] for i in sel], pad_id)
        no_flash = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        ac = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
        with sdpa_kernel(no_flash), ac:
            losses, _ = token_losses(model, ids, mask, lab)
        with sdpa_kernel(no_flash):
            (losses.sum() / n_tok).backward()
        tot += float(losses.detach().float().sum())
    sq = {"all": 0.0, "embed": 0.0, "layer0": 0.0, "rest": 0.0}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        v = float(p.grad.double().pow(2).sum())
        sq["all"] += v
        part = "embed" if "embed_tokens" in n else "layer0" if ".layers.0." in n else "rest"
        sq[part] += v
    model.zero_grad(set_to_none=True)
    out = {k: v ** 0.5 for k, v in sq.items()}
    out["loss"] = tot / n_tok
    return out


def main_full(cfg, P, wcmask):
    model = load_learner(cfg["model"], "full", grad_checkpointing=True)  # fp32 weights
    res = {}
    for cl in np.unique(P.clusters):
        idx = np.nonzero(wcmask & (P.clusters == cl))[0]
        for bf16 in (True, False):
            res[(int(cl), bf16)] = full_grad_norms(model, P, idx, cfg_pad(cfg), bf16)
        torch.cuda.empty_cache()
    rows = []
    for cl in sorted({k[0] for k in res}):
        b, f = res[(cl, True)], res[(cl, False)]
        rows.append({"cluster": cl, **{f"{k}_bf16": v for k, v in b.items()},
                     **{f"{k}_fp32": v for k, v in f.items()},
                     **{f"{k}_rel_err": b[k] / f[k] - 1 for k in ("all", "embed", "layer0", "rest")}})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_FULL), exist_ok=True)
    df.to_csv(OUT_FULL, index=False)
    print(f"full FT, base model: {len(df)} clusters, WC probes in 2,048-token micro-batches, no FlashAttention")
    for k in ("all", "embed", "layer0", "rest"):
        e = df[f"{k}_rel_err"].abs()
        print(f"  gradient norm ({k}), bf16 vs fp32: median |rel. error| {e.median():.3f}, max {e.max():.3f} "
              f"(cluster {int(df.loc[e.idxmax(), 'cluster'])}); rank correlation "
              f"{spearmanr(df[f'{k}_bf16'], df[f'{k}_fp32'])[0]:.3f}")
    print(f"  probe loss, bf16 vs fp32: max |difference| {(df['loss_bf16'] - df['loss_fp32']).abs().max():.4f}")


def cfg_pad(cfg):
    return AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True).pad_token_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/20261203_exp1a_wc-count_s0")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    torch.use_deterministic_algorithms(True)
    with open(os.path.join(args.run, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True)
    probes = load_split(cfg["pool_dir"], "probes", tok, max_len=cfg["max_len"])
    P = probes.subset(probes.frame["loss_probe"].to_numpy())
    wcmask = P.frame["wc_probe"].to_numpy()
    if args.full:
        return main_full(cfg, P, wcmask)
    sd = load_file(os.path.join(args.run, "final", "adapter_model.safetensors"))
    res = {}
    for bf16 in (True, False):
        model = load_learner(cfg["model"], "lora", cfg["lora"]["r"], cfg["lora"]["alpha"],
                             cfg["lora"]["dropout"], grad_checkpointing=not bf16)
        assert not set_peft_model_state_dict(model, sd).unexpected_keys
        if not bf16:
            model.float()
        for cl in np.unique(P.clusters):
            idx = np.nonzero(wcmask & (P.clusters == cl))[0]
            res[(int(cl), bf16)] = grad_norms(model, P, idx, tok.pad_token_id, bf16)
        del model
        torch.cuda.empty_cache()
    rows = []
    for cl in sorted({k[0] for k in res}):
        b, f = res[(cl, True)], res[(cl, False)]
        rows.append({"cluster": cl, **{f"{k}_bf16": v for k, v in b.items()},
                     **{f"{k}_fp32": v for k, v in f.items()},
                     "A_rel_err": b["A"] / f["A"] - 1, "B_rel_err": b["B"] / f["B"] - 1,
                     "A_layer0_rel_err": b["A_layer0"] / f["A_layer0"] - 1})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    rA = spearmanr(df["A_bf16"], df["A_fp32"])[0]
    rB = spearmanr(df["B_bf16"], df["B_fp32"])[0]
    print(f"run {args.run}: {len(df)} clusters, WC probes in one padded batch per cluster")
    print(f"LoRA-A gradient norm, bf16 vs fp32: median |rel. error| {df['A_rel_err'].abs().median():.3f}, "
          f"max {df['A_rel_err'].abs().max():.3f} (cluster {int(df.loc[df['A_rel_err'].abs().idxmax(), 'cluster'])}); "
          f"rank correlation across clusters {rA:.3f}")
    print(f"LoRA-B gradient norm: median |rel. error| {df['B_rel_err'].abs().median():.3f}, "
          f"max {df['B_rel_err'].abs().max():.3f}; rank correlation {rB:.3f}")
    print(f"layer-0 LoRA-A gradient norm: median |rel. error| {df['A_layer0_rel_err'].abs().median():.3f}, "
          f"max {df['A_layer0_rel_err'].abs().max():.3f}")
    print(f"probe loss, bf16 vs fp32: max |difference| {(df['loss_bf16'] - df['loss_fp32']).abs().max():.4f}")


if __name__ == "__main__":
    main()
