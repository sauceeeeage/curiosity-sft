"""The training loop: select → train → account, with scoring rounds and evaluation.

Stopping rule (approved decision 6): every method stops when its *charged* FLOPs reach
the budget F. The last step is cut short so the total lands on F instead of
overshooting by up to a whole step. The learning-rate schedule follows the fraction
of F used, so every run finishes its decay exactly at F.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from curiosity.compute import Accountant, budget_flops, forward_flops, matmul_params, train_flops
from curiosity.data.dataset import TokenizedSet, load_split
from curiosity.runlog import RunLog, environment, run_dir_name
from curiosity.selectors.rand import make_selector
from curiosity.train.batching import collate, pack_microbatches
from curiosity.train.losses import per_example_loss_sums, token_losses
from curiosity.train.model import load_learner, precision_info


def lr_at(frac: float, peak: float, warmup: float, final_frac: float) -> float:
    """Linear warmup over the first `warmup` of F, then linear decay to final_frac·peak."""
    if frac < warmup:
        return peak * max(frac, 1e-3) / warmup
    t = min(1.0, (frac - warmup) / (1.0 - warmup))
    return peak * (1.0 - t * (1.0 - final_frac))


def train_step(model, opt, params, data: TokenizedSet, idx: list[int], mb_tokens: int,
               grad_clip: float, pad_id: int) -> tuple[float, float]:
    """One optimizer step on examples `idx`. Loss = summed token loss / trained tokens in step."""
    model.train()
    n_step = int(sum(data.n_trained[i] for i in idx))
    groups = pack_microbatches([int(data.n_tokens[i]) for i in idx], mb_tokens)
    total = 0.0
    for g in groups:
        sel = [idx[j] for j in g]
        ids, mask, lab = collate([data.input_ids[i] for i in sel], [data.labels[i] for i in sel],
                                 pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, _ = token_losses(model, ids, mask, lab)
        loss = losses.sum() / n_step
        loss.backward()
        total += loss.item()
    gnorm = torch.nn.utils.clip_grad_norm_(params, grad_clip).item()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total, gnorm


@torch.no_grad()
def measure_losses(model, data: TokenizedSet, mb_tokens: int, pad_id: int):
    """Per-example (summed token loss, trained-token count) under the current model."""
    model.eval()
    sums = np.zeros(len(data))
    counts = np.zeros(len(data))
    for g in pack_microbatches([int(x) for x in data.n_tokens], mb_tokens):
        ids, mask, lab = collate([data.input_ids[i] for i in g], [data.labels[i] for i in g], pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, c = per_example_loss_sums(model, ids, mask, lab)
        sums[g] = s.cpu().numpy()
        counts[g] = c.cpu().numpy()
    return sums, counts


def by_cluster(data: TokenizedSet, sums, counts) -> dict[int, float]:
    """Token-pooled mean loss per cluster."""
    out = {}
    for c in np.unique(data.clusters):
        m = data.clusters == c
        out[int(c)] = float(sums[m].sum() / max(counts[m].sum(), 1))
    return out


def run(cfg: dict, seed: int) -> str:
    torch.manual_seed(seed)
    np.random.seed(seed)
    fast = cfg.get("fast_dev")
    path = os.path.join(cfg["runs_root"], run_dir_name(cfg["exp"], cfg["method"], seed))
    log = RunLog(path)
    env = environment()  # before the model is loaded: records other processes' GPU memory

    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True)
    pad_id = tok.pad_token_id
    pool = load_split(cfg["pool_dir"], "pool", tok)
    probes = load_split(cfg["pool_dir"], "probes", tok, max_len=cfg["max_len"])
    probes = probes.subset(probes.frame["loss_probe"].to_numpy())
    evalset = load_split(cfg["pool_dir"], "eval", tok)
    eval_round = evalset.subset(evalset.frame["round_subset"].to_numpy())
    if fast:
        probes = probes.subset(probes.frame["probe_idx"].to_numpy() < fast["probes_per_cluster"])
        step_ = max(1, len(evalset) // fast["eval_examples"])  # spread over clusters
        evalset = evalset.subset(np.arange(len(evalset)) % step_ == 0)
        eval_round = evalset
    assert pool.n_tokens.max() <= cfg["max_len"]

    o = cfg["optim"]
    model = load_learner(cfg["model"], cfg["mode"], cfg["lora"]["r"], cfg["lora"]["alpha"],
                         cfg["lora"]["dropout"], o["grad_checkpointing"])
    env["precision"] = precision_info(model)
    log.write_json("env.json", env)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"],
                            weight_decay=o["weight_decay"], fused=True)
    n_mm = matmul_params(model)
    mean_tokens = float(pool.n_tokens.mean())
    F = budget_flops(n_mm, cfg["budget"]["examples"], mean_tokens, cfg["mode"])
    cfg_resolved = {**cfg, "seed": seed, "resolved": {
        "matmul_params": n_mm, "pool_size": len(pool), "pool_mean_tokens": mean_tokens,
        "budget_flops": F, "n_loss_probes": len(probes), "n_eval": len(evalset),
        "n_eval_round": len(eval_round)}}
    log.write_yaml("config.yaml", cfg_resolved)

    selector = make_selector(cfg["method"], cfg)
    selector.init(pool, np.random.default_rng(seed))
    acct = Accountant()
    probe_cat = "probe" if selector.uses_rounds else "logging"
    mb_eval = cfg["eval"]["microbatch_tokens"]
    peaks = {}

    def measure(r: int, final: bool = False):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cat = "one_time" if r == 0 else ("logging" if final else probe_cat)
        with acct.timer(cat):
            s, c = measure_losses(model, probes, mb_eval, pad_id)
        acct.add(cat, forward_flops(n_mm, int(probes.n_tokens.sum())), int(probes.n_tokens.sum()))
        pl = by_cluster(probes, s, c)
        ev = eval_round if not final else evalset
        with acct.timer("logging"):
            es, ec = measure_losses(model, ev, mb_eval, pad_id)
        acct.add("logging", forward_flops(n_mm, int(ev.n_tokens.sum())), int(ev.n_tokens.sum()))
        peaks["measure"] = max(peaks.get("measure", 0), torch.cuda.max_memory_allocated() / 1e9)
        for cl, v in pl.items():
            log.log("scores", {"round": r, "final": final, "cluster": cl, "probe_loss": v,
                               "logging_only": final or not selector.uses_rounds})
        rec = {"round": r, "final": final, "charged_flops": acct.charged(),
               "frac_budget": acct.charged() / F, "subset": "full" if final else "round_subset",
               "target_loss": float(es.sum() / ec.sum()),
               "per_cluster": by_cluster(ev, es, ec)}
        log.log("eval", rec)
        log.log("compute", {"round": r, **acct.summary()})
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return rec

    t0 = time.time()
    measure(0)
    step, n_trained_examples, next_round = 0, 0, 1
    while True:
        frac = acct.charged() / F
        if frac >= 1.0:
            break
        lr = lr_at(frac, o["lr"], o["warmup_frac"], o["final_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        cand = selector.select(o["batch_size"])
        remaining = F - acct.charged()
        keep, used = [], 0.0
        for i in cand:
            f = train_flops(n_mm, int(pool.n_tokens[i]), cfg["mode"])
            if used + f > remaining:
                break
            keep.append(i)
            used += f
        if not keep:
            break
        with acct.timer("train"):
            loss, gnorm = train_step(model, opt, params, pool, keep, o["microbatch_tokens"],
                                     o["grad_clip"], pad_id)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {loss} at step {step}")
        ntok = int(sum(pool.n_tokens[i] for i in keep))
        acct.add("train", used, ntok)
        selector.update(keep)
        n_trained_examples += len(keep)
        log.log("selection", {"step": step, "ids": [pool.ids[i] for i in keep],
                              "clusters": [int(pool.clusters[i]) for i in keep]})
        log.log("metrics", {"step": step, "loss": loss, "grad_norm": gnorm, "lr": lr,
                            "n_examples": len(keep), "tokens": ntok,
                            "charged_flops": acct.charged(), "frac_budget": acct.charged() / F,
                            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                            "elapsed_s": time.time() - t0})
        peaks["train"] = max(peaks.get("train", 0), torch.cuda.max_memory_allocated() / 1e9)
        step += 1
        while next_round <= cfg["rounds"] and acct.charged() >= next_round / (cfg["rounds"] + 1) * F:
            measure(next_round)
            next_round += 1

    final = measure(cfg["rounds"] + 1, final=True)
    if cfg.get("save_final"):
        model.save_pretrained(os.path.join(path, "final"))
    summary = {
        "steps": step, "examples_trained": n_trained_examples, "budget_flops": F,
        "charged_flops": acct.charged(), "charged_over_budget": acct.charged() / F,
        "final_lr": lr_at(acct.charged() / F, o["lr"], o["warmup_frac"], o["final_lr_frac"]),
        "final_target_loss": final["target_loss"], "peak_mem_gb": peaks,
        "wall_clock_s": time.time() - t0, "compute": acct.summary(),
    }
    log.write_json("summary.json", summary)
    log.close()
    return path
