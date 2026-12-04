"""The training loop: select → train → account, with scoring rounds and evaluation.

Stopping rule (approved decision 6): every method stops when its *charged* FLOPs reach
the budget F. The last step is cut short so the total lands on F instead of
overshooting by up to a whole step. The learning-rate schedule follows the fraction
of F used, so every run finishes its decay exactly at F.

Rounds: round 0 (before training) comes from the one-time cache. Rounds 1..R happen
when the charged FLOPs pass r/(R+1) of F. Probe measurements in rounds 1..R are
charged to score-based methods and logged as `logging` for the others. After the last
step, an end-of-run measurement (logging only) and the generation evals run.

Resume: a checkpoint (trainable weights, optimizer, selector, accountant, RNG states and
the length of every log file) is written after each round. A run that finds its own
checkpoint continues from it and replays the same selection sequence.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from curiosity import onetime
from curiosity.compute import (
    Accountant,
    backward_flops,
    budget_flops,
    forward_flops,
    generation_flops,
    matmul_params,
    train_flops,
)
from curiosity.data.dataset import TokenizedSet, load_split
from curiosity.runlog import RunLog, environment, find_existing_run, run_dir_name
from curiosity.selectors.registry import make_selector
from curiosity.train.batching import collate, pack_microbatches
from curiosity.train.losses import per_example_loss_sums, token_losses
from curiosity.train.model import load_learner, precision_info
from curiosity.train.solve import check_all, generate_replies, load_solve_set, rates_by_cluster
from curiosity.train.wc import wc_numbers

STREAMS = ["metrics", "selection", "scores", "compute", "eval"]


class SimulatedCrash(RuntimeError):
    """Raised by `debug_stop_after_round` (tests of checkpoint/resume)."""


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


class Run:
    def __init__(self, cfg: dict, seed: int, path: str):
        self.cfg, self.seed, self.path = cfg, seed, path
        self.fast = cfg.get("fast_dev")
        self.log = RunLog(path)
        self.peaks: dict[str, float] = {}

    # ---------- setup ----------
    def setup(self) -> None:
        cfg = self.cfg
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.env = environment()  # before the model loads: other processes' GPU memory
        tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True)
        self.tok, self.pad_id = tok, tok.pad_token_id
        self.pool = load_split(cfg["pool_dir"], "pool", tok)
        probes = load_split(cfg["pool_dir"], "probes", tok, max_len=cfg["max_len"])
        self.probes = probes.subset(probes.frame["loss_probe"].to_numpy())
        self.loss_probes_full = self.probes
        split = cfg["eval"]["split"]  # "eval" (reporting) or "dev" (tuning runs)
        ev = load_split(cfg["pool_dir"], split, tok)
        sub = ev.frame["round_subset"].to_numpy() if "round_subset" in ev.frame else np.ones(len(ev), bool)
        self.evalset, self.eval_round = ev, ev.subset(sub)
        if self.fast:
            self.probes = self.probes.subset(
                self.probes.frame["probe_idx"].to_numpy() < self.fast["probes_per_cluster"])
            step_ = max(1, len(ev) // self.fast["eval_examples"])  # spread over clusters
            self.evalset = ev.subset(np.arange(len(ev)) % step_ == 0)
            self.eval_round = self.evalset
        assert self.pool.n_tokens.max() <= cfg["max_len"]

        o = cfg["optim"]
        self.model = load_learner(cfg["model"], cfg["mode"], cfg["lora"]["r"], cfg["lora"]["alpha"],
                                  cfg["lora"]["dropout"], o["grad_checkpointing"])
        self.env["precision"] = precision_info(self.model)
        self.env["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        if o.get("optimizer", "adamw") == "adamw8bit":
            # full FT (M5): 32-bit AdamW states don't fit in 24 GB (M0); PLAN §9's fallback
            import bitsandbytes as bnb

            self.opt = bnb.optim.AdamW8bit(self.params, lr=o["lr"], betas=tuple(o["betas"]),
                                           eps=o["eps"], weight_decay=o["weight_decay"])
        else:
            self.opt = torch.optim.AdamW(self.params, lr=o["lr"], betas=tuple(o["betas"]),
                                         eps=o["eps"], weight_decay=o["weight_decay"], fused=True)
        self.n_mm = matmul_params(self.model)
        mean_tokens = float(self.pool.n_tokens.mean())
        self.F = budget_flops(self.n_mm, cfg["budget"]["examples"], mean_tokens, cfg["mode"])
        self.selector = make_selector(cfg["method"], cfg)
        self.selector.init(self.pool, np.random.default_rng(self.seed))
        self.selector.prepare(self._selector_context())
        self.acct = Accountant()
        self.probe_cat = "probe" if self.selector.uses_rounds else "logging"
        self.step, self.n_examples, self.next_round = 0, 0, 1
        self.resolved = {"matmul_params": self.n_mm, "pool_size": len(self.pool),
                         "pool_mean_tokens": mean_tokens, "budget_flops": self.F,
                         "n_loss_probes": len(self.probes), "n_eval": len(self.evalset),
                         "n_eval_round": len(self.eval_round)}

    def _selector_context(self) -> dict:
        """Run-level context for selectors: budget, per-example training FLOPs, and the
        one-time cached results a method needs (computed beforehand by scripts/one_time_*)."""
        cfg = self.cfg
        ctx = {"F": self.F, "example_flops": np.array(
            [train_flops(self.n_mm, int(t), cfg["mode"]) for t in self.pool.n_tokens])}
        key = onetime.tokens_hash(self.loss_probes_full, {"max_len": cfg["max_len"]})
        if self.selector.needs_solve:  # Exp 1b: solve probes of the verifiable clusters
            self.solve = load_solve_set(cfg["pool_dir"], self.tok)
            if self.fast:
                self.solve = self.solve.subset(self.solve.probe_idx < self.fast["probes_per_cluster"])
            ctx["verifiable_clusters"] = sorted({int(c) for c in self.solve.clusters})
        if cfg["method"] in ("gold-ref", "gold-solve"):
            hit = onetime.load("probe_loss_ref", cfg["reference_model"], key)
            if hit is None:
                raise RuntimeError("reference probe losses missing: run scripts/one_time_ref.py "
                                   f"--pool-dir {cfg['pool_dir']}")
            ctx["ref_loss"] = by_cluster(self.loss_probes_full, np.array(hit["sums"]),
                                         np.array(hit["counts"]))
        if cfg.get("replay"):  # Exp 2: the source run's per-step examples, LRs and progress
            from curiosity.selectors.replay import find_source_run, load_source

            rp = cfg["replay"]
            ctx["replay_source"] = load_source(find_source_run(
                rp.get("source_root", "runs"), rp["source_exp"], rp["source_method"], self.seed))
            if cfg["method"].endswith("-clean"):  # decision 32.2: NOISE and REPEAT spread at random
                with open(os.path.join(cfg["pool_dir"], "manifest.json")) as f:
                    cid = json.load(f)["cluster_ids"]
                ctx["planted_clusters"] = [int(cid["noise"]), int(cid["repeat"])]
        tcfg = cfg.get("teacher") or {}  # Exp 3 teachers
        if cfg["method"] == "t-excess":
            tkey = onetime.tokens_hash(self.loss_probes_full, {"max_len": cfg["max_len"],
                                                               "precision": tcfg["excess_precision"]})
            hit = onetime.load("probe_loss_teacher", tcfg["excess_model"], tkey)
            if hit is None:
                raise RuntimeError("teacher probe losses missing: run scripts/one_time_teacher.py "
                                   f"--pool-dir {cfg['pool_dir']} --precision {tcfg['excess_precision']}")
            ctx["teacher_loss"] = by_cluster(self.loss_probes_full, np.array(hit["sums"]),
                                             np.array(hit["counts"]))
        if cfg["method"] == "t-learn":
            ctx["cluster_pca"] = np.load(os.path.join(cfg["pool_dir"], "cluster_features.npz"))["pca"]
        if cfg["method"] in ("t-llm", "t-llm-blind"):
            from curiosity.selectors.judge import Judge
            from curiosity.selectors.teachers_llm import load_descriptions

            ctx["judge"] = Judge(tcfg["judge_model"], tcfg["judge_precision"])
            ctx["cluster_descriptions"] = load_descriptions(cfg["pool_dir"], tcfg["judge_model"])
        if cfg["method"] in ("mid-ppl", "order-easy-to-hard", "order-easy-to-hard-clean",
                             "order-hard-to-easy-clean"):
            pkey = onetime.tokens_hash(self.pool, {"max_len": cfg["max_len"]})
            hit = onetime.load("pool_loss_base", cfg["model"], pkey)
            if hit is None:
                raise RuntimeError("pool scores missing: run scripts/one_time_pool_scores.py "
                                   f"--pool-dir {cfg['pool_dir']}")
            ctx["pool_loss"] = np.array(hit["sums"]) / np.maximum(np.array(hit["counts"]), 1)
        return ctx

    # ---------- measurements ----------
    def _losses(self, data: TokenizedSet, category: str, item: str | None = None):
        """Per-example losses; round-0 items come from the one-time cache when allowed."""
        use_cache = item is not None and not self.fast
        if use_cache:
            key = onetime.tokens_hash(data, {"max_len": self.cfg["max_len"]})
            hit = onetime.load(item, self.cfg["model"], key)
            if hit is not None:
                return np.array(hit["sums"]), np.array(hit["counts"])
        tokens = int(data.n_tokens.sum())
        flops = forward_flops(self.n_mm, tokens)
        t0 = self.acct.gpu_s.get(category, 0.0)
        with self.acct.timer(category):
            s, c = measure_losses(self.model, data, self.cfg["eval"]["microbatch_tokens"],
                                  self.pad_id)
        self.acct.add(category, flops, tokens)
        if use_cache:
            onetime.save(item, self.cfg["model"], key,
                         {"sums": s.tolist(), "counts": c.tolist(), "ids": data.ids,
                          "flops": flops, "gpu_s": self.acct.gpu_s[category] - t0,
                          "tokens": tokens, "n_examples": len(data)},
                         used_by=("round-0 probe losses: all score-based methods, STATIC-E2H, "
                                  "T-LEARN; logging for RAND/MID-PPL" if item.startswith("probe")
                                  else "round-0 target loss (logging), all runs"))
        return s, c

    def _losses_with_wc(self, category: str, P: TokenizedSet | None = None):
        """Probe losses plus WC numbers per cluster (PLAN §4). The 4 WC probes of each
        cluster get a forward pass with gradients (which also gives their probe loss) and
        a backward pass; only the backward is extra. The other loss probes are measured
        without gradients. The optimizer state is not touched. `P`: the probes to measure
        (default all; T-LEARN passes the clusters it probes this round)."""
        P = self.probes if P is None else P
        wcmask = P.frame["wc_probe"].to_numpy()
        s, c = np.zeros(len(P)), np.zeros(len(P))
        rest_idx = np.nonzero(~wcmask)[0]
        if len(rest_idx):
            rest = P.subset(~wcmask)
            tok = int(rest.n_tokens.sum())
            with self.acct.timer(category):
                s[rest_idx], c[rest_idx] = measure_losses(
                    self.model, rest, self.cfg["eval"]["microbatch_tokens"], self.pad_id)
            self.acct.add(category, forward_flops(self.n_mm, tok), tok)
        wc_cat = "wc_backward" if self.selector.needs_wc else "logging"
        lr = self.opt.param_groups[0]["lr"]
        wc = {}
        self.model.eval()
        for cl in np.unique(P.clusters):
            idx = np.nonzero(wcmask & (P.clusters == cl))[0]
            if self.cfg["mode"] == "full":  # M5; the LoRA path below is unchanged
                tok = int(P.n_tokens[idx].sum())
                wc[int(cl)] = self._wc_cluster_full(P, idx, s, c, category, wc_cat, lr)
                self.acct.add(category, forward_flops(self.n_mm, tok), tok)
                self.acct.add(wc_cat, backward_flops(self.n_mm, tok, self.cfg["mode"]), tok)
                continue
            ids, mask, lab = collate([P.input_ids[i] for i in idx], [P.labels[i] for i in idx],
                                     self.pad_id)
            tok = int(P.n_tokens[idx].sum())
            with self.acct.timer(category):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses, _ = token_losses(self.model, ids, mask, lab)
                tmask = lab[:, 1:] != -100
                full = torch.zeros(tmask.shape, device=losses.device)
                full[tmask] = losses.detach()
                s[idx], c[idx] = full.sum(1).cpu().numpy(), tmask.sum(1).cpu().numpy()
            self.acct.add(category, forward_flops(self.n_mm, tok), tok)
            with self.acct.timer(wc_cat):
                (losses.sum() / losses.numel()).backward()
                wc[int(cl)] = wc_numbers(self.model, self.opt, lr)
                self.model.zero_grad(set_to_none=True)
            self.acct.add(wc_cat, backward_flops(self.n_mm, tok, self.cfg["mode"]), tok)
        return s, c, wc

    def _wc_cluster_full(self, P: TokenizedSet, idx: np.ndarray, s: np.ndarray, c: np.ndarray,
                         category: str, wc_cat: str, lr: float) -> dict:
        """Full FT (M5): one cluster's WC probes, run like a training step without the update.

        In one batch with gradients they don't fit in 24 GB next to the fp32 weights and the
        optimizer states. So they go through in the training micro-batches, in train mode
        (HF applies gradient checkpointing only there; OLMo 2 has no dropout, so the outputs
        are the same as in eval mode). Each micro-batch's backward uses (sum of its token
        losses) / (the cluster's WC-probe tokens), so the accumulated gradient is that of the
        mean loss over all the cluster's WC-probe tokens, as in the one-batch path.
        FlashAttention is excluded here (forward and the checkpointed recompute): under bf16 it
        gives far-off gradients for the embeddings and layer-0 attention on some examples, and
        a micro-batch can hold a single probe, which PyTorch would send to it. The one-batch
        path always has a padded batch, which gets the memory-efficient kernel
        (scripts/bf16_grad_check.py; Dec 4). Fills the probes' loss sums `s` and token counts
        `c`; returns the WC numbers."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        no_flash = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

        n_tok = sum(int((np.asarray(P.labels[i][1:]) != -100).sum()) for i in idx)
        seen = 0
        self.model.train()
        for g in pack_microbatches([int(P.n_tokens[i]) for i in idx],
                                   self.cfg["optim"]["microbatch_tokens"]):
            sel = idx[np.asarray(g)]
            ids, mask, lab = collate([P.input_ids[i] for i in sel], [P.labels[i] for i in sel],
                                     self.pad_id)
            with self.acct.timer(category), sdpa_kernel(no_flash):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses, _ = token_losses(self.model, ids, mask, lab)
                tmask = lab[:, 1:] != -100
                full = torch.zeros(tmask.shape, device=losses.device)
                full[tmask] = losses.detach()
                s[sel], c[sel] = full.sum(1).cpu().numpy(), tmask.sum(1).cpu().numpy()
            with self.acct.timer(wc_cat), sdpa_kernel(no_flash):
                (losses.sum() / n_tok).backward()
            seen += losses.numel()
            del losses, full
        assert seen == n_tok, (seen, n_tok)
        self.model.eval()
        with self.acct.timer(wc_cat):
            out = wc_numbers(self.model, self.opt, lr)
            self.model.zero_grad(set_to_none=True)
        return out

    def _selector_costs(self, r: int, sc: dict | None) -> None:
        """Charge the selector's own work (teachers) and log what a teacher decided."""
        rec = {"round": r, **(sc.get("log", {}) if sc else {})}
        for cat, v in self.selector.pop_costs().items():
            if cat.startswith("_"):
                rec[cat[1:]] = v
            else:
                flops, tokens, gpu_s = v
                self.acct.add(cat, flops, tokens)
                self.acct.gpu_s[cat] += gpu_s
                rec[f"{cat}_flops"], rec[f"{cat}_gpu_s"] = flops, gpu_s
        if len(rec) > 1:
            self.log.log("teacher", rec)

    def _solve_rates(self, r: int, final: bool) -> dict[int, float]:
        """Exp 1b solve rates (train/solve.py). Round 0 is the base model (LoRA's B starts
        at zero), the same in every run, so it comes from the one-time cache. Rounds 1..R
        are charged as `generation`; the end-of-run measurement is logging only. Only the
        generation is GPU-timed; answer checking runs on the CPU afterwards."""
        cat = "one_time" if r == 0 else ("logging" if final else "generation")
        use_cache = r == 0 and not self.fast
        key = self.solve.key()
        hit = onetime.load("solve_round0", self.cfg["model"], key) if use_cache else None
        if hit is not None:
            passed, replies = np.array(hit["passed"], dtype=bool), hit["replies"]
        else:
            torch.cuda.empty_cache()
            t0 = self.acct.gpu_s.get(cat, 0.0)
            with self.acct.timer(cat):
                replies, st = generate_replies(self.model, self.tok, self.solve)
            tokens = st["prompt_tokens"] + st["generated_tokens"]
            flops = generation_flops(self.n_mm, st["prompt_tokens"], st["generated_tokens"])
            self.acct.add(cat, flops, tokens)
            passed = check_all(self.solve, replies)
            if use_cache:
                onetime.save("solve_round0", self.cfg["model"], key,
                             {"passed": passed.tolist(), "replies": replies, "ids": self.solve.ids,
                              "flops": flops, "gpu_s": self.acct.gpu_s[cat] - t0, "tokens": tokens,
                              "n_examples": len(self.solve)},
                             used_by="round-0 solve rates: LP-solve, GOLD-solve (Exp 1b)")
        for i, (pid, cl, ok, y) in enumerate(zip(self.solve.ids, self.solve.clusters, passed, replies)):
            self.log.log("solve", {"round": r, "final": final, "id": pid, "cluster": int(cl),
                                   "kind": self.solve.kinds[i], "passed": bool(ok), "reply": y})
        return rates_by_cluster(self.solve, passed)

    def measure(self, r: int, final: bool = False) -> dict:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cat = "one_time" if r == 0 else ("logging" if final else self.probe_cat)
        wc = None
        sub = None if (r == 0 or final) else self.selector.clusters_to_probe(r)
        P = self.probes if sub is None else self.probes.subset(np.isin(self.probes.clusters, sub))
        if r > 0 and not final and (self.selector.needs_wc or self.cfg["wc_logging"]):
            s, c, wc = self._losses_with_wc(cat, P)
        else:
            s, c = self._losses(P, cat, "probe_loss_round0" if r == 0 else None)
        pl = by_cluster(P, s, c)
        stats = {"probe_loss": pl, "wc": wc}
        solve = None
        if self.selector.needs_solve:
            solve = self._solve_rates(r, final)
            stats["solve_rate"] = solve
        sc = None if final else self.selector.score_round(r, stats)
        self._selector_costs(r, sc)
        clusters = list(pl) if sub is None or sc is None else list(range(len(sc["p"])))
        for cl in clusters:
            rec = {"round": r, "final": final, "cluster": cl, "probe_loss": pl.get(cl),
                   "logging_only": final or not self.selector.uses_rounds,
                   "charged_flops": self.acct.charged()}
            if sc is not None:
                rec.update(raw_score=float(sc["raw"][cl]), rank_score=float(sc["rank"][cl]),
                           p=float(sc["p"][cl]), active=bool(sc["active"][cl]))
            if sub is not None:
                rec["probed"] = cl in pl
            if wc is not None and cl in wc:
                rec.update(wc[cl])
            if solve is not None and cl in solve:
                rec["solve_rate"] = solve[cl]
            self.log.log("scores", rec)
        ev = self.evalset if final else self.eval_round
        es, ec = self._losses(ev, "logging", "eval_loss_round0" if r == 0 else None)
        rec = {"round": r, "final": final, "task": "target_loss",
               "charged_flops": self.acct.charged(), "frac_budget": self.acct.charged() / self.F,
               "split": self.cfg["eval"]["split"],
               "subset": "full" if final else "round_subset", "n": len(ev),
               "target_loss": float(es.sum() / ec.sum()), "per_cluster": by_cluster(ev, es, ec)}
        self.log.log("eval", rec)
        self.log.log("compute", {"round": r, "final": final, **self.acct.summary()})
        self.peaks["measure"] = max(self.peaks.get("measure", 0.0),
                                    torch.cuda.max_memory_allocated() / 1e9)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        return rec

    def generation_evals(self) -> dict:
        """End-of-run generation evals (eval/suite.py tiers) with the HF or vLLM backend.
        With vLLM, the model is freed first and the saved adapter is merged into the base
        model in a temporary directory (deleted afterwards)."""
        from curiosity.eval.runner import cleanup, evaluate, merge_lora

        e = self.cfg["eval"]
        if not e["tier"]:
            return {}
        tier = "smoke" if self.fast else e["tier"]
        torch.cuda.empty_cache()
        gen_path = os.path.join(self.path, f"generations_{tier}.jsonl")
        if e["backend"] == "vllm" and self.cfg["mode"] == "full":  # M5: the saved bf16 model
            del self.model, self.opt, self.params
            torch.cuda.empty_cache()
            results, stats = evaluate(tier, self.cfg["pool_dir"], self.tok, "vllm",
                                      model_dir=os.path.join(self.path, "final"),
                                      generations_path=gen_path)
        elif e["backend"] == "vllm":
            adapter = os.path.join(self.path, "final")
            del self.model, self.opt, self.params
            torch.cuda.empty_cache()
            merged = merge_lora(self.cfg["model"], adapter, self.cfg["tokenizer"])
            try:
                results, stats = evaluate(tier, self.cfg["pool_dir"], self.tok, "vllm",
                                          model_dir=merged, generations_path=gen_path)
            finally:
                cleanup(merged)
        else:
            results, stats = evaluate(tier, self.cfg["pool_dir"], self.tok, "hf",
                                      model=self.model, generations_path=gen_path)
        self.acct.add("logging", generation_flops(self.n_mm, stats["prompt_tokens"],
                                                  stats["generated_tokens"]),
                      stats["prompt_tokens"] + stats["generated_tokens"])
        self.acct.gpu_s["logging"] += stats["seconds"]
        out = {}
        for task, res in results.items():
            self.log.log("eval", {"task": task, "final": True, "tier": tier,
                                  "backend": e["backend"], **res})
            out[task] = res["score"]
        self.log.log("eval", {"task": "generation_stats", "tier": tier, **stats})
        return out

    # ---------- checkpoint / resume ----------
    def save_ckpt(self) -> None:
        d = os.path.join(self.path, "ckpt")
        os.makedirs(d, exist_ok=True)
        trainable = {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}
        torch.save(trainable, os.path.join(d, "trainable.pt"))
        torch.save(self.opt.state_dict(), os.path.join(d, "optim.pt"))
        torch.save({"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
                    "numpy": np.random.get_state()}, os.path.join(d, "rng.pt"))
        state = {"step": self.step, "n_examples": self.n_examples, "next_round": self.next_round,
                 "selector": self.selector.state_dict(), "acct": self.acct.state_dict(),
                 "lines": dict(self.log.lines), "peaks": self.peaks,
                 "elapsed_s": time.time() - self.t0}
        tmp = os.path.join(d, "state.json.tmp")
        with open(tmp, "w") as f:
            json.dump(state, f)
        os.replace(tmp, os.path.join(d, "state.json"))  # the checkpoint is complete once this exists

    def load_ckpt(self) -> None:
        d = os.path.join(self.path, "ckpt")
        with open(os.path.join(d, "state.json")) as f:
            state = json.load(f)
        trainable = torch.load(os.path.join(d, "trainable.pt"), weights_only=True)
        named = dict(self.model.named_parameters())
        with torch.no_grad():
            for n, t in trainable.items():
                named[n].copy_(t)
        self.opt.load_state_dict(torch.load(os.path.join(d, "optim.pt"), weights_only=True))
        rng = torch.load(os.path.join(d, "rng.pt"), weights_only=False)
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        self.selector.load_state_dict(state["selector"])
        self.acct.load_state_dict(state["acct"])
        self.step, self.n_examples = state["step"], state["n_examples"]
        self.next_round, self.peaks = state["next_round"], state["peaks"]
        self.t0 -= state["elapsed_s"]
        for stream, n in state["lines"].items():
            self.log.truncate(stream, n)

    def progress(self) -> float:
        """Fraction of the budget used. Primary mode ("flops"): charged FLOPs / F, so
        selection overhead counts. Secondary mode ("examples"): examples trained / the data
        budget, with overhead reported separately (PLAN §8.2). The LR schedule and the
        scoring rounds follow this fraction."""
        if self.cfg["budget"]["mode"] == "examples":
            return self.n_examples / self.cfg["budget"]["examples"]
        if self.cfg["budget"]["mode"] == "replay":  # Exp 2: the source run's progress
            return self.selector.progress_after(self.step)
        return self.acct.charged() / self.F

    # ---------- main loop ----------
    def train(self, resume: bool) -> None:
        o = self.cfg["optim"]
        self.t0 = time.time()
        if resume:
            self.load_ckpt()
            self.log.log("metrics", {"event": "resumed", "step": self.step})
        else:
            self.log.write_json("env.json", self.env)
            self.log.write_yaml("config.yaml", {**self.cfg, "seed": self.seed,
                                                "resolved": self.resolved})
            self.measure(0)
        stop_after = self.cfg.get("debug_stop_after_round")
        by_examples = self.cfg["budget"]["mode"] == "examples"
        replay = self.cfg["budget"]["mode"] == "replay"
        while True:
            frac = self.progress()
            if frac >= 1.0:
                break
            if replay:  # Exp 2: the source run's per-step LR (or the constant-LR arm)
                lr = self.selector.lr_at_step(self.step)
            else:
                lr = lr_at(frac, o["lr"], o["warmup_frac"], o["final_lr_frac"])
            for g in self.opt.param_groups:
                g["lr"] = lr
            self.selector.progress = frac
            cand = self.selector.select(o["batch_size"])
            keep, used = [], 0.0
            if replay:  # Exp 2: exactly the source's step, whatever its cost
                keep = list(cand)
                used = sum(train_flops(self.n_mm, int(self.pool.n_tokens[i]), self.cfg["mode"])
                           for i in keep)
            elif by_examples:  # secondary budget: exactly N examples, overhead not counted
                keep = cand[: self.cfg["budget"]["examples"] - self.n_examples]
                used = sum(train_flops(self.n_mm, int(self.pool.n_tokens[i]), self.cfg["mode"])
                           for i in keep)
            else:  # primary budget: stop when charged FLOPs reach F
                remaining = self.F - self.acct.charged()
                for i in cand:
                    f = train_flops(self.n_mm, int(self.pool.n_tokens[i]), self.cfg["mode"])
                    if used + f > remaining:
                        break
                    keep.append(i)
                    used += f
            if not keep:
                break
            self.selector.update(keep)
            with self.acct.timer("train"):
                loss, gnorm = train_step(self.model, self.opt, self.params, self.pool, keep,
                                         o["microbatch_tokens"], o["grad_clip"], self.pad_id)
            if not math.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss} at step {self.step}")
            ntok = int(sum(self.pool.n_tokens[i] for i in keep))
            self.acct.add("train", used, ntok)
            self.n_examples += len(keep)
            self.log.log("selection", {"step": self.step, "ids": [self.pool.ids[i] for i in keep],
                                       "clusters": [int(self.pool.clusters[i]) for i in keep]})
            self.log.log("metrics", {
                "step": self.step, "loss": loss, "grad_norm": gnorm, "lr": lr,
                "n_examples": len(keep), "tokens": ntok, "charged_flops": self.acct.charged(),
                "frac_budget": self.acct.charged() / self.F, "progress": self.progress(),
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                "elapsed_s": time.time() - self.t0})
            self.peaks["train"] = max(self.peaks.get("train", 0.0),
                                      torch.cuda.max_memory_allocated() / 1e9)
            self.step += 1
            R = self.cfg["rounds"]
            while self.next_round <= R and self.progress() >= self.next_round / (R + 1):
                self.measure(self.next_round)
                self.next_round += 1
                self.save_ckpt()
                if stop_after is not None and self.next_round - 1 >= stop_after:
                    raise SimulatedCrash(f"stopped after round {stop_after}")

    def finish(self) -> dict:
        o = self.cfg["optim"]
        final = self.measure(self.cfg["rounds"] + 1, final=True)
        if self.cfg.get("save_final") or self.cfg["eval"]["backend"] == "vllm":
            if self.cfg["mode"] == "full":  # M5: a bf16 copy (the weights in memory stay fp32)
                out = os.path.join(self.path, "final")
                self.model.save_pretrained(out, state_dict={k: v.to(torch.bfloat16)
                                                            for k, v in self.model.state_dict().items()})
                self.tok.save_pretrained(out)
            else:
                self.model.save_pretrained(os.path.join(self.path, "final"))
        gen = self.generation_evals()
        summary = {
            "steps": self.step, "examples_trained": self.n_examples, "budget_flops": self.F,
            "charged_flops": self.acct.charged(),
            "charged_over_budget": self.acct.charged() / self.F,
            "final_lr": (self.selector.lr_at_step(self.step - 1)
                         if self.cfg["budget"]["mode"] == "replay" else
                         lr_at(min(self.progress(), 1.0), o["lr"], o["warmup_frac"],
                               o["final_lr_frac"])),
            "budget_mode": self.cfg["budget"]["mode"],
            "final_target_loss": final["target_loss"], "generation_evals": gen,
            "peak_mem_gb": self.peaks, "wall_clock_s": time.time() - self.t0,
            "compute": self.acct.summary(),
        }
        self.log.write_json("summary.json", summary)
        self.log.close()
        shutil.rmtree(os.path.join(self.path, "ckpt"), ignore_errors=True)  # keep only finals
        return summary


def run(cfg: dict, seed: int) -> str:
    """Run (or resume, or skip if finished) one (exp, method, seed)."""
    root = cfg["runs_root"]
    path = find_existing_run(root, cfg["exp"], cfg["method"], seed)
    if path and cfg.get("fast_dev") and os.path.exists(os.path.join(path, "summary.json")):
        shutil.rmtree(path)  # finished smoke tests are disposable; crashed ones still resume
        path = None
    resume = False
    if path and os.path.exists(os.path.join(path, "summary.json")):
        print(f"already finished: {path}")
        return path
    if path and os.path.exists(os.path.join(path, "ckpt", "state.json")):
        resume = True
    elif path:  # crashed before its first checkpoint: keep it for the record, start fresh
        os.makedirs(os.path.join(root, "crashed"), exist_ok=True)
        os.replace(path, os.path.join(root, "crashed", f"{os.path.basename(path)}_{int(time.time())}"))
        path = None
    path = path or os.path.join(root, run_dir_name(cfg["exp"], cfg["method"], seed))
    r = Run(cfg, seed, path)
    r.setup()
    r.train(resume)
    r.finish()
    return path
