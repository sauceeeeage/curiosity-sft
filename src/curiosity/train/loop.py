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
    budget_flops,
    forward_flops,
    generation_flops,
    matmul_params,
    train_flops,
)
from curiosity.data.dataset import TokenizedSet, load_split
from curiosity.eval.tasks import eval_code, eval_math
from curiosity.runlog import RunLog, environment, find_existing_run, run_dir_name
from curiosity.selectors.registry import make_selector
from curiosity.train.batching import collate, pack_microbatches
from curiosity.train.losses import per_example_loss_sums, token_losses
from curiosity.train.model import load_learner, precision_info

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
        ev = load_split(cfg["pool_dir"], "eval", tok)
        self.evalset, self.eval_round = ev, ev.subset(ev.frame["round_subset"].to_numpy())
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
        self.opt = torch.optim.AdamW(self.params, lr=o["lr"], betas=tuple(o["betas"]),
                                     eps=o["eps"], weight_decay=o["weight_decay"], fused=True)
        self.n_mm = matmul_params(self.model)
        mean_tokens = float(self.pool.n_tokens.mean())
        self.F = budget_flops(self.n_mm, cfg["budget"]["examples"], mean_tokens, cfg["mode"])
        self.selector = make_selector(cfg["method"], cfg)
        self.selector.init(self.pool, np.random.default_rng(self.seed))
        self.acct = Accountant()
        self.probe_cat = "probe" if self.selector.uses_rounds else "logging"
        self.step, self.n_examples, self.next_round = 0, 0, 1
        self.resolved = {"matmul_params": self.n_mm, "pool_size": len(self.pool),
                         "pool_mean_tokens": mean_tokens, "budget_flops": self.F,
                         "n_loss_probes": len(self.probes), "n_eval": len(self.evalset),
                         "n_eval_round": len(self.eval_round)}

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

    def measure(self, r: int, final: bool = False) -> dict:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cat = "one_time" if r == 0 else ("logging" if final else self.probe_cat)
        s, c = self._losses(self.probes, cat, "probe_loss_round0" if r == 0 else None)
        pl = by_cluster(self.probes, s, c)
        sc = None if final else self.selector.score_round(r, {"probe_loss": pl})
        for cl, v in pl.items():
            rec = {"round": r, "final": final, "cluster": cl, "probe_loss": v,
                   "logging_only": final or not self.selector.uses_rounds,
                   "charged_flops": self.acct.charged()}
            if sc is not None:
                rec.update(raw_score=float(sc["raw"][cl]), rank_score=float(sc["rank"][cl]),
                           p=float(sc["p"][cl]), active=bool(sc["active"][cl]))
            self.log.log("scores", rec)
        ev = self.evalset if final else self.eval_round
        es, ec = self._losses(ev, "logging", "eval_loss_round0" if r == 0 else None)
        rec = {"round": r, "final": final, "task": "target_loss",
               "charged_flops": self.acct.charged(), "frac_budget": self.acct.charged() / self.F,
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
        e = self.cfg["eval"]
        n_gsm, n_kod = e["gsm8k_n"], e["kodcode_n"]
        if self.fast:
            n_gsm, n_kod = self.fast["gsm8k_n"], self.fast["kodcode_n"]
        out = {}
        torch.cuda.empty_cache()
        self.model.eval()
        gsm = pd.read_parquet(os.path.join(self.cfg["pool_dir"], "gsm8k_dev.parquet")).head(n_gsm)
        kod = pd.read_parquet(os.path.join(self.cfg["pool_dir"], "kodcode_heldout.parquet")).head(n_kod)
        tasks = []
        if n_gsm > 0:
            tasks.append("gsm8k_dev")
        if n_kod > 0:
            tasks.append("kodcode_heldout")
        for name, fn in [("gsm8k_dev", lambda: eval_math(self.model, self.tok, gsm["question"].tolist(),
                                                         gsm["answer_final"].tolist(),
                                                         e["max_new_tokens_math"], e["gen_batch_size"])),
                         ("kodcode_heldout", lambda: eval_code(self.model, self.tok, kod,
                                                               e["max_new_tokens_code"],
                                                               e["gen_batch_size"]))]:
            if name not in tasks:
                continue
            with self.acct.timer("logging"):
                res = fn()
            g = res["generation"]
            self.acct.add("logging", generation_flops(self.n_mm, g["prompt_tokens"],
                                                      g["generated_tokens"]),
                          g["prompt_tokens"] + g["generated_tokens"])
            score = res.get("accuracy", res.get("pass_rate"))
            self.log.log("eval", {"task": name, "final": True, "n": res["n"], "score": score,
                                  **{k: v for k, v in res.items() if k not in ("n",)}})
            out[name] = score
        torch.cuda.empty_cache()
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
        while True:
            frac = self.acct.charged() / self.F
            if frac >= 1.0:
                break
            lr = lr_at(frac, o["lr"], o["warmup_frac"], o["final_lr_frac"])
            for g in self.opt.param_groups:
                g["lr"] = lr
            cand = self.selector.select(o["batch_size"])
            remaining = self.F - self.acct.charged()
            keep, used = [], 0.0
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
                "frac_budget": self.acct.charged() / self.F,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                "elapsed_s": time.time() - self.t0})
            self.peaks["train"] = max(self.peaks.get("train", 0.0),
                                      torch.cuda.max_memory_allocated() / 1e9)
            self.step += 1
            R = self.cfg["rounds"]
            while self.next_round <= R and self.acct.charged() >= self.next_round / (R + 1) * self.F:
                self.measure(self.next_round)
                self.next_round += 1
                self.save_ckpt()
                if stop_after is not None and self.next_round - 1 >= stop_after:
                    raise SimulatedCrash(f"stopped after round {stop_after}")

    def finish(self) -> dict:
        o = self.cfg["optim"]
        final = self.measure(self.cfg["rounds"] + 1, final=True)
        gen = self.generation_evals()
        if self.cfg.get("save_final"):
            self.model.save_pretrained(os.path.join(self.path, "final"))
        summary = {
            "steps": self.step, "examples_trained": self.n_examples, "budget_flops": self.F,
            "charged_flops": self.acct.charged(),
            "charged_over_budget": self.acct.charged() / self.F,
            "final_lr": lr_at(self.acct.charged() / self.F, o["lr"], o["warmup_frac"],
                              o["final_lr_frac"]),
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
