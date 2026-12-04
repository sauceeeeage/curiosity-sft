"""Exp 2, order replay (PLAN §11, RQ2): retrain from the base model on exactly the examples
an Exp 1a run of the best measure trained on, in a different order.

The source is the Exp 1a run of `replay.source_method` with the same seed. Its examples
(selection.jsonl) are put in one list, step after step, then reordered:
- original: unchanged (a replication check: it should reproduce the source run),
- shuffled: a random permutation (seeded by the run seed),
- reversed: last example first,
- easy-to-hard: by the base model's loss on each example (MID-PPL's one-time scores),
  lowest first.
Added after M6 (decision 32.2), so that a sorted order doesn't also push the planted junk
to one end of training:
- easy-to-hard-clean: the real examples sorted by base-model loss, lowest first, and the
  planted NOISE and REPEAT examples at random positions (seeded by the run seed),
- hard-to-easy-clean: the same, highest loss first.
The list is cut back into steps of the source's step sizes, so every order has the same
number of steps with the same number of examples per step.

Learning rate: by default each step gets the learning rate the source used at that step
(metrics.jsonl). The constant-LR arm (`replay.lr: constant`, decision 29.7) keeps the
source's 3% warmup and then holds one learning rate: the mean of the source's per-step
learning rates. (The warmup ramps to that mean, so the summed step size is ~1.5% below
the source's.)

Scoring rounds (target-loss measurements, logging only) happen after the same steps as
in the source: the replay reports the source's training progress for each step.
There is no selection overhead, so all four orders cost the same by construction.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from curiosity.selectors.base import Selector

ORDERS = ("original", "shuffled", "reversed", "easy-to-hard", "easy-to-hard-clean", "hard-to-easy-clean")
SORTED = ("easy-to-hard", "easy-to-hard-clean", "hard-to-easy-clean")  # need base-model losses


def find_source_run(runs_root: str, exp: str, method: str, seed: int) -> str:
    hits = [d for d in sorted(glob.glob(os.path.join(runs_root, f"*_{exp}_{method}_s{seed}")))
            if os.path.exists(os.path.join(d, "summary.json"))]
    if not hits:
        raise FileNotFoundError(f"no finished {exp} run of {method} with seed {seed} in {runs_root}")
    return hits[-1]


def load_source(run_dir: str) -> dict:
    """Per-step example ids, learning rates and progress-after-step of a finished run."""
    with open(os.path.join(run_dir, "selection.jsonl")) as f:
        steps = [json.loads(line)["ids"] for line in f]
    with open(os.path.join(run_dir, "metrics.jsonl")) as f:
        met = [m for m in map(json.loads, f) if "loss" in m]
    assert [m["step"] for m in met] == list(range(len(steps))), "selection/metrics mismatch"
    return {"dir": run_dir, "steps": steps, "lr": [m["lr"] for m in met],
            "progress": [m["progress"] for m in met]}


def reorder(steps: list[list[str]], order: str, rng: np.random.Generator,
            difficulty: dict[str, float] | None = None,
            planted: set[str] | None = None) -> list[list[str]]:
    flat = [i for s in steps for i in s]
    if order == "original":
        new = flat
    elif order == "shuffled":
        new = [flat[j] for j in rng.permutation(len(flat))]
    elif order == "reversed":
        new = flat[::-1]
    elif order == "easy-to-hard":
        new = sorted(flat, key=lambda i: difficulty[i])  # stable: ties keep source order
    elif order in ("easy-to-hard-clean", "hard-to-easy-clean"):
        sign = 1.0 if order == "easy-to-hard-clean" else -1.0
        real = sorted((i for i in flat if i not in planted), key=lambda i: sign * difficulty[i])
        junk = [i for i in flat if i in planted]
        junk = [junk[j] for j in rng.permutation(len(junk))]
        slot = np.zeros(len(flat), bool)  # the positions that get a planted example
        slot[rng.choice(len(flat), size=len(junk), replace=False)] = True
        it_real, it_junk = iter(real), iter(junk)
        new = [next(it_junk) if s else next(it_real) for s in slot]
    else:
        raise ValueError(f"unknown order {order!r}")
    out, pos = [], 0
    for s in steps:
        out.append(new[pos:pos + len(s)])
        pos += len(s)
    return out


class Replay(Selector):
    uses_rounds = False

    def __init__(self, order: str, lr_mode: str = "source", warmup_frac: float = 0.03):
        if order not in ORDERS or lr_mode not in ("source", "constant"):
            raise ValueError((order, lr_mode))
        self.order, self.lr_mode, self.warmup = order, lr_mode, warmup_frac
        self.name = f"order-{order}"

    def prepare(self, ctx: dict) -> None:
        src = ctx["replay_source"]
        index = {i: k for k, i in enumerate(self.pool.ids)}
        diff = planted = None
        if self.order in SORTED:
            diff = {i: float(ctx["pool_loss"][index[i]]) for s in src["steps"] for i in s}
        if self.order.endswith("-clean"):
            pc = set(ctx["planted_clusters"])
            planted = {i for s in src["steps"] for i in s if int(self.pool.clusters[index[i]]) in pc}
        self.steps = [[index[i] for i in s]
                      for s in reorder(src["steps"], self.order, self.rng, diff, planted)]
        self.lrs = list(src["lr"])
        if self.lr_mode == "constant":
            # same warmup as the source (the loop's lr_at, on the progress before each
            # step), then hold the mean of the source's learning rates
            c = float(np.mean(src["lr"]))
            before = [0.0] + list(src["progress"])[:-1]
            self.lrs = [c * max(f, 1e-3) / self.warmup if f < self.warmup else c for f in before]
        self.src_progress = list(src["progress"])
        self.source_dir = src["dir"]
        self.pos = 0

    def select(self, n: int) -> list[int]:
        """The next step's examples (exactly the source's step size; `n` is ignored)."""
        if self.pos >= len(self.steps):
            return []
        out = self.steps[self.pos]
        self.pos += 1
        return out

    def lr_at_step(self, step: int) -> float:
        return self.lrs[min(step, len(self.lrs) - 1)]

    def progress_after(self, n_steps: int) -> float:
        """The source's training progress after `n_steps` steps (rounds fire at the same steps)."""
        return 0.0 if n_steps == 0 else self.src_progress[min(n_steps, len(self.src_progress)) - 1]

    def state_dict(self) -> dict:
        return {**super().state_dict(), "pos": self.pos}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.pos = d["pos"]
