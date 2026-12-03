"""Selector interface (PLAN §5, M1).

A selector decides which pool examples the learner trains on next.
- `init(pool, rng)`: called once with the tokenized pool and a seeded RNG.
- `prepare(ctx)`: run-level context (budget F, per-example FLOPs, one-time caches).
- `score_round(r, stats)`: called at each scoring round with that round's measurements
  (e.g. per-cluster probe losses); returns per-cluster raw scores for logging.
- `sampling_probs()`: current probabilities over clusters (None for selectors that
  don't sample by cluster, like RAND).
- `select(n)`: indices of the next n examples (each used at most once).
- `update(selected)`: told which examples were actually trained on.
- `state_dict()` / `load_state_dict()`: for checkpoint/resume.
"""

from __future__ import annotations

import numpy as np


class Selector:
    name = "base"
    uses_rounds = False  # True if it needs (charged) probe measurements each round
    needs_wc = False  # True if it scores with weight-change numbers (extra charged backward)
    needs_solve = False  # True if it scores with solve rates (charged generation; Exp 1b)
    progress = 0.0  # fraction of the budget F used so far; set by the loop before select()

    def init(self, pool, rng: np.random.Generator) -> None:
        self.pool = pool
        self.rng = rng

    def prepare(self, ctx: dict) -> None:
        """Called once after init with run-level context (F, per-example FLOPs, cached
        one-time results such as reference probe losses or pool scores)."""

    def score_round(self, r: int, stats: dict) -> dict | None:
        return None

    def sampling_probs(self) -> np.ndarray | None:
        return None

    def select(self, n: int) -> list[int]:
        raise NotImplementedError

    def update(self, selected: list[int]) -> None:
        pass

    def clusters_to_probe(self, r: int) -> list[int] | None:
        """Clusters to probe at round r (None = all). Only T-LEARN probes a subset."""
        return None

    def pop_costs(self) -> dict:
        """Charged work done by the selector itself since the last call (teachers only):
        {category: (flops, tokens, gpu_seconds)}; keys starting with "_" are logged only."""
        return {}

    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, d: dict) -> None:
        self.rng.bit_generator.state = d["rng"]


class ClusterSampler:
    """Mixed batches (PLAN §5.3): for each slot draw a cluster from p, then an unused
    example from that cluster. A cluster with no unused examples becomes inactive."""

    def __init__(self, clusters: np.ndarray, n_clusters: int, rng: np.random.Generator):
        self.n_clusters = n_clusters
        self.queues = {c: list(rng.permutation(np.nonzero(clusters == c)[0])) for c in range(n_clusters)}
        self.rng = rng

    def active(self) -> np.ndarray:
        return np.array([len(self.queues[c]) > 0 for c in range(self.n_clusters)])

    def draw(self, p: np.ndarray, n: int) -> list[int]:
        out = []
        for _ in range(n):
            act = self.active()
            if not act.any():
                break
            q = np.where(act, p, 0.0)
            q = q / q.sum() if q.sum() > 0 else act / act.sum()
            c = int(self.rng.choice(self.n_clusters, p=q))
            out.append(int(self.queues[c].pop(0)))
        return out

    def state_dict(self) -> dict:
        return {c: list(map(int, q)) for c, q in self.queues.items()}

    def load_state_dict(self, d: dict) -> None:
        self.queues = {int(c): list(q) for c, q in d.items()}
