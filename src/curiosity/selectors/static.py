"""Selectors with no per-run selection overhead (PLAN §6 + STATUS decision 19).

- UNIF: uniform over (active) clusters, a random unused example within the cluster.
  Separates "curiosity" from plain cluster balancing.
- MID-PPL (Marion et al., 2023): every pool example is scored once by the base model's
  response loss (one-time cache). Keep the middle band: examples ordered by how close
  their loss rank is to the median, added until their training FLOPs cover the budget F.
  Train on them in a random (seeded) order.
- STATIC-E2H: a fixed easy→hard curriculum over clusters. Clusters are ranked once by the
  base model's round-0 probe loss (easiest = percentile 0, hardest = 1). As training
  progresses (fraction of F used), the sampling weight slides from easy to hard:
      weight_c ∝ exp(−(percentile_c − progress)² / (2 · 0.15²)),
  then ε uniform is mixed in. NOISE has the highest base loss, so this walks into it
  near the end of the run; that is expected (PLAN §6), not a bug.
"""

from __future__ import annotations

import numpy as np

from curiosity.selectors.base import ClusterSampler, Selector


class Unif(Selector):
    name = "unif"
    uses_rounds = False

    def init(self, pool, rng):
        super().init(pool, rng)
        self.n_clusters = int(pool.clusters.max()) + 1
        self.sampler = ClusterSampler(pool.clusters, self.n_clusters, rng)

    def sampling_probs(self):
        act = self.sampler.active()
        return act / act.sum()

    def select(self, n):
        return self.sampler.draw(self.sampling_probs(), n)

    def state_dict(self):
        return {**super().state_dict(), "sampler": self.sampler.state_dict()}

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.sampler.load_state_dict(d["sampler"])


def middle_band(example_loss: np.ndarray, example_flops: np.ndarray, budget: float) -> np.ndarray:
    """Indices of the examples closest (in rank) to the median loss, added until their
    training FLOPs reach `budget`, plus one more so the band can't run dry before F."""
    n = len(example_loss)
    rank = np.argsort(np.argsort(example_loss, kind="stable"), kind="stable")
    order = np.argsort(np.abs(rank - (n - 1) / 2.0), kind="stable")
    cum = np.cumsum(example_flops[order])
    k = int(np.searchsorted(cum, budget)) + 2
    return order[:min(k, n)]


class MidPPL(Selector):
    name = "mid-ppl"
    uses_rounds = False

    def prepare(self, ctx: dict) -> None:
        self.band = middle_band(ctx["pool_loss"], ctx["example_flops"], ctx["F"])
        self.order = [int(i) for i in self.rng.permutation(self.band)]
        self.pos = 0

    def select(self, n):
        out = self.order[self.pos:self.pos + n]
        self.pos += len(out)
        return out

    def state_dict(self):
        return {**super().state_dict(), "pos": self.pos}

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.pos = d["pos"]


class StaticE2H(Selector):
    name = "static-e2h"
    uses_rounds = False
    width = 0.15

    def __init__(self, eps: float):
        self.eps = eps

    def init(self, pool, rng):
        super().init(pool, rng)
        self.n_clusters = int(pool.clusters.max()) + 1
        self.sampler = ClusterSampler(pool.clusters, self.n_clusters, rng)
        self.percentile = None

    def score_round(self, r, stats):
        if r == 0:  # rank clusters once by the cached base-model round-0 probe loss
            loss = np.array([stats["probe_loss"][c] for c in range(self.n_clusters)])
            rank = np.argsort(np.argsort(loss, kind="stable"), kind="stable")
            self.percentile = rank / max(self.n_clusters - 1, 1)
        return None

    def sampling_probs(self):
        act = self.sampler.active()
        w = np.exp(-((self.percentile - self.progress) ** 2) / (2 * self.width ** 2)) * act
        p = np.zeros(self.n_clusters)
        if w.sum() > 0:
            p = (1 - self.eps) * w / w.sum()
        return p + self.eps * act / act.sum()

    def select(self, n):
        return self.sampler.draw(self.sampling_probs(), n)

    def state_dict(self):
        return {**super().state_dict(), "sampler": self.sampler.state_dict(),
                "percentile": None if self.percentile is None else self.percentile.tolist()}

    def load_state_dict(self, d):
        super().load_state_dict(d)
        self.sampler.load_state_dict(d["sampler"])
        self.percentile = None if d["percentile"] is None else np.array(d["percentile"])
