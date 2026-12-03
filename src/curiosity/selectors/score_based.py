"""Score-based selection shared by every curiosity measure, HIGH-LOSS and the teachers
(PLAN §3, §5).

Each scoring round, a method gives every active cluster a raw score. Then, in words:
1. Rank-normalize: sort the active clusters by score and map ranks evenly onto [0, 1]
   (lowest score → 0, highest → 1; ties share their average rank). Only the order of
   scores matters, so scores can't drift in scale as the learning rate decays.
2. Turn ranks into sampling probabilities:
       p = (1 − ε) · softmax(rank / τ) + ε · uniform over active clusters.
   A smaller temperature τ concentrates sampling on the top clusters; ε keeps a floor
   of exploration on every active cluster.
3. Mixed batches: for each example slot, draw a cluster from p, then an unused example
   from that cluster.
Before round 1 (warmup), sampling is uniform over active clusters.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from curiosity.selectors.base import ClusterSampler, Selector


def rank_normalize(scores: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Ranks of active clusters' scores scaled to [0, 1]; inactive clusters get NaN."""
    out = np.full(len(scores), np.nan)
    idx = np.nonzero(active)[0]
    if len(idx) == 1:
        out[idx] = 1.0
    elif len(idx) > 1:
        r = rankdata(scores[idx], method="average")  # 1..n
        out[idx] = (r - 1) / (len(idx) - 1)
    return out


def mix_probs(rank: np.ndarray, active: np.ndarray, tau: float, eps: float) -> np.ndarray:
    """p = (1 − ε)·softmax(rank/τ) + ε·uniform, over active clusters only."""
    p = np.zeros(len(rank))
    idx = np.nonzero(active)[0]
    if len(idx) == 0:
        return p
    z = rank[idx] / tau
    z = np.exp(z - z.max())
    p[idx] = (1 - eps) * z / z.sum() + eps / len(idx)
    return p


class ScoreSelector(Selector):
    uses_rounds = True

    def __init__(self, tau: float, eps: float):
        self.tau, self.eps = tau, eps

    def init(self, pool, rng: np.random.Generator) -> None:
        super().init(pool, rng)
        self.n_clusters = int(pool.clusters.max()) + 1
        self.sampler = ClusterSampler(pool.clusters, self.n_clusters, rng)
        self.history: dict[int, np.ndarray] = {}  # round -> probe loss per cluster
        self.p = None  # None = warmup (uniform)

    def raw_scores(self, r: int) -> np.ndarray:
        raise NotImplementedError

    def score_round(self, r: int, stats: dict) -> dict | None:
        loss = np.array([stats["probe_loss"][c] for c in range(self.n_clusters)])
        self.history[r] = loss
        if r == 0:
            return None  # round 0 only sets the starting point; warmup stays uniform
        active = self.sampler.active()
        raw = self.raw_scores(r)
        rank = rank_normalize(raw, active)
        self.p = mix_probs(rank, active, self.tau, self.eps)
        return {"raw": raw, "rank": rank, "p": self.p, "active": active}

    def sampling_probs(self) -> np.ndarray:
        if self.p is None:
            act = self.sampler.active()
            return act / act.sum()
        return self.p

    def select(self, n: int) -> list[int]:
        return self.sampler.draw(self.sampling_probs(), n)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "sampler": self.sampler.state_dict(),
                "history": {int(r): v.tolist() for r, v in self.history.items()},
                "p": None if self.p is None else self.p.tolist()}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.sampler.load_state_dict(d["sampler"])
        self.history = {int(r): np.array(v) for r, v in d["history"].items()}
        self.p = None if d["p"] is None else np.array(d["p"])


class HighLoss(ScoreSelector):
    """HIGH-LOSS (PLAN §6): score = current probe loss, highest first (ODM-like)."""

    name = "high-loss"

    def raw_scores(self, r: int) -> np.ndarray:
        return self.history[r]


class LPRel(ScoreSelector):
    """LP-rel (PLAN §4): relative learning progress, (L(r−1) − L(r)) / L(r−1).
    Our implementation of PROGRESS's loss variant."""

    name = "lp-rel"

    def raw_scores(self, r: int) -> np.ndarray:
        prev, cur = self.history[r - 1], self.history[r]
        return (prev - cur) / prev
