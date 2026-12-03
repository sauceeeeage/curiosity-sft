"""Exp 1b measures (PLAN §4, §11): correctness instead of loss on verifiable clusters.

- LP-solve: correctness progress, s_c(r) − s_c(r−1), where s_c is the share of cluster c's
  solve probes answered correctly (train/solve.py).
- GOLD-solve: "partially known" by correctness, s_c · (1 − s_c): highest at 50% solved.
  It needs no reference model.

Only the verifiable clusters (STATUS decision 24) have solve rates. Every other cluster
gets the loss-based version of the same measure: LP-rel for LP-solve, GOLD-ref for
GOLD-solve.

The two kinds of score are on different scales (a change in solve rate moves in steps of
1/16; a relative loss drop is usually a few percent). So the ranks are computed within
each group: verifiable clusters are ranked among themselves, the other clusters among
themselves, each group's ranks are spread over [0, 1], and then the usual
p = (1 − ε)·softmax(rank/τ) + ε·uniform runs over all active clusters (PLAN §5).
"""

from __future__ import annotations

import numpy as np

from curiosity.selectors.score_based import GoldRef, ScoreSelector, mix_probs, rank_normalize


def grouped_rank(raw: np.ndarray, active: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Rank-normalize within `group` and within `~group` separately (active clusters only)."""
    a = rank_normalize(raw, active & group)
    b = rank_normalize(raw, active & ~group)
    return np.where(group, a, b)


class SolveSelector(ScoreSelector):
    needs_solve = True

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.solve_history: dict[int, np.ndarray] = {}  # round -> solve rate (NaN if none)

    def prepare(self, ctx: dict) -> None:
        self.verifiable = np.zeros(self.n_clusters, dtype=bool)
        self.verifiable[list(ctx["verifiable_clusters"])] = True

    def score_round(self, r: int, stats: dict) -> dict | None:
        loss = np.array([stats["probe_loss"][c] for c in range(self.n_clusters)])
        solve = np.array([stats["solve_rate"].get(c, np.nan) for c in range(self.n_clusters)])
        self.history[r], self.solve_history[r] = loss, solve
        if r == 0:
            return None  # round 0 only sets the starting point; warmup stays uniform
        active = self.sampler.active()
        raw = np.where(self.verifiable, self.solve_scores(r), self.loss_scores(r))
        rank = grouped_rank(raw, active, self.verifiable)
        self.p = mix_probs(rank, active, self.tau, self.eps)
        return {"raw": raw, "rank": rank, "p": self.p, "active": active}

    def solve_scores(self, r: int) -> np.ndarray:
        raise NotImplementedError

    def loss_scores(self, r: int) -> np.ndarray:
        raise NotImplementedError

    def state_dict(self) -> dict:
        return {**super().state_dict(),
                "solve_history": {int(r): v.tolist() for r, v in self.solve_history.items()}}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.solve_history = {int(r): np.array(v, dtype=float) for r, v in d["solve_history"].items()}


class LPSolve(SolveSelector):
    """LP-solve: s(r) − s(r−1) on verifiable clusters; LP-rel elsewhere."""

    name = "lp-solve"

    def solve_scores(self, r: int) -> np.ndarray:
        return self.solve_history[r] - self.solve_history[r - 1]

    def loss_scores(self, r: int) -> np.ndarray:
        prev, cur = self.history[r - 1], self.history[r]
        return (prev - cur) / prev


class GoldSolve(SolveSelector):
    """GOLD-solve: s · (1 − s) on verifiable clusters; GOLD-ref elsewhere."""

    name = "gold-solve"

    def prepare(self, ctx: dict) -> None:
        super().prepare(ctx)
        self.gold = GoldRef(self.tau, self.eps)  # only its scoring formula is used
        self.gold.n_clusters = self.n_clusters
        self.gold.prepare(ctx)

    def solve_scores(self, r: int) -> np.ndarray:
        s = self.solve_history[r]
        return s * (1.0 - s)

    def loss_scores(self, r: int) -> np.ndarray:
        self.gold.history = self.history  # re-point every call: resume replaces the dict
        return self.gold.raw_scores(r)
