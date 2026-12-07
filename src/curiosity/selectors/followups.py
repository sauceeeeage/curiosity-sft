"""Selectors added for the follow-ups after Exp 3 (Dec 6 2026; docs/reports/followups_2026-12-06.md).
None of them measures anything during a run, so the loop's per-round probe losses are logging
only for them (like RAND and UNIF), and their charged overhead is ~0.

- PRETRAIN-T: T-LEARN with a teacher fitted *before* the run on earlier WC-Count logs, using only
  inputs that cost nothing to get (the cluster's 32-dim topic PCA, the budget used so far, the
  share of the cluster's examples still unused). Each round it predicts every cluster's WC-Count
  score and mixes exactly as T-LEARN does (same rounds and uniform warmup; rank-normalize, then
  p = (1 − ε)·softmax(rank/τ) + ε·uniform). The fit (ridge regression on standardized features,
  `teachers_learn.ridge_fit`'s formula) is stored in a JSON file made by
  scripts/followup_fit_pretrain_t.py. Its predictions are charged as `teacher` (tiny).
- MIX-T: a fixed per-cluster mix (T-LEARN's average training share per cluster, from a JSON
  file made by scripts/followup_mixt_shares.py); random unused examples within each cluster.
- WC-ONCE (added later, post hoc): WC-Count measured only once. Identical to WC-Count (same uniform
  warmup, round 1, rank-normalize, tau, epsilon), except that it measures WC-Count on every cluster only
  at round 1 (charged as usual) and keeps those scores for the rest of the run: from round 2 on it asks
  the loop to probe no cluster (the T-LEARN mechanism with an empty list), so nothing more is measured
  or charged, and the mix is re-formed from the round-1 scores over the clusters still active.
- RAND-short: random sampling tilted toward shorter examples. Every example gets the key
  −λ·(its length in tokens) + Gumbel noise and examples are trained in decreasing key order:
  this draws examples one after another without replacement, each with probability proportional
  to exp(−λ·length) among those left. λ is set beforehand (scripts/followup_rand_short_lambda.py)
  so the mean length of the examples trained within the budget F matches T-LEARN's.
"""

from __future__ import annotations

import json

import numpy as np

from curiosity.selectors.base import ClusterSampler, Selector
from curiosity.selectors.score_based import ScoreSelector, WCCount, mix_probs, rank_normalize


def load_ridge(path: str):
    """A fitted ridge regression (mu, sd, w, ym) -> predict function."""
    with open(path) as f:
        d = json.load(f)
    mu, sd, w, ym = (np.asarray(d[k], dtype=float) for k in ("mu", "sd", "w", "ym"))

    def predict(X: np.ndarray) -> np.ndarray:
        return ((X - mu) / sd) @ w + ym

    return predict, d


class PretrainT(ScoreSelector):
    name = "pretrain-t"
    uses_rounds = False  # measures nothing: the probe losses the loop takes are logging only

    def __init__(self, tau: float, eps: float, fit_path: str, pool_dir: str):
        super().__init__(tau, eps)
        self.predict, self.fit = load_ridge(fit_path)
        self.pca = np.load(f"{pool_dir}/cluster_features.npz")["pca"].astype(float)
        self.cost_flops = 0.0

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        if self.pca.shape[0] != self.n_clusters:
            raise ValueError(f"cluster_features has {self.pca.shape[0]} clusters, the pool {self.n_clusters}")
        self.size = np.array([len(self.sampler.queues[c]) for c in range(self.n_clusters)], dtype=float)

    def features(self) -> np.ndarray:
        """[topic PCA (32), budget used, share of examples left] per cluster: T-LEARN's free inputs."""
        left = np.array([len(self.sampler.queues[c]) for c in range(self.n_clusters)]) / np.maximum(self.size, 1)
        return np.column_stack([self.pca, np.full(self.n_clusters, self.progress), left])

    def score_round(self, r: int, stats: dict):
        if r == 0:
            return None  # warmup stays uniform until round 1, as in T-LEARN
        X = self.features()
        raw = self.predict(X)
        self.cost_flops += 2.0 * X.size
        active = self.sampler.active()
        rank = rank_normalize(raw, active)
        self.p = mix_probs(rank, active, self.tau, self.eps)
        return {"raw": raw, "rank": rank, "p": self.p, "active": active,
                "log": {"predicted": [float(x) for x in raw], "budget_used": float(self.progress)}}

    def pop_costs(self) -> dict:
        out = {"teacher": (self.cost_flops, 0, 0.0)} if self.cost_flops else {}
        self.cost_flops = 0.0
        return out


class MixT(Selector):
    name = "mix-t"
    uses_rounds = False

    def __init__(self, shares_path: str):
        with open(shares_path) as f:
            self.shares = np.asarray(json.load(f)["share"], dtype=float)

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.n_clusters = int(pool.clusters.max()) + 1
        if len(self.shares) != self.n_clusters:
            raise ValueError(f"{len(self.shares)} shares for {self.n_clusters} clusters")
        self.sampler = ClusterSampler(pool.clusters, self.n_clusters, rng)

    def sampling_probs(self) -> np.ndarray:
        return self.shares / self.shares.sum()

    def select(self, n: int) -> list[int]:
        return self.sampler.draw(self.sampling_probs(), n)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "sampler": self.sampler.state_dict()}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.sampler.load_state_dict(d["sampler"])


def short_tilt_order(n_tokens: np.ndarray, lam: float, rng: np.random.Generator) -> np.ndarray:
    """Without-replacement draw with P(next = i) ∝ exp(−λ·n_i) (Gumbel-top-k)."""
    keys = -lam * np.asarray(n_tokens, dtype=float) + rng.gumbel(size=len(n_tokens))
    return np.argsort(-keys, kind="stable")


class RandShort(Selector):
    name = "rand-short"
    uses_rounds = False

    def __init__(self, lam: float):
        self.lam = float(lam)

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.order = [int(i) for i in short_tilt_order(pool.n_tokens, self.lam, rng)]
        self.pos = 0

    def select(self, n: int) -> list[int]:
        out = self.order[self.pos: self.pos + n]
        self.pos += len(out)
        return out

    def state_dict(self) -> dict:
        return {**super().state_dict(), "pos": self.pos}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.pos = d["pos"]


class WCOnce(WCCount):
    name = "wc-once"

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.wc1 = None  # round-1 WC-Count scores, kept for the whole run

    def clusters_to_probe(self, r: int) -> list[int] | None:
        """None (every cluster) up to round 1, then an empty list: nothing is measured or charged."""
        return None if r <= 1 else []

    def score_round(self, r: int, stats: dict):
        if r <= 1:
            out = super().score_round(r, stats)
            if r == 1:
                self.wc1 = np.array(self.wc, dtype=float)
            return out
        active = self.sampler.active()
        rank = rank_normalize(self.wc1, active)
        self.p = mix_probs(rank, active, self.tau, self.eps)
        return {"raw": self.wc1.copy(), "rank": rank, "p": self.p, "active": active,
                "log": {"probed": [], "scores_from_round": 1}}

    def state_dict(self) -> dict:
        return {**super().state_dict(), "wc1": None if self.wc1 is None else self.wc1.tolist()}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.wc1 = None if d.get("wc1") is None else np.array(d["wc1"])
