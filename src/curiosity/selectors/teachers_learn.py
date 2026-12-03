"""T-LEARN (PLAN §7): a small learned teacher that predicts each cluster's next SELF score,
so the learner only has to probe some clusters each round.

SELF is the best Exp 1a measure (WC-Count, decision 26). In words, each round r:
1. Round 1: probe every cluster (no teacher yet).
2. From round 2 on: a ridge regression, trained on every (features → observed score) pair
   seen so far, predicts every active cluster's score. Only about 25% of the active
   clusters are probed in total (decision 29.8): 10% chosen at random, and the rest
   (about 15%) the clusters with the highest predictions (PLAN: "its top predictions,
   plus 10% chosen at random"). Probing fewer clusters is where the compute is saved.
3. Probed clusters use their measured score (and become new training pairs); the others
   use the prediction. Then the usual rank → softmax(rank/τ) + ε mix picks the data.

Features of a cluster (PLAN §7): a 32-dimensional PCA of its centroid embedding, its last
two observed scores, rounds since it was last probed, the budget used so far, and the
share of its examples still unused. Missing scores (never probed) are filled with the mean
of all scores observed so far. The ridge fit and predictions are charged as `teacher`
(tiny next to the probing it saves).
"""

from __future__ import annotations

import math

import numpy as np

from curiosity.selectors.score_based import ScoreSelector, mix_probs, rank_normalize

WC_KEYS = {"wc-count": None, "wc-adam": "wc_adam"}  # wc-count's key = the chosen variant


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0):
    """Ridge regression on standardized features; returns a predict function and FLOPs."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd
    ym = y.mean()
    d = Z.shape[1]
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(d), Z.T @ (y - ym))
    flops = 2.0 * len(Z) * d * d + d ** 3

    def predict(Xn: np.ndarray) -> np.ndarray:
        return ((Xn - mu) / sd) @ w + ym

    return predict, flops


class TLearn(ScoreSelector):
    name = "t-learn"

    def __init__(self, tau: float, eps: float, target: str, wc_variant: str,
                 probe_frac: float = 0.25, random_frac: float = 0.10, alpha: float = 1.0):
        super().__init__(tau, eps)
        if target not in WC_KEYS:
            raise ValueError(f"T-LEARN predicts a WC measure's score, not {target!r}")
        self.key = WC_KEYS[target] or wc_variant
        self.needs_wc = True
        self.probe_frac, self.random_frac, self.alpha = probe_frac, random_frac, alpha

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.size = np.array([len(q) for q in self.sampler.queues.values()], dtype=float)
        self.obs: dict[int, dict[int, float]] = {}  # round -> {cluster: observed score}
        self.X: list[list[float]] = []  # training pairs
        self.y: list[float] = []
        self.pending: dict[int, np.ndarray] = {}  # round -> features used at that round
        self.pred: dict[int, np.ndarray] = {}
        self.cost_flops = 0.0

    def prepare(self, ctx: dict) -> None:
        self.pca = np.asarray(ctx["cluster_pca"], dtype=float)

    # ----- features and probe choice -----
    def _last_scores(self, c: int) -> tuple[list[float], int]:
        seen = [(r, o[c]) for r, o in sorted(self.obs.items()) if c in o]
        last_r = seen[-1][0] if seen else 0
        return [s for _, s in seen[-2:]], last_r

    def features(self, r: int) -> np.ndarray:
        allv = [v for o in self.obs.values() for v in o.values()]
        fill = float(np.mean(allv)) if allv else 0.0
        left = np.array([len(self.sampler.queues[c]) for c in range(self.n_clusters)]) / np.maximum(self.size, 1)
        rows = []
        for c in range(self.n_clusters):
            last, last_r = self._last_scores(c)
            last = [fill] * (2 - len(last)) + last
            rows.append(list(self.pca[c]) + [last[-1], last[-2], r - last_r, self.progress, left[c]])
        return np.array(rows)

    def clusters_to_probe(self, r: int) -> list[int] | None:
        """Called by the loop before round r's measurement. None = probe every cluster."""
        self.pending[r] = self.features(r)
        active = np.nonzero(self.sampler.active())[0]
        if r <= 1 or not self.y:
            return None
        predict, flops = ridge_fit(np.array(self.X), np.array(self.y), self.alpha)
        self.cost_flops += flops + 2.0 * self.pending[r].size
        self.pred[r] = predict(self.pending[r])
        n_all = max(2, math.ceil(self.probe_frac * len(active)))  # the total probed
        n_rand = max(1, math.ceil(self.random_frac * len(active)))
        n_top = max(1, n_all - n_rand)
        order = active[np.argsort(-self.pred[r][active], kind="stable")]
        top = list(order[:n_top])
        rest = [c for c in active if c not in top]
        rand = list(self.rng.choice(rest, size=min(n_rand, len(rest)), replace=False)) if rest else []
        return sorted(int(c) for c in top + rand)

    def pop_costs(self) -> dict:
        out = {"teacher": (self.cost_flops, 0, 0.0)} if self.cost_flops else {}
        self.cost_flops = 0.0
        return out

    # ----- scoring -----
    def score_round(self, r: int, stats: dict):
        if r == 0:
            self.history[0] = np.array([stats["probe_loss"][c] for c in range(self.n_clusters)])
            return None
        wc = stats["wc"] or {}
        obs = {c: float(wc[c][self.key]) for c in wc}
        self.obs[r] = obs
        feats = self.pending[r]
        for c, v in obs.items():
            self.X.append(list(feats[c]))
            self.y.append(v)
        pred = self.pred.get(r, np.full(self.n_clusters, np.nan))
        raw = np.array([obs.get(c, pred[c]) for c in range(self.n_clusters)])
        active = self.sampler.active()
        raw = np.where(np.isnan(raw), np.nanmean(raw), raw)
        rank = rank_normalize(raw, active)
        self.p = mix_probs(rank, active, self.tau, self.eps)
        return {"raw": raw, "rank": rank, "p": self.p, "active": active,
                "log": {"probed": sorted(obs), "predicted": None if r not in self.pred
                        else [float(x) for x in self.pred[r]],
                        "observed": {int(c): v for c, v in obs.items()}}}

    def state_dict(self) -> dict:
        return {**super().state_dict(),
                "obs": {int(r): {int(c): v for c, v in o.items()} for r, o in self.obs.items()},
                "X": self.X, "y": self.y,
                "pending": {int(r): v.tolist() for r, v in self.pending.items()},
                "pred": {int(r): v.tolist() for r, v in self.pred.items()}}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.obs = {int(r): {int(c): v for c, v in o.items()} for r, o in d["obs"].items()}
        self.X, self.y = [list(x) for x in d["X"]], list(d["y"])
        self.pending = {int(r): np.array(v) for r, v in d["pending"].items()}
        self.pred = {int(r): np.array(v) for r, v in d["pred"].items()}
