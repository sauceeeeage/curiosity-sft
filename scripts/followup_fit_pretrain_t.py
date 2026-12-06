"""PRETRAIN-T's teacher fits (follow-ups after Exp 3, item P2), fitted as in last night's replay
(scripts/overnight_tlearn_ablation.py: `load_run`, `features`, `pretrained_predictor`).

Training pairs: for every finished WC-Count run used, every round 1-7 and every active cluster,
(topic PCA, budget used, share of examples left) -> the WC-Count score it measured
(wc_count_x1_A). Ridge regression with alpha = 1 on standardized features: the same formula as
`teachers_learn.ridge_fit` (checked below: identical predictions).

Fits written to results/followups/pretrain_t/:
- main.json: all main-pool WC-Count runs of the frozen protocol (Exp 1a, seeds 0-4; none of the
  confirmation seeds 5-9 exists for WC-Count). Used by PRETRAIN-T on the main pool, seeds 5-9.
- junk20_s<k>.json for k = 0..4: the junk20 WC-Count runs of every seed except k. Used by
  PRETRAIN-T on junk20 seed k.

Usage: uv run python scripts/followup_fit_pretrain_t.py
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from overnight_tlearn_ablation import FREE, ROUNDS, cols, features, load_run  # noqa: E402

from curiosity.analysis.load import finished_runs  # noqa: E402
from curiosity.selectors.teachers_learn import ridge_fit  # noqa: E402

OUT = "results/followups/pretrain_t"
KEY = "wc_count_x1_A"
ALPHA = 1.0


def pairs(runs: dict, pool_dir: str):
    X, y = [], []
    for s, d in sorted(runs.items()):
        run = load_run(d, pool_dir)
        for r in range(1, ROUNDS + 1):
            F = features(run, r, {})[:, cols(FREE)]
            for c in np.nonzero(run["active"][r])[0]:
                X.append(F[c])
                y.append(run["true"][r][c])
    return np.array(X), np.array(y)


def fit(X, y):
    """ridge_fit's formula, returning its parameters."""
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd
    ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(Z.shape[1]), Z.T @ (y - ym))
    ref, _ = ridge_fit(X, y, ALPHA)
    assert np.allclose(((X - mu) / sd) @ w + ym, ref(X), atol=1e-12)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "ym": float(ym)}


def write(name, runs, pool_dir, note):
    X, y = pairs(runs, pool_dir)
    d = {"what": f"PRETRAIN-T teacher fit ({note}); scripts/followup_fit_pretrain_t.py",
         "features": "topic PCA 0-31, budget used, share of examples left (T-LEARN's free inputs)",
         "target": KEY, "alpha": ALPHA, "pool_dir": pool_dir,
         "train_runs": [runs[s] for s in sorted(runs)], "train_seeds": sorted(runs), "n_pairs": len(y),
         **fit(X, y)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(d, f, indent=1)
    print(f"{name}: {len(runs)} runs (seeds {sorted(runs)}), {len(y)} pairs")


def wc_runs(exp):
    return {r["seed"]: r["dir"] for r in finished_runs(exp) if r["method"] == "wc-count"}


def main():
    main_runs = wc_runs("exp1a")
    assert sorted(main_runs) == [0, 1, 2, 3, 4], main_runs
    write("main", main_runs, "data/pools/main", "main pool, all Exp 1a WC-Count runs")
    junk = wc_runs("junk20")
    assert sorted(junk) == [0, 1, 2, 3, 4], junk
    for k in range(5):
        write(f"junk20_s{k}", {s: p for s, p in junk.items() if s != k}, "data/pools/junk20",
              f"junk20, WC-Count runs of every seed except {k}")


if __name__ == "__main__":
    main()
