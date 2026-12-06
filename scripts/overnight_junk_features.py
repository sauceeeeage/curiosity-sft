"""Overnight Dec 6 (follow-ups after Exp 3), one-time input: T-LEARN's cluster features for the
junk20 pool, which had none (T-LEARN never ran on it before).

Same rule as scripts/one_time_cluster_features.py for the main pool:
- the 32 real clusters use their k-means centroids (junk20's real clusters are main's clusters
  with examples removed, so main's centroids are their centroids);
- every planted cluster that k-means never saw (NOISE 32, REPEAT 33, the extra random-token
  cluster 34, the mismatched-reply clusters 35 and 36) uses the normalized mean bge embedding
  of its prompts (first user message);
- PCA to 32 dimensions, fit on all 37 rows.
CPU only (bge-small), so it doesn't touch the GPU. Writes data/pools/junk20/cluster_features.npz.

Usage: uv run python scripts/overnight_junk_features.py
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from curiosity.data.pool import first_user

MAIN, JUNK = "data/pools/main", "data/pools/junk20"


def main():
    from sentence_transformers import SentenceTransformer

    man = json.load(open(os.path.join(JUNK, "manifest.json")))
    cent = np.load(os.path.join(MAIN, "clusters.npz"))["centroids"].astype(np.float64)
    assert cent.shape[0] == len(man["cluster_ids"]["real"]) == 32
    pool = pd.read_parquet(os.path.join(JUNK, "pool.parquet"), columns=["cluster", "messages"])
    n_clusters = int(pool["cluster"].max()) + 1
    model = SentenceTransformer(man["spec"]["embed_model"], device="cpu")
    rows = list(cent)
    for c in range(32, n_clusters):
        texts = [first_user(list(m)) for m in pool.loc[pool["cluster"] == c, "messages"]]
        e = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
        m = e.mean(0)
        rows.append(m / np.linalg.norm(m))
        print(f"cluster {c}: {len(texts)} prompts embedded", flush=True)
    allc = np.stack(rows)
    pca = PCA(n_components=32, random_state=0).fit_transform(allc)
    np.savez(os.path.join(JUNK, "cluster_features.npz"), centroids=allc, pca=pca)
    print(allc.shape, pca.shape)


if __name__ == "__main__":
    main()
