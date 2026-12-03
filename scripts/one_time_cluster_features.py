"""One-time (PLAN §7): T-LEARN's cluster features, a 32-dimensional PCA of each cluster's
centroid embedding. Real clusters use their k-means centroids; NOISE and REPEAT (not part
of k-means) use the normalized mean bge embedding of their prompts. PCA is fit on the 34
centroids. Writes <pool_dir>/cluster_features.npz (arrays `centroids`, `pca`).

Usage: uv run python scripts/one_time_cluster_features.py --pool-dir data/pools/main
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from curiosity.data.pool import first_user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-dir", default="data/pools/main")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dims", type=int, default=32)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    with open(os.path.join(args.pool_dir, "manifest.json")) as f:
        man = json.load(f)
    cent = np.load(os.path.join(args.pool_dir, "clusters.npz"))["centroids"].astype(np.float64)
    pool = pd.read_parquet(os.path.join(args.pool_dir, "pool.parquet"), columns=["cluster", "messages"])
    model = SentenceTransformer(man["spec"]["embed_model"], device=args.device)
    rows = [c for c in cent]
    for key in ("noise", "repeat"):
        texts = [first_user(list(m)) for m in pool.loc[pool["cluster"] == man["cluster_ids"][key], "messages"]]
        e = model.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
        m = e.mean(0)
        rows.append(m / np.linalg.norm(m))
    allc = np.stack(rows)
    pca = PCA(n_components=args.dims, random_state=0).fit_transform(allc)
    np.savez(os.path.join(args.pool_dir, "cluster_features.npz"), centroids=allc, pca=pca)
    print(allc.shape, pca.shape)


if __name__ == "__main__":
    main()
