"""Solve-rate probes for Exp 1b (PLAN §4; STATUS decision 24).

A real cluster is *verifiable* when at least half of its 16 regular probes are checkable:
math with a final answer extracted from the reference reply, or KodCode with unit tests.
At K = 32 that gives 9 clusters (6 math, 3 code; M2 report).

The regular probes of a verifiable cluster can still contain unchecked examples, so solve
rates use their own probes, drawn only from checkable examples (decision 24): for each
verifiable cluster, `per_cluster` checkable examples from the hold-out part of the pool's
"universe" that no split uses. "Unused" means not in the pool, the probes, the held-out
eval set or the dev set, and not one of the examples NOISE and REPEAT were built from.
Only single-turn examples are used, so the prompt is exactly the user turn that the
reference answers. They were drawn, length-filtered and decontaminated together with the
pool, and they get a
cluster the same way the pool did: the nearest k-means centroid of the bge-small
embedding of the first user message.
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pandas as pd

from curiosity.data.pool import first_user

SPLITS = ("pool", "probes", "eval", "dev")


def single_turn(row) -> bool:
    m = list(row["messages"])
    return len(m) == 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant"


def is_checkable(row) -> bool:
    """Math with an extracted reference answer, or KodCode with tests and a signature."""
    if row.get("source") == "kodcode":
        return row.get("test") is not None and row.get("signature") is not None
    return bool(row.get("verifiable")) and row.get("ref_answer") is not None


def verifiable_clusters(probes: pd.DataFrame, real: list[int], threshold: float) -> list[int]:
    """Real clusters whose regular probes are at least `threshold` checkable."""
    out = []
    for c in real:
        g = probes[probes["cluster"] == c]
        if len(g) and np.mean([is_checkable(r) for r in g.to_dict("records")]) >= threshold:
            out.append(int(c))
    return out


def _base_id(i: str) -> str:
    return i.split("#copy")[0]


def unused_records(pool_dir: str) -> list[dict]:
    """Universe records that no split uses (see the module docstring)."""
    with open(os.path.join(pool_dir, "_universe.pkl"), "rb") as f:
        records = pickle.load(f)["records"]
    used_ids, noise_prompts = set(), set()
    for s in SPLITS:
        df = pd.read_parquet(os.path.join(pool_dir, f"{s}.parquet"), columns=["id", "kind", "messages"])
        used_ids |= {_base_id(i) for i in df["id"]}
        for r in df[df["kind"] == "noise"].itertuples():
            noise_prompts.add(first_user(list(r.messages)))  # NOISE keeps its source prompt only
    return [r for r in records if _base_id(r["id"]) not in used_ids
            and first_user(r["messages"]) not in noise_prompts]


def assign_clusters(texts: list[str], centroids: np.ndarray, embed_model: str,
                    device: str) -> np.ndarray:
    """Nearest centroid (Euclidean, as k-means predicts) of normalized bge embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embed_model, device=device)
    emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True).astype(np.float32)
    d = ((emb[:, None, :] - centroids[None, :, :].astype(np.float32)) ** 2).sum(-1)
    return d.argmin(1)


def build_solve_probes(pool_dir: str, out_dir: str | None = None, threshold: float = 0.5,
                       per_cluster: int = 16, seed: int = 0, device: str = "cuda") -> dict:
    """Write solve_probes.parquet and solve_probes.json to `out_dir` (default: pool_dir)."""
    out_dir = out_dir or pool_dir
    with open(os.path.join(pool_dir, "manifest.json")) as f:
        man = json.load(f)
    probes = pd.read_parquet(os.path.join(pool_dir, "probes.parquet"))
    verif = verifiable_clusters(probes, man["cluster_ids"]["real"], threshold)
    # single-turn only, so the prompt is exactly the user turn the reference answers
    cand = [r for r in unused_records(pool_dir) if is_checkable(r) and single_turn(r)]
    cent = np.load(os.path.join(pool_dir, "clusters.npz"))["centroids"]
    cl = assign_clusters([first_user(r["messages"]) for r in cand], cent,
                         man["spec"]["embed_model"], device)
    rng = np.random.default_rng(seed)
    rows, report = [], {}
    for c in verif:
        idx = np.nonzero(cl == c)[0]
        pick = rng.permutation(idx)[:per_cluster]
        kinds = []
        for j, i in enumerate(sorted(pick)):
            r = cand[i]
            kind = "code" if r["source"] == "kodcode" else "math"
            kinds.append(kind)
            rows.append({"id": r["id"], "cluster": int(c), "kind": kind, "source": r["source"],
                         "solve_idx": j, "messages": r["messages"][:1],
                         "ref_answer": r.get("ref_answer"), "test": r.get("test"),
                         "signature": r.get("signature")})
        report[int(c)] = {"checkable_unused": int(len(idx)), "chosen": int(len(pick)),
                          "math": kinds.count("math"), "code": kinds.count("code")}
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(os.path.join(out_dir, "solve_probes.parquet"), index=False)
    out = {"threshold": threshold, "per_cluster": per_cluster, "seed": seed,
           "verifiable_clusters": verif, "n_checkable_unused": len(cand), "per_cluster_report": report}
    with open(os.path.join(out_dir, "solve_probes.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out
