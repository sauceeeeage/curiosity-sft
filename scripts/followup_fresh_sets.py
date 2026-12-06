"""P1 (follow-ups after Exp 3): two fresh test sets from Tulu and KodCode data that nothing has used.

In words:
1. Draw fresh candidate examples exactly the way the main pool's "universe" was drawn
   (src/curiosity/data/pool.py: draw_universe), with a new data seed: Tulu sources (minus the
   dropped ones) get quotas proportional to their size, KodCode (easy/medium, reference solution
   passes in our sandbox) gets 10%; only examples that fit 1,024 tokens with a non-empty reply;
   the same 13-gram decontamination against the benchmarks and the GSM8K-train dev problems.
2. Disjoint from everything used so far: a candidate is skipped if its first user message equals
   that of any record in the main pool's universe (which holds the pool, probes, dev, old held-out
   set, planted-cluster sources and the unused hold-out) or of any example in the main or junk20
   pool files (including the held-out KodCode problems). The two new sets are disjoint from each
   other by construction.
3. Clusters: each candidate's first user message is embedded with bge-small and assigned to the
   nearest existing k-means centroid (data/pools/main/clusters.npz), as the old hold-out was.
   Embedding runs on the CPU (the GPU is busy with the queue); a check embeds the old held-out set
   the same way and reports how often it lands in its stored cluster.
4. (a) Fresh natural-mix set: 2,000 candidates, stratified by cluster in proportion to the pool's
   cluster sizes, the same rule as the old held-out set. (b) Balanced companion set, from the
   remaining candidates: 100 per real cluster at random (fewer if a cluster has fewer; reported).

Output: data/fresh_tests/{fresh_natural,fresh_balanced}.parquet (same columns as eval.parquet) and
data/fresh_tests/manifest.json (counts, sources, decontamination, the cluster check, file hashes).

Usage: uv run python scripts/followup_fresh_sets.py [--n-candidates 12000]
"""

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from curiosity.data.benchmarks import decontam_sources
from curiosity.data.decontam import Decontaminator
from curiosity.data.kodcode import annotate, load_kodcode, to_messages
from curiosity.data.pool import (KODCODE_SOURCE, PoolSpec, _draw_fitting, _file_sha1, _hash, _kod_record,
                                 _kod_valid, _msgs, _stratified, _tulu_record, first_user)
from curiosity.data.tulu import DROP_SOURCES, load_tulu

MAIN = "data/pools/main"
OUT = "data/fresh_tests"
SEED = 20261206
PER_CLUSTER = 100
N_NATURAL = 2000
COLS = ["id", "source", "kind", "cluster", "messages", "n_tokens", "n_asst_tokens", "verifiable",
        "ref_answer", "test", "signature", "difficulty", "noise_ids"]


def used_prompt_hashes() -> set[str]:
    with open(os.path.join(MAIN, "_universe.pkl"), "rb") as f:
        uni = pickle.load(f)
    seen = set(uni["seen"]) | {_hash(first_user(r["messages"])) for r in uni["records"]}
    for d in (MAIN, "data/pools/junk20"):
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".parquet"):
                df = pd.read_parquet(os.path.join(d, fn))
                if "messages" in df:
                    seen |= {_hash(first_user(list(m))) for m in df["messages"]}
                if "question" in df:  # gsm8k_dev
                    seen |= {_hash(q) for q in df["question"]}
    return seen


def draw_fresh(spec: PoolSpec, n: int, tok, rng, decon, seen: set[str]) -> list[dict]:
    """pool.draw_universe, line for line, except that `seen` starts with every used prompt."""
    tulu = load_tulu()
    tulu = tulu[~tulu["source"].isin(DROP_SOURCES)].reset_index(drop=True)
    kod = annotate(load_kodcode(["style", "subset", "question_id", "question", "solution",
                                 "test", "test_info", "gpt_difficulty"]))
    kod = kod[kod["keep_base"] & kod["gpt_difficulty"].isin(spec.kodcode_difficulties)]
    kod = kod.reset_index(drop=True)
    n_kod = round(spec.kodcode_share * n)
    n_tulu = n - n_kod
    sizes = tulu["source"].value_counts()
    quotas = (sizes / sizes.sum() * n_tulu).round().astype(int)
    quotas.iloc[0] += n_tulu - quotas.sum()
    records = []
    for src, q in quotas.sort_index().items():
        part = tulu[tulu["source"] == src]
        records += [_tulu_record(d) for d in _draw_fitting(part, q, tok, spec.max_len, rng, seen, _msgs,
                                                           decon=decon, source_of=lambda r: r["source"])]
    dsz = kod["gpt_difficulty"].value_counts()
    dq = (dsz / dsz.sum() * n_kod).round().astype(int)
    dq.iloc[0] += n_kod - dq.sum()
    kod_msgs = lambda r: to_messages(r["question"], r["signature"], r["solution"])  # noqa: E731
    for diff, q in dq.sort_index().items():
        part = kod[kod["gpt_difficulty"] == diff]
        records += [_kod_record(d) for d in _draw_fitting(part, q, tok, spec.max_len, rng, seen, kod_msgs,
                                                          validate=_kod_valid, decon=decon,
                                                          source_of=lambda r: KODCODE_SOURCE)]
    return records


def embed_cpu(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    return emb.astype(np.float32)


def nearest(emb: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    d = ((emb[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    return d.argmin(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-candidates", type=int, default=12000)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    t0 = time.time()
    with open(os.path.join(MAIN, "manifest.json")) as f:
        man = json.load(f)
    spec = PoolSpec(**{k: v for k, v in man["spec"].items()})
    tok = AutoTokenizer.from_pretrained(spec.tokenizer, local_files_only=True)
    k = spec.n_clusters
    used0 = frozenset(used_prompt_hashes())
    n_seen = len(used0)
    print(f"{n_seen} used prompts excluded ({time.time() - t0:.0f}s)", flush=True)
    gsm_dev = pd.read_parquet(os.path.join(MAIN, "gsm8k_dev.parquet"))
    decon = Decontaminator(decontam_sources(gsm_dev))
    rng = np.random.default_rng(SEED)
    records = draw_fresh(spec, args.n_candidates, tok, rng, decon, set(used0))
    print(f"{len(records)} candidates drawn ({time.time() - t0:.0f}s)", flush=True)
    hashes = [_hash(first_user(r["messages"])) for r in records]
    assert not set(hashes) & used0 and len(set(hashes)) == len(hashes), "overlap with used data"

    cz = np.load(os.path.join(MAIN, "clusters.npz"))
    centroids = cz["centroids"]
    emb = embed_cpu([first_user(r["messages"]) for r in records], spec.embed_model)
    cl = nearest(emb, centroids)
    for r, c in zip(records, cl):
        r["cluster"], r["kind"], r["noise_ids"] = int(c), "real", None
    print(f"embedded and assigned ({time.time() - t0:.0f}s)", flush=True)

    # check: the old held-out set, embedded on the CPU, against its stored clusters
    ev = pd.read_parquet(os.path.join(MAIN, "eval.parquet"))
    ev_cl = nearest(embed_cpu([first_user(list(m)) for m in ev["messages"]], spec.embed_model), centroids)
    agree = float((ev_cl == ev["cluster"].to_numpy()).mean())
    print(f"old held-out set: {agree:.4f} of examples land in their stored cluster", flush=True)

    pool = pd.read_parquet(os.path.join(MAIN, "pool.parquet"), columns=["cluster", "kind"])
    sizes = pool[pool["kind"] == "real"].groupby("cluster").size().to_dict()
    sizes = {int(c): int(sizes.get(c, 0)) for c in range(k)}
    by_c = {c: [i for i, r in enumerate(records) if r["cluster"] == c] for c in range(k)}
    nat = _stratified(by_c, sizes, N_NATURAL, rng)
    used = set(int(i) for i in nat)
    rest = {c: [i for i in v if i not in used] for c, v in by_c.items()}
    bal, short = [], {}
    for c in range(k):
        take = min(PER_CLUSTER, len(rest[c]))
        if take < PER_CLUSTER:
            short[c] = take
        bal += [int(i) for i in rng.choice(rest[c], size=take, replace=False)]
    assert not set(bal) & used

    os.makedirs(OUT, exist_ok=True)

    def save(name, idx):
        recs = [records[i] for i in sorted(idx, key=lambda i: (records[i]["cluster"], i))]
        df = pd.DataFrame([{c: r.get(c) for c in COLS} for r in recs])
        df.to_parquet(os.path.join(OUT, f"{name}.parquet"), index=False)
        return df

    dn, db = save("fresh_natural", nat), save("fresh_balanced", bal)
    old = ev.groupby("cluster").size()
    manifest = {
        "what": "P1 fresh test sets (follow-ups after Exp 3, Dec 6 2026); scripts/followup_fresh_sets.py",
        "data_seed": SEED, "n_candidates": len(records), "n_used_prompts_excluded": n_seen,
        "sizes": {"fresh_natural": len(dn), "fresh_balanced": len(db)},
        "balanced_per_cluster_target": PER_CLUSTER, "balanced_short_clusters": short,
        "candidates_per_cluster": {c: len(v) for c, v in by_c.items()},
        "natural_per_cluster": {int(c): int(n) for c, n in dn.groupby("cluster").size().items()},
        "old_heldout_per_cluster": {int(c): int(n) for c, n in old.items()},
        "balanced_per_cluster": {int(c): int(n) for c, n in db.groupby("cluster").size().items()},
        "source_share": {"fresh_natural": dn["source"].value_counts(normalize=True).round(4).to_dict(),
                         "old_heldout": ev["source"].value_counts(normalize=True).round(4).to_dict(),
                         "fresh_balanced": db["source"].value_counts(normalize=True).round(4).to_dict()},
        "mean_tokens": {"fresh_natural": float(dn["n_tokens"].mean()), "old_heldout": float(ev["n_tokens"].mean()),
                        "fresh_balanced": float(db["n_tokens"].mean())},
        "cluster_check_old_heldout_cpu_agreement": agree,
        "decontamination": decon.report(),
        "file_sha1": {f: _file_sha1(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT)) if f.endswith(".parquet")},
        "wall_s": round(time.time() - t0),
    }
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(json.dumps({k: manifest[k] for k in ("sizes", "balanced_short_clusters", "cluster_check_old_heldout_cpu_agreement",
                                               "mean_tokens", "wall_s")}, indent=1))


if __name__ == "__main__":
    main()
