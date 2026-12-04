"""The `junk20` pool for the junk-cluster stress test (docs/proposals/junk_stress.md;
STATUS decision 30.1): the main pool with about 20% of it turned into junk, in 4 planted
junk clusters, so that RAND and UNIF can't avoid spending compute on junk.

Built from data/pools/main with a fixed seed, so that only the junk differs:
- Clean part: the main pool's 48k real examples minus 9k removed at random, stratified by
  cluster (every real cluster keeps 39/48 of its examples, so the natural mix and the
  k-means clusters 0-31 are unchanged), plus REPEAT (1k, id 33) as it is. The old NOISE
  cluster (1k) is dropped.
- Junk part: 10k examples = 20% of the pool, in 4 clusters of 2,500, made from the first
  user message of the 9k removed examples and the 1k old NOISE prompts:
    32 and 34: random-token replies (the NOISE recipe: the reply is replaced by uniformly
               random ordinary tokens of the original reply's length);
    35 and 36: mismatched replies (the reply is the real, fluent first reply of a
               different removed example; fluent text that answers the wrong question).
  Cluster 32 keeps the id "noise" in the manifest, so the analysis code still finds a
  NOISE cluster. (Ids are relative to K, so the builder also works on the MVP pool.)
- Probes: the 32 real clusters and REPEAT keep their 16 probes; cluster 32 keeps the old
  NOISE probes; clusters 34-36 get 16 probes each, made the same way from universe prompts
  that no split uses.
- The eval set, its round subset, dev, GSM8K dev and the held-out KodCode problems are
  copied unchanged, so every run is scored on the same clean held-out set as Exp 1a.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil

import numpy as np
import pandas as pd

from curiosity.data.chat import IGNORE, prompt_ids, tokenize_chat
from curiosity.data.dataset import tokenize_record
from curiosity.data.pool import first_user

JUNK_SOURCES = {"noise": "planted/noise", "mismatch": "planted/mismatch"}
COPIED_OPTIONAL = ["gsm8k_dev.parquet"]


def junk_cluster_ids(noise_c: int) -> dict[int, str]:
    """NOISE keeps its id (K); REPEAT is K + 1; the new junk clusters are K + 2 .. K + 4.
    Main pool (K = 32): 32, 34 random-token; 35, 36 mismatched."""
    return {noise_c: "noise", noise_c + 2: "noise", noise_c + 3: "mismatch", noise_c + 4: "mismatch"}
COPIED = ["eval.parquet", "dev.parquet", "kodcode_heldout.parquet"]


def stratified_removal(clusters: np.ndarray, n_remove: int, rng) -> np.ndarray:
    """Indices to remove so that every cluster loses the same fraction (largest remainder)."""
    cs, counts = np.unique(clusters, return_counts=True)
    exact = counts * n_remove / counts.sum()
    take = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - take), kind="stable")[: n_remove - take.sum()]:
        take[i] += 1
    out = []
    for c, k in zip(cs, take):
        idx = np.nonzero(clusters == c)[0]
        out += list(rng.choice(idx, size=k, replace=False))
    return np.sort(np.array(out, dtype=int))


def _reply_len(user: dict, asst: dict, tok) -> int:
    """Tokens of the assistant reply alone (without its end-of-text token)."""
    t = tokenize_chat([user, asst], tok)
    return sum(1 for y in t.labels if y != IGNORE) - 1


def _first_pair(messages) -> tuple[dict, dict]:
    msgs = list(messages)
    user = next(m for m in msgs if m["role"] == "user")
    asst = next(m for m in msgs if m["role"] == "assistant")
    return {"role": "user", "content": user["content"]}, {"role": "assistant", "content": asst["content"]}


def noise_record(rid: str, user: dict, n_reply: int, cluster: int, vocab: int, rng, orig: dict) -> dict:
    return {"id": rid, "source": JUNK_SOURCES["noise"], "kind": "noise", "cluster": cluster,
            "messages": [user, {"role": "assistant", "content": "<noise>"}],
            "noise_ids": rng.integers(0, vocab, size=max(1, n_reply)).tolist(),
            "verifiable": False, "ref_answer": None, "test": None, "signature": None,
            "difficulty": None, "orig_source": orig.get("source"), "orig_id": orig.get("id")}


def mismatch_records(prefix: str, users: list[dict], origs: list[dict], replies: list[dict],
                     clusters: list[int], tok, max_len: int, rng) -> list[dict]:
    """Pair every prompt with the reply of a *different* example (a random derangement),
    re-drawing partners until the pair fits max_len tokens."""
    n = len(users)
    p_len = np.array([len(prompt_ids([u], tok)) for u in users])
    r_len = np.array([_reply_len(users[0], r, tok) + 1 for r in replies])  # + end-of-text
    perm = rng.permutation(n)
    for _ in range(200):  # fix self-pairs and pairs that don't fit by random swaps
        bad = np.nonzero((perm == np.arange(n)) | (p_len + r_len[perm] > max_len))[0]
        if len(bad) == 0:
            break
        for i in bad:
            j = int(rng.integers(n))
            perm[i], perm[j] = perm[j], perm[i]
    bad = np.nonzero((perm == np.arange(n)) | (p_len + r_len[perm] > max_len))[0]
    if len(bad):
        raise RuntimeError(f"{len(bad)} mismatched pairs don't fit")
    out = []
    for i in range(n):
        out.append({"id": f"{prefix}:{i}", "source": JUNK_SOURCES["mismatch"], "kind": "mismatch",
                    "cluster": clusters[i], "messages": [users[i], replies[perm[i]]], "noise_ids": None,
                    "verifiable": False, "ref_answer": None, "test": None, "signature": None,
                    "difficulty": None, "orig_source": origs[i].get("source"), "orig_id": origs[i].get("id"),
                    "reply_from": origs[perm[i]].get("id")})
    return out


def _with_lengths(recs: list[dict], tok) -> list[dict]:
    for r in recs:
        ids, labels = tokenize_record(r, tok)
        r["n_tokens"] = len(ids)
        r["n_asst_tokens"] = sum(1 for y in labels[1:] if y != IGNORE)
    return recs


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_junk_pool(main_dir: str, out_dir: str, n_remove: int = 9000, per_cluster: int = 2500,
                    seed: int = 20261203) -> dict:
    from transformers import AutoTokenizer

    from curiosity.data.solve_probes import unused_records

    with open(os.path.join(main_dir, "manifest.json")) as f:
        man = json.load(f)
    spec = man["spec"]
    tok = AutoTokenizer.from_pretrained(spec["tokenizer"], local_files_only=True)
    vocab, max_len = man["noise_vocab_size"], spec["max_len"]
    rng = np.random.default_rng(seed)
    pool = pd.read_parquet(os.path.join(main_dir, "pool.parquet"))
    probes = pd.read_parquet(os.path.join(main_dir, "probes.parquet"))
    noise_c, repeat_c = man["cluster_ids"]["noise"], man["cluster_ids"]["repeat"]
    assert repeat_c == noise_c + 1
    jc = junk_cluster_ids(noise_c)
    c_noise = [c for c, k in jc.items() if k == "noise"]
    c_mis = [c for c, k in jc.items() if k == "mismatch"]

    real = pool[pool["kind"] == "real"].reset_index(drop=True)
    old_noise = pool[pool["kind"] == "noise"].reset_index(drop=True)
    repeat = pool[pool["kind"] == "repeat"]
    rm = stratified_removal(real["cluster"].to_numpy(), n_remove, rng)
    keep = real.drop(index=rm)
    removed = real.iloc[rm].to_dict("records")

    # junk sources: the 1k old NOISE prompts (random-token only: their replies are gone) and
    # the 9k removed examples, split at random between the two kinds
    n_junk = 4 * per_cluster
    assert len(removed) + len(old_noise) == n_junk
    order = rng.permutation(len(removed))
    n_noise_from_removed = 2 * per_cluster - len(old_noise)
    noise_src = [removed[i] for i in order[:n_noise_from_removed]]
    mis_src = [removed[i] for i in order[n_noise_from_removed:]]

    noise_items = []  # (user, reply length, orig)
    for r in old_noise.to_dict("records"):
        noise_items.append((dict(r["messages"][0]), len(r["noise_ids"]), {"source": r["orig_source"], "id": r["id"]}))
    for r in noise_src:
        u, a = _first_pair(r["messages"])
        noise_items.append((u, _reply_len(u, a, tok), r))
    noise_items = [noise_items[i] for i in rng.permutation(len(noise_items))]
    noise_cl = [c_noise[0]] * per_cluster + [c_noise[1]] * per_cluster
    junk = [noise_record(f"junk-noise:{j}", u, n, c, vocab, rng, o)
            for j, ((u, n, o), c) in enumerate(zip(noise_items, noise_cl))]
    pairs = [_first_pair(r["messages"]) for r in mis_src]
    junk += mismatch_records("junk-mismatch", [u for u, _ in pairs], mis_src, [a for _, a in pairs],
                             [c_mis[0]] * per_cluster + [c_mis[1]] * per_cluster, tok, max_len, rng)
    junk = _with_lengths(junk, tok)

    # probes for the new junk clusters 34-36, from universe prompts no split uses
    used_prompts = set(first_user(list(m)) for m in pool["messages"])
    sp = os.path.join(main_dir, "solve_probes.parquet")
    solve_ids = set(pd.read_parquet(sp, columns=["id"])["id"]) if os.path.exists(sp) else set()
    cand = [r for r in unused_records(main_dir) if r["id"] not in solve_ids
            and len(r["messages"]) == 2 and first_user(r["messages"]) not in used_prompts]
    cand = [cand[i] for i in rng.permutation(len(cand))]
    n_p = spec["probes_per_cluster"]
    p_noise = cand[:n_p]
    p_mis = cand[n_p: 3 * n_p]
    new_probes = []
    for j, r in enumerate(p_noise):
        u, a = _first_pair(r["messages"])
        new_probes.append({**noise_record(f"junk-noise-probe:{j}", u, _reply_len(u, a, tok), c_noise[1], vocab, rng, r),
                           "probe_idx": j})
    pp = [_first_pair(r["messages"]) for r in p_mis]
    mis = mismatch_records("junk-mismatch-probe", [u for u, _ in pp], p_mis, [a for _, a in pp],
                           [c_mis[0]] * n_p + [c_mis[1]] * n_p, tok, max_len, rng)
    for j, r in enumerate(mis):
        new_probes.append({**r, "probe_idx": j % n_p})
    new_probes = _with_lengths(new_probes, tok)
    for r in new_probes:
        r["loss_probe"] = r["probe_idx"] < spec["n_loss_probes"]
        r["wc_probe"] = r["probe_idx"] < spec["n_wc_probes"]

    cols = list(pool.columns) + ["orig_id", "reply_from"]
    pool_out = pd.concat([keep, repeat, pd.DataFrame(junk)], ignore_index=True)
    pool_out = pool_out.reindex(columns=cols)
    probes_out = pd.concat([probes, pd.DataFrame(new_probes)], ignore_index=True)
    probes_out = probes_out.reindex(columns=list(probes.columns) + ["orig_id", "reply_from"])
    os.makedirs(out_dir, exist_ok=True)
    pool_out.to_parquet(os.path.join(out_dir, "pool.parquet"), index=False)
    probes_out.to_parquet(os.path.join(out_dir, "probes.parquet"), index=False)
    for f in COPIED + [f for f in COPIED_OPTIONAL if os.path.exists(os.path.join(main_dir, f))]:
        shutil.copyfile(os.path.join(main_dir, f), os.path.join(out_dir, f))

    sizes = pool_out.groupby("cluster").size()
    manifest = {
        "spec": {**spec, "name": os.path.basename(os.path.normpath(out_dir)), "junk": {"from": main_dir, "n_removed_real": n_remove, "per_junk_cluster": per_cluster,
                                  "seed": seed, "junk_clusters": {str(c): k for c, k in jc.items()}}},
        "sizes": {"pool": len(pool_out), "pool_real": len(keep), "repeat": len(repeat), "junk": len(junk),
                  "junk_share": len(junk) / len(pool_out), "probes": len(probes_out),
                  "per_cluster": {int(c): int(n) for c, n in sizes.items()}},
        "cluster_ids": {"real": man["cluster_ids"]["real"], "noise": noise_c, "repeat": repeat_c,
                        "junk": sorted(jc), "junk_kind": {str(c): k for c, k in jc.items()}},
        "pool_mean_tokens": float(pool_out["n_tokens"].mean()),
        "main_pool_mean_tokens": man["pool_mean_tokens"],
        "noise_vocab_size": vocab, "uniform_guess_loss": man["uniform_guess_loss"],
        "file_sha1": {f: _sha1(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir)) if f.endswith(".parquet")},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
