"""Building a data pool and its splits (PLAN §2), once, with a fixed data seed.

Steps, in words:
1. Draw a "universe" of real examples with the target mix: Tulu sources (minus the
   dropped ones) get quotas proportional to their size in the mixture; KodCode gets
   `kodcode_share` of the total. Only examples that fit `max_len` tokens are drawn,
   and duplicate first-user-messages are skipped.
2. Split the universe at random into the real train pool and a hold-out remainder.
3. Embed each example's first user message (bge-small) and run k-means on the real
   train pool only. Hold-out examples are assigned to their nearest cluster.
4. From the hold-out remainder take: 16 probes per cluster, the held-out eval set and
   the dev split (both stratified by cluster, proportional to cluster size), the
   NOISE prompts and the REPEAT originals. Held-out KodCode problems for pass-rate
   eval are drawn separately from KodCode problems outside the universe.
5. Planted clusters (own cluster IDs, not from k-means):
   NOISE  = real single-turn prompts whose reply is replaced by uniformly random
            tokens of the same length (stored as token ids);
   REPEAT = `repeat_originals` real examples, duplicated to fill the cluster.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from curiosity.data.chat import tokenize_chat
from curiosity.data.gsm8k import build_gsm8k_dev
from curiosity.data.kodcode import annotate, load_kodcode, reference_passes, to_messages
from curiosity.data.tulu import DROP_SOURCES, load_tulu
from curiosity.eval.math_checker import extract_answer

# Math sources whose reference answers are reliably extractable (\boxed or ####);
# from the M0 Tulu report (results/m0/tulu_sources.csv, strict extraction >= 97%).
MATH_VERIFIABLE_SOURCES = {
    "ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k",
    "ai2-adapt-dev/numinamath_tir_math_decontaminated",
    "allenai/tulu-3-sft-personas-math-grade",
}
KODCODE_SOURCE = "kodcode"
NOISE_SOURCE = "planted/noise"
REPEAT_SOURCE = "planted/repeat"


@dataclass
class PoolSpec:
    name: str
    pool_size: int  # includes NOISE and REPEAT
    n_clusters: int
    max_len: int = 1024
    kodcode_share: float = 0.10
    kodcode_difficulties: tuple[str, ...] = ("easy", "medium")
    planted_share: float = 0.02  # each of NOISE and REPEAT
    repeat_originals: int = 20
    probes_per_cluster: int = 16
    n_loss_probes: int = 8
    n_wc_probes: int = 4
    eval_size: int = 2000
    eval_round_subset: int = 500
    dev_size: int = 1000
    kodcode_heldout: int = 200
    gsm8k_dev: int = 500  # GSM8K *train* problems for tuning/dev checks (PLAN §2.4)
    decontaminate: bool = False  # 13-gram decontamination against the benchmarks (main pool)
    data_seed: int = 0
    universe_margin: float = 0.12  # extra hold-out examples so small clusters get probes
    embed_model: str = "BAAI/bge-small-en-v1.5"
    tokenizer: str = "allenai/OLMo-2-0425-1B-SFT"


def first_user(messages) -> str:
    for m in messages:
        if m["role"] == "user":
            return m["content"]
    return ""


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _all_text(msgs) -> str:
    return "\n".join(m["content"] for m in msgs)


def _draw_fitting(df: pd.DataFrame, n: int, tok, max_len: int, rng: np.random.Generator,
                  seen: set[str], make_msgs, validate=None, chunk: int = 256,
                  decon=None, source_of=None) -> list[dict]:
    """Walk a random permutation of `df`, keeping examples that fit, are new, and (if
    `validate` is given) pass validate(row). Validation runs in parallel per chunk, but
    acceptance follows the permutation order, so the result is deterministic."""
    out = []
    perm = rng.permutation(len(df))
    for start in range(0, len(perm), chunk):
        if len(out) >= n:
            break
        cands = []
        for i in perm[start:start + chunk]:
            row = df.iloc[i]
            msgs = make_msgs(row)
            h = _hash(first_user(msgs))
            if h in seen:
                continue
            t = tokenize_chat(msgs, tok)
            if len(t.input_ids) > max_len or t.n_assistant_tokens == 0:
                continue
            if decon is not None and decon.contaminated(_all_text(msgs), source_of(row)):
                continue
            cands.append((h, {"row": row, "messages": msgs, "n_tokens": len(t.input_ids),
                              "n_asst_tokens": t.n_assistant_tokens}))
        if validate is not None:
            with ThreadPoolExecutor(max_workers=16) as ex:
                ok = list(ex.map(lambda c: validate(c[1]["row"]), cands))
            cands = [c for c, good in zip(cands, ok) if good]
        for h, d in cands:
            if len(out) >= n or h in seen:
                continue
            seen.add(h)
            out.append(d)
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} fitting examples, wanted {n}")
    return out


def _kod_valid(row) -> bool:
    """KodCode problems are kept only if the reference solution passes in our sandbox."""
    return reference_passes(row["solution"], row["test"])


def _tulu_record(d: dict) -> dict:
    row, msgs = d["row"], d["messages"]
    src = row["source"]
    ref = None
    if src in MATH_VERIFIABLE_SOURCES:
        ans, method = extract_answer(msgs[-1]["content"], allow_last_number=False)
        ref = ans if method in ("boxed", "hash") else None
    return {"id": f"tulu:{row['id']}", "source": src, "messages": msgs,
            "n_tokens": d["n_tokens"], "n_asst_tokens": d["n_asst_tokens"],
            "verifiable": ref is not None, "ref_answer": ref, "test": None, "signature": None,
            "difficulty": None}


def _kod_record(d: dict) -> dict:
    row = d["row"]
    return {"id": f"kodcode:{row['question_id']}", "source": KODCODE_SOURCE,
            "messages": d["messages"], "n_tokens": d["n_tokens"],
            "n_asst_tokens": d["n_asst_tokens"], "verifiable": True, "ref_answer": None,
            "test": row["test"], "signature": row["signature"], "difficulty": row["gpt_difficulty"]}


def _msgs(row) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in row["messages"]]


def draw_universe(spec: PoolSpec, n_real: int, tok, rng,
                  decon=None) -> tuple[list[dict], pd.DataFrame, set[str]]:
    tulu = load_tulu()
    tulu = tulu[~tulu["source"].isin(DROP_SOURCES)].reset_index(drop=True)
    kod = annotate(load_kodcode(["style", "subset", "question_id", "question", "solution",
                                 "test", "test_info", "gpt_difficulty"]))
    kod = kod[kod["keep_base"] & kod["gpt_difficulty"].isin(spec.kodcode_difficulties)]
    kod = kod.reset_index(drop=True)

    n_kod = round(spec.kodcode_share * n_real)
    n_tulu = n_real - n_kod
    sizes = tulu["source"].value_counts()
    quotas = (sizes / sizes.sum() * n_tulu).round().astype(int)
    quotas.iloc[0] += n_tulu - quotas.sum()  # make the total exact

    seen: set[str] = set()
    records = []
    for src, q in quotas.sort_index().items():
        part = tulu[tulu["source"] == src]
        records += [_tulu_record(d) for d in _draw_fitting(part, q, tok, spec.max_len, rng, seen,
                                                           _msgs, decon=decon,
                                                           source_of=lambda r: r["source"])]
    # KodCode, split across difficulties in proportion to their filtered counts
    dsz = kod["gpt_difficulty"].value_counts()
    dq = (dsz / dsz.sum() * n_kod).round().astype(int)
    dq.iloc[0] += n_kod - dq.sum()
    kod_msgs = lambda r: to_messages(r["question"], r["signature"], r["solution"])  # noqa: E731
    for diff, q in dq.sort_index().items():
        part = kod[kod["gpt_difficulty"] == diff]
        records += [_kod_record(d) for d in _draw_fitting(part, q, tok, spec.max_len, rng, seen,
                                                          kod_msgs, validate=_kod_valid,
                                                          decon=decon,
                                                          source_of=lambda r: KODCODE_SOURCE)]
    # KodCode problems not used here; held-out problems are drawn from these
    # (prompt-level dedupe against the universe happens through `seen`).
    used_kod = {r["id"].split(":", 1)[1] for r in records if r["source"] == KODCODE_SOURCE}
    kod_rest = kod[~kod["question_id"].isin(used_kod)].reset_index(drop=True)
    return records, kod_rest, seen


def embed(texts: list[str], model_name: str, batch_size: int = 256) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cuda")
    emb = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True)
    del model
    return emb.astype(np.float32)


def kmeans(x: np.ndarray, k: int, seed: int):
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    km.fit(x)
    return km


def _stratified(ids_by_cluster: dict[int, list[int]], weights: dict[int, float], n: int,
                rng) -> list[int]:
    """Draw n items, allocated to clusters in proportion to `weights` (largest remainder)."""
    tot = sum(weights.values())
    raw = {c: n * w / tot for c, w in weights.items()}
    alloc = {c: min(int(np.floor(v)), len(ids_by_cluster[c])) for c, v in raw.items()}
    rest = sorted(raw, key=lambda c: raw[c] - np.floor(raw[c]), reverse=True)
    i = 0
    while sum(alloc.values()) < n and i < 10 * len(rest):
        c = rest[i % len(rest)]
        if alloc[c] < len(ids_by_cluster[c]):
            alloc[c] += 1
        i += 1
    out = []
    for c, a in alloc.items():
        out += list(rng.choice(ids_by_cluster[c], size=a, replace=False))
    return out


def build_pool(spec: PoolSpec, out_dir: str) -> dict:
    """Build everything and write it to `out_dir`. Returns the manifest."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.tokenizer, local_files_only=True)
    rng = np.random.default_rng(spec.data_seed)
    n_planted = round(spec.planted_share * spec.pool_size)
    n_pool_real = spec.pool_size - 2 * n_planted
    k = spec.n_clusters
    n_hold = (spec.eval_size + spec.dev_size + k * spec.probes_per_cluster
              + n_planted + spec.probes_per_cluster + spec.repeat_originals)
    n_universe = int(round((n_pool_real + n_hold) * (1 + spec.universe_margin)))

    os.makedirs(out_dir, exist_ok=True)
    gsm_dev = build_gsm8k_dev(out_dir, n=spec.gsm8k_dev, seed=spec.data_seed)
    decon = None
    if spec.decontaminate:
        from curiosity.data.benchmarks import decontam_sources
        from curiosity.data.decontam import Decontaminator

        decon = Decontaminator(decontam_sources(gsm_dev))
    # The draw is the slow part (tokenizing, decontaminating, sandbox-checking KodCode), so
    # it is saved before the GPU steps; a rerun with the same spec resumes from it.
    ckpt = os.path.join(out_dir, "_universe.pkl")
    spec_key = json.dumps(asdict(spec), sort_keys=True)
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            saved = pickle.load(f)
    else:
        saved = None
    if saved is not None and saved["spec"] == spec_key:
        records, seen, decon_report = saved["records"], saved["seen"], saved["decon_report"]
        rng.bit_generator.state = saved["rng_state"]
        used = {r["id"].split(":", 1)[1] for r in records if r["source"] == KODCODE_SOURCE}
        kod = annotate(load_kodcode(["style", "subset", "question_id", "question", "solution",
                                     "test", "test_info", "gpt_difficulty"]))
        kod = kod[kod["keep_base"] & kod["gpt_difficulty"].isin(spec.kodcode_difficulties)]
        kod_rest = kod[~kod["question_id"].isin(used)].reset_index(drop=True)
    else:
        records, kod_rest, seen = draw_universe(spec, n_universe, tok, rng, decon)
        decon_report = decon.report() if decon is not None else None
        with open(ckpt, "wb") as f:
            pickle.dump({"spec": spec_key, "records": records, "seen": seen,
                         "decon_report": decon_report, "rng_state": rng.bit_generator.state}, f)
        decon_report = None  # not resumed: the live counts are complete
    perm = rng.permutation(len(records))
    pool_idx, hold_idx = perm[:n_pool_real], perm[n_pool_real:]

    texts = [first_user(r["messages"]) for r in records]
    emb = embed(texts, spec.embed_model)
    km = kmeans(emb[pool_idx], k, spec.data_seed)
    clusters = km.predict(emb)
    for i, r in enumerate(records):
        r["cluster"] = int(clusters[i])
        r["kind"] = "real"
        r["noise_ids"] = None

    hold = list(hold_idx)
    rng.shuffle(hold)
    hold_by_c: dict[int, list[int]] = {c: [] for c in range(k)}
    for i in hold:
        hold_by_c[records[i]["cluster"]].append(i)
    pool_by_c: dict[int, list[int]] = {c: [] for c in range(k)}
    for i in pool_idx:
        pool_by_c[records[i]["cluster"]].append(int(i))

    # Probes: 16 per cluster from the hold-out; borrow from the pool if a cluster is short.
    probes: dict[int, list[int]] = {}
    borrowed = 0
    for c in range(k):
        take = hold_by_c[c][: spec.probes_per_cluster]
        hold_by_c[c] = hold_by_c[c][spec.probes_per_cluster:]
        short = spec.probes_per_cluster - len(take)
        if short > 0:
            extra = pool_by_c[c][:short]
            pool_by_c[c] = pool_by_c[c][short:]
            take += extra
            borrowed += short
        probes[c] = take
    sizes = {c: len(pool_by_c[c]) for c in range(k)}

    eval_ids = _stratified(hold_by_c, sizes, spec.eval_size, rng)
    used = set(eval_ids)
    hold_by_c = {c: [i for i in v if i not in used] for c, v in hold_by_c.items()}
    dev_ids = _stratified(hold_by_c, sizes, spec.dev_size, rng)
    used |= set(dev_ids)
    leftover = [i for c in range(k) for i in hold_by_c[c] if i not in used]
    rng.shuffle(leftover)

    # Planted clusters from the leftover hold-out (single-turn prompts only).
    single = [i for i in leftover if sum(m["role"] == "assistant"
                                         for m in records[i]["messages"]) == 1
              and len(records[i]["messages"]) == 2]
    need = n_planted + spec.probes_per_cluster + spec.repeat_originals
    if len(single) < need:
        raise RuntimeError(f"not enough single-turn leftovers for planted clusters ({len(single)})")
    noise_src = single[: n_planted + spec.probes_per_cluster]
    repeat_src = single[n_planted + spec.probes_per_cluster: need]
    noise_c, repeat_c = k, k + 1
    vocab_regular = tok.eos_token_id  # ids [0, eos) are ordinary BPE tokens (specials start at eos)

    def noise_record(i: int, j: int) -> dict:
        r = dict(records[i])
        n_resp = r["n_asst_tokens"] - 1  # minus the end-of-text token
        r.update(id=f"noise:{j}", source=NOISE_SOURCE, kind="noise", cluster=noise_c,
                 noise_ids=rng.integers(0, vocab_regular, size=n_resp).tolist(),
                 orig_source=records[i]["source"], verifiable=False, ref_answer=None,
                 test=None, signature=None,
                 messages=[r["messages"][0], {"role": "assistant", "content": "<noise>"}])
        return r

    noise_recs = [noise_record(i, j) for j, i in enumerate(noise_src)]
    repeat_orig = []
    for j, i in enumerate(repeat_src):
        r = dict(records[i])
        r.update(id=f"repeat:{j}", kind="repeat", cluster=repeat_c, orig_source=r["source"],
                 source=REPEAT_SOURCE)
        repeat_orig.append(r)
    repeat_recs = []
    for j in range(n_planted):
        r = dict(repeat_orig[j % len(repeat_orig)])
        r["id"] = f"{r['id']}#copy{j // len(repeat_orig)}"
        repeat_recs.append(r)

    def rows(idx):
        return [records[i] for i in idx]

    pool = rows([i for c in range(k) for i in pool_by_c[c]]) + noise_recs[:n_planted] + repeat_recs
    probe_rows = []
    for c in range(k):
        for j, i in enumerate(probes[c]):
            probe_rows.append({**records[i], "probe_idx": j})
    for j, r in enumerate(noise_recs[n_planted:]):
        probe_rows.append({**r, "probe_idx": j})
    for j in range(spec.probes_per_cluster):
        probe_rows.append({**repeat_orig[j], "probe_idx": j})
    for r in probe_rows:
        r["loss_probe"] = r["probe_idx"] < spec.n_loss_probes
        r["wc_probe"] = r["probe_idx"] < spec.n_wc_probes

    eval_rows = rows(eval_ids)
    eval_sizes_by_c: dict[int, list[int]] = {}
    for j, r in enumerate(eval_rows):
        eval_sizes_by_c.setdefault(r["cluster"], []).append(j)
    sub = set(_stratified(eval_sizes_by_c, sizes, min(spec.eval_round_subset, len(eval_rows)), rng))
    for j, r in enumerate(eval_rows):
        r["round_subset"] = j in sub
    dev_rows = rows(dev_ids)

    # Held-out KodCode problems (pass-rate eval), outside the universe; same filters
    # (fit max_len with the reference reply, reference passes in our sandbox).
    kod_msgs = lambda r: to_messages(r["question"], r["signature"], r["solution"])  # noqa: E731
    kh = []
    for d in _draw_fitting(kod_rest, spec.kodcode_heldout, tok, spec.max_len, rng, seen,
                           kod_msgs, validate=_kod_valid, decon=decon,
                           source_of=lambda r: KODCODE_SOURCE + "_heldout"):
        row = d["row"]
        kh.append({"id": f"kodcode:{row['question_id']}", "source": KODCODE_SOURCE,
                   "messages": d["messages"][:1], "test": row["test"],
                   "signature": row["signature"], "difficulty": row["gpt_difficulty"],
                   "solution": row["solution"]})

    os.makedirs(out_dir, exist_ok=True)
    cols = ["id", "source", "kind", "cluster", "messages", "n_tokens", "n_asst_tokens",
            "verifiable", "ref_answer", "test", "signature", "difficulty", "noise_ids"]

    def save(name, recs, extra=()):
        df = pd.DataFrame([{c: r.get(c) for c in list(cols) + list(extra)} for r in recs])
        df.to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)
        return df

    pool_df = save("pool", pool, ["orig_source"])
    save("probes", probe_rows, ["probe_idx", "loss_probe", "wc_probe", "orig_source"])
    save("eval", eval_rows, ["round_subset"])
    save("dev", dev_rows)
    pd.DataFrame(kh).to_parquet(os.path.join(out_dir, "kodcode_heldout.parquet"), index=False)
    np.savez(os.path.join(out_dir, "clusters.npz"), centroids=km.cluster_centers_,
             pool_embeddings=emb[pool_idx])

    manifest = {
        "spec": asdict(spec),
        "n_universe": len(records),
        "sizes": {"pool": len(pool), "pool_real": n_pool_real, "noise": n_planted,
                  "repeat": n_planted, "probes": len(probe_rows), "eval": len(eval_rows),
                  "eval_round_subset": int(sum(r["round_subset"] for r in eval_rows)),
                  "dev": len(dev_rows), "kodcode_heldout": len(kh)},
        "probes_borrowed_from_pool": borrowed,
        "cluster_ids": {"real": list(range(k)), "noise": noise_c, "repeat": repeat_c},
        "pool_mean_tokens": float(pool_df["n_tokens"].mean()),
        "pool_mean_asst_tokens": float(pool_df["n_asst_tokens"].mean()),
        "decontamination": _merge_decon(decon_report, decon),
        "noise_vocab_size": int(vocab_regular),
        "uniform_guess_loss": float(np.log(vocab_regular)),
        "file_sha1": {f: _file_sha1(os.path.join(out_dir, f)) for f in sorted(os.listdir(out_dir))
                      if not f.startswith("_")
                      if f.endswith(".parquet")},
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _merge_decon(saved: dict | None, decon) -> dict | None:
    """Decontamination counts from the (possibly resumed) draw plus the held-out KodCode draw."""
    if decon is None:
        return saved
    now = decon.report()
    if saved is None:
        return now
    return {"n": now["n"], "benchmark_ngrams": now["benchmark_ngrams"],
            "universe_draw": saved, "after_resume": {k: now[k] for k in
                                                     ("flagged_by_benchmark", "flagged_by_pool_source")}}


def _file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
