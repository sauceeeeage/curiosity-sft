"""The junk20 pool for the junk-cluster stress test (src/curiosity/data/junk.py; STATUS
decision 30.1). Unit tests of the pieces, plus checks of the built pool when it exists
(scripts/build_junk_pool.py). CPU only."""

import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from curiosity.data.junk import junk_cluster_ids, mismatch_records, stratified_removal
from curiosity.data.pool import first_user

MAIN, JUNK = "data/pools/main", "data/pools/junk20"


def test_stratified_removal_takes_the_same_fraction_of_every_cluster():
    cl = np.repeat(np.arange(4), [100, 300, 50, 550])
    rm = stratified_removal(cl, 250, np.random.default_rng(0))
    assert len(rm) == 250 and len(set(rm)) == 250
    left = np.bincount(np.delete(cl, rm), minlength=4)
    assert np.allclose(left, np.array([100, 300, 50, 550]) * 750 / 1000, atol=1)
    assert np.array_equal(rm, stratified_removal(cl, 250, np.random.default_rng(0)))


def test_junk_cluster_ids_keep_noise_and_skip_repeat():
    assert junk_cluster_ids(32) == {32: "noise", 34: "noise", 35: "mismatch", 36: "mismatch"}


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)


def test_mismatched_replies_never_answer_their_own_prompt_and_fit(tok):
    from curiosity.data.dataset import tokenize_record

    # half long prompts, half long replies; a long prompt with a long reply doesn't fit, so
    # the pairing must put long prompts with short replies and the other way round
    n = 12
    users = [{"role": "user", "content": f"question {i} " + "q " * (30 if i % 2 else 0)} for i in range(n)]
    replies = [{"role": "assistant", "content": f"answer {i} " + "w " * (30 if i % 2 else 3)} for i in range(n)]
    origs = [{"id": f"x{i}", "source": "s"} for i in range(n)]
    recs = mismatch_records("m", users, origs, replies, [7] * n, tok, max_len=70, rng=np.random.default_rng(0))
    for i, r in enumerate(recs):
        assert r["reply_from"] != r["orig_id"] and r["messages"][0] == users[i]
        assert r["messages"][1] in replies and r["kind"] == "mismatch" and r["cluster"] == 7
        assert len(tokenize_record(r, tok)[0]) <= 70
    assert sorted(r["reply_from"] for r in recs) == sorted(o["id"] for o in origs)  # each reply once
    long_pairs = [r for i, r in enumerate(recs) if i % 2 and int(r["reply_from"][1:]) % 2]
    assert not long_pairs
    with pytest.raises(RuntimeError):  # impossible: every pair is too long
        mismatch_records("m", users, origs, replies, [7] * n, tok, max_len=20, rng=np.random.default_rng(0))


# ---------- the built pool ----------
built = pytest.mark.skipif(not os.path.exists(f"{JUNK}/manifest.json"), reason="junk20 not built")


def _sha1(p):
    return hashlib.sha1(open(p, "rb").read()).hexdigest()


@pytest.fixture(scope="module")
def pools():
    return pd.read_parquet(f"{MAIN}/pool.parquet"), pd.read_parquet(f"{JUNK}/pool.parquet")


@built
def test_sizes_and_junk_share(pools):
    _, j = pools
    sizes = j.groupby("cluster").size()
    assert len(j) == 50000 and (j["kind"] == "real").sum() == 39000
    assert all(sizes[c] == 2500 for c in (32, 34, 35, 36)) and sizes[33] == 1000
    assert ((j["kind"] == "noise") | (j["kind"] == "mismatch")).mean() == 0.2
    assert set(j.loc[j["cluster"].isin([32, 34]), "kind"]) == {"noise"}
    assert set(j.loc[j["cluster"].isin([35, 36]), "kind"]) == {"mismatch"}


@built
def test_clean_part_is_a_proportional_subset_of_the_main_pool(pools):
    m, j = pools
    mr, jr = m[m["kind"] == "real"].set_index("id"), j[j["kind"] == "real"].set_index("id")
    assert set(jr.index) <= set(mr.index)
    same = [list(mr.at[i, "messages"]) == list(jr.at[i, "messages"]) for i in jr.index[:500]]
    assert all(same) and (mr.loc[jr.index, "cluster"] == jr["cluster"]).all()
    kept = jr.groupby("cluster").size() / mr.groupby("cluster").size()
    assert np.allclose(kept, 39 / 48, atol=0.002)  # every real cluster keeps 39/48 (+-1 example)
    rep_m = m[m["kind"] == "repeat"].reset_index(drop=True)
    rep_j = j[j["kind"] == "repeat"].reset_index(drop=True)
    assert rep_m["id"].tolist() == rep_j["id"].tolist()
    assert not j["id"].str.startswith("noise:").any()  # the old NOISE cluster is replaced


@built
def test_no_prompt_is_both_clean_and_junk(pools):
    _, j = pools
    clean = set(first_user(list(x)) for x in j.loc[j["kind"].isin(["real", "repeat"]), "messages"])
    junk = [first_user(list(x)) for x in j.loc[j["kind"].isin(["noise", "mismatch"]), "messages"]]
    assert not clean & set(junk)


@built
def test_evaluation_files_are_copied_unchanged():
    for f in ["eval.parquet", "dev.parquet", "kodcode_heldout.parquet", "gsm8k_dev.parquet"]:
        assert _sha1(f"{MAIN}/{f}") == _sha1(f"{JUNK}/{f}"), f


@built
def test_probes_keep_main_probes_and_add_16_per_new_junk_cluster(pools):
    pm, pj = pd.read_parquet(f"{MAIN}/probes.parquet"), pd.read_parquet(f"{JUNK}/probes.parquet")
    old = pj[pj["id"].isin(pm["id"])]
    assert len(old) == len(pm) and old["cluster"].tolist() == pm["cluster"].tolist()
    new = pj[~pj["id"].isin(pm["id"])]
    assert new.groupby("cluster").size().to_dict() == {34: 16, 35: 16, 36: 16}
    assert new.groupby("cluster")["loss_probe"].sum().tolist() == [8, 8, 8]
    pool_prompts = set(first_user(list(x)) for x in pools[1]["messages"])
    assert not set(first_user(list(x)) for x in new["messages"]) & pool_prompts


@built
def test_junk_examples_tokenize_and_fit(tok):
    from curiosity.data.dataset import tokenize_record

    j = pd.read_parquet(f"{JUNK}/pool.parquet")
    junk = j[j["kind"].isin(["noise", "mismatch"])].sample(400, random_state=0)
    for r in junk.to_dict("records"):
        ids, labels = tokenize_record(r, tok)
        assert len(ids) == r["n_tokens"] <= 1024
        if r["kind"] == "noise":
            assert max(r["noise_ids"]) < tok.eos_token_id and labels[-1] == tok.eos_token_id
        else:
            assert r["reply_from"] != r["orig_id"]
