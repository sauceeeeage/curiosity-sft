"""Checks on built pools (PLAN §2.4): splits are disjoint, planted clusters are set up
correctly. Skipped for pools that haven't been built yet."""

import hashlib
import json
import os

import pandas as pd
import pytest

POOLS = ["data/pools/mvp", "data/pools/main"]


def _load(pool_dir):
    if not os.path.exists(os.path.join(pool_dir, "manifest.json")):
        pytest.skip(f"{pool_dir} not built")
    with open(os.path.join(pool_dir, "manifest.json")) as f:
        man = json.load(f)
    splits = {s: pd.read_parquet(os.path.join(pool_dir, f"{s}.parquet"))
              for s in ["pool", "probes", "eval", "dev", "kodcode_heldout"]}
    return man, splits


def _prompt_hash(msgs) -> str:
    first = next(m["content"] for m in msgs if m["role"] == "user")
    return hashlib.sha1(first.encode()).hexdigest()


def _base_id(i: str) -> str:
    return i.split("#copy")[0]


@pytest.mark.parametrize("pool_dir", POOLS)
def test_splits_disjoint(pool_dir):
    man, s = _load(pool_dir)
    repeat_c = man["cluster_ids"]["repeat"]
    ids = {}
    prompts = {}
    for name, df in s.items():
        rows = df
        if name == "probes" and "cluster" in df:
            rows = df[df["cluster"] != repeat_c]  # REPEAT probes are its own examples (allowed)
        ids[name] = set(rows["id"].map(_base_id))
        prompts[name] = set(rows["messages"].map(_prompt_hash))
    names = list(s)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not ids[a] & ids[b], f"id overlap between {a} and {b}"
            assert not prompts[a] & prompts[b], f"prompt overlap between {a} and {b}"


@pytest.mark.parametrize("pool_dir", POOLS)
def test_repeat_probes_are_repeat_examples(pool_dir):
    man, s = _load(pool_dir)
    rc = man["cluster_ids"]["repeat"]
    pool_repeat = set(s["pool"].loc[s["pool"]["cluster"] == rc, "id"].map(_base_id))
    probe_repeat = set(s["probes"].loc[s["probes"]["cluster"] == rc, "id"])
    assert probe_repeat and probe_repeat <= pool_repeat
    assert len(pool_repeat) == man["spec"]["repeat_originals"]


@pytest.mark.parametrize("pool_dir", POOLS)
def test_sizes_and_clusters(pool_dir):
    man, s = _load(pool_dir)
    spec, cid = man["spec"], man["cluster_ids"]
    pool = s["pool"]
    assert len(pool) == spec["pool_size"]
    n_planted = round(spec["planted_share"] * spec["pool_size"])
    assert (pool["cluster"] == cid["noise"]).sum() == n_planted
    assert (pool["cluster"] == cid["repeat"]).sum() == n_planted
    assert set(pool.loc[pool["kind"] == "real", "cluster"]) <= set(cid["real"])
    assert (pool["n_tokens"] <= spec["max_len"]).all()
    pr = s["probes"]
    counts = pr.groupby("cluster").size()
    assert (counts == spec["probes_per_cluster"]).all()
    assert len(counts) == spec["n_clusters"] + 2
    assert (pr.groupby("cluster")["loss_probe"].sum() == spec["n_loss_probes"]).all()
    assert (pr.groupby("cluster")["wc_probe"].sum() == spec["n_wc_probes"]).all()
    assert len(s["eval"]) == spec["eval_size"]
    assert s["eval"]["round_subset"].sum() == min(spec["eval_round_subset"], spec["eval_size"])
    assert set(s["eval"]["cluster"]) <= set(cid["real"])
    assert len(s["kodcode_heldout"]) == spec["kodcode_heldout"]


@pytest.mark.parametrize("pool_dir", POOLS)
def test_noise_tokens_are_random_ordinary_tokens(pool_dir):
    man, s = _load(pool_dir)
    noise = s["pool"][s["pool"]["cluster"] == man["cluster_ids"]["noise"]]
    for ids, n_asst in zip(noise["noise_ids"], noise["n_asst_tokens"]):
        assert len(ids) == n_asst - 1
        assert 0 <= min(ids) and max(ids) < man["noise_vocab_size"]
