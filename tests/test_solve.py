"""Exp 1b solve rates: answer checks, the solve-set cache key, and the solve probes built
from the main pool (CPU embedding; skipped if the main pool isn't built)."""

import os

import numpy as np
import pandas as pd
import pytest

from curiosity.train.solve import SolveSet, check, rates_by_cluster

MAIN = "data/pools/main"


def test_math_check_right_and_wrong():
    assert check("math", "So the total is \\boxed{42}.", "42", None)
    assert check("math", "The answer is 1/2", "0.5", None)
    assert not check("math", "So the answer is \\boxed{41}.", "42", None)
    assert not check("math", "I don't know.", "42", None)


def test_code_check_runs_tests_in_sandbox():
    test = "def test_add():\n    assert add(2, 3) == 5\n"
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert check("code", good, None, test)
    assert not check("code", bad, None, test)


def _set(prompts):
    n = len(prompts)
    return SolveSet([f"x{i}" for i in range(n)], np.array([0, 0, 1][:n]), ["math"] * n,
                    np.arange(n), prompts, ["1"] * n, [None] * n)


def test_solve_set_key_tracks_content_and_rates_by_cluster():
    a, b = _set([[1, 2], [3], [4]]), _set([[1, 2], [3], [5]])
    assert a.key() == _set([[1, 2], [3], [4]]).key() and a.key() != b.key()
    r = rates_by_cluster(a, np.array([True, False, True]))
    assert r == {0: 0.5, 1: 1.0}


@pytest.mark.skipif(not os.path.exists(os.path.join(MAIN, "_universe.pkl")), reason="main pool not built")
def test_solve_probes_on_main_pool(tmp_path):
    from curiosity.data.solve_probes import build_solve_probes, is_checkable, single_turn

    rep = build_solve_probes(MAIN, out_dir=str(tmp_path), threshold=0.5, per_cluster=16,
                             seed=0, device="cpu")
    # 9 clusters pass the 50% threshold at K = 32 (M2 report; STATUS decision 24)
    cl = pd.read_csv("results/main/clusters.csv")
    assert sorted(rep["verifiable_clusters"]) == sorted(cl.loc[cl["checkable_probes_of_16"] >= 8, "cluster"])
    df = pd.read_parquet(tmp_path / "solve_probes.parquet")
    assert (df.groupby("cluster").size() == 16).all()
    assert set(df["cluster"]) == set(rep["verifiable_clusters"])
    # disjoint from every split (REPEAT copies carry a '#copy' suffix)
    used = set()
    for s in ("pool", "probes", "eval", "dev", "kodcode_heldout"):
        used |= {i.split("#copy")[0] for i in pd.read_parquet(os.path.join(MAIN, f"{s}.parquet"), columns=["id"])["id"]}
    assert not (set(df["id"]) & used)
    assert df["id"].is_unique
    for r in df.to_dict("records"):
        assert len(r["messages"]) == 1 and r["messages"][0]["role"] == "user"
        assert (r["kind"] == "code") == (r["source"] == "kodcode")
        assert r["ref_answer"] is not None if r["kind"] == "math" else r["test"] is not None
    assert is_checkable and single_turn  # imported helpers exist
