"""Example lists and file hashes that define the test sets and the main pool (follow-ups after Exp 3,
Dec 6; reproducibility). The data files themselves are not committed (CLAUDE.md), and a fresh rebuild
of a set can differ slightly: the KodCode filter keeps a problem only if its reference solution passes
its unit tests in the sandbox within 10 s, which depends on machine load. So the sets are defined by
their saved files and these lists, not by rerunning the builders.

Writes results/followups/example_lists/:
- fresh_sets.csv: version (original = primary, rebuild = robustness check), set, id, cluster, source
- main_pool_splits.csv.gz: split (pool, probes, eval, dev, kodcode_heldout), id, cluster, source
- hashes.json: SHA-1 of every data file listed above (the fresh sets' as recorded in their manifests,
  re-checked here)

Usage: uv run python scripts/followup_example_lists.py
"""

import hashlib
import json
import os

import pandas as pd

OUT = "results/followups/example_lists"
FRESH = {"original": "data/fresh_tests", "rebuild": "data/fresh_tests_rebuild"}
MAIN = "data/pools/main"
SPLITS = ["pool", "probes", "eval", "dev", "kodcode_heldout"]


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    hashes, rows = {}, []
    for ver, d in FRESH.items():
        with open(os.path.join(d, "manifest.json")) as f:
            recorded = json.load(f)["file_sha1"]
        for s in ("fresh_natural", "fresh_balanced"):
            p = os.path.join(d, f"{s}.parquet")
            h = sha1(p)
            assert h == recorded[f"{s}.parquet"], f"{p} does not match its manifest"
            hashes[p] = h
            df = pd.read_parquet(p, columns=["id", "cluster", "source"])
            rows.append(df.assign(version=ver, set=s))
    pd.concat(rows)[["version", "set", "id", "cluster", "source"]].to_csv(f"{OUT}/fresh_sets.csv", index=False)
    rows = []
    for s in SPLITS:
        p = os.path.join(MAIN, f"{s}.parquet")
        hashes[p] = sha1(p)
        cols = ["id", "cluster", "source"] if s != "kodcode_heldout" else ["id", "source"]
        df = pd.read_parquet(p, columns=cols)
        rows.append(df.assign(split=s))
    cols = ["split", "id", "cluster", "source"]
    pd.concat(rows).reindex(columns=cols).to_csv(f"{OUT}/main_pool_splits.csv.gz", index=False)
    with open(os.path.join(MAIN, "manifest.json")) as f:
        man = json.load(f)["file_sha1"]
    for s in SPLITS:
        assert hashes[os.path.join(MAIN, f"{s}.parquet")] == man[f"{s}.parquet"], f"{s} does not match the pool manifest"
    with open(f"{OUT}/hashes.json", "w") as f:
        json.dump({"what": "SHA-1 of the data files that define the test sets and the main pool; "
                           "scripts/followup_example_lists.py", "sha1": hashes}, f, indent=1)
    for fn in sorted(os.listdir(OUT)):
        print(fn, os.path.getsize(os.path.join(OUT, fn)))


if __name__ == "__main__":
    main()
