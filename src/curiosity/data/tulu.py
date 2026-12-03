"""Loading the Tulu 3 SFT mixture from the local Hugging Face cache."""

from __future__ import annotations

import glob
import os

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

TULU_ID = "allenai/tulu-3-sft-mixture"

# PLAN §2.1: drop the non-English Aya data and the hard-coded identity prompts.
# (PLAN names them `CohereForAI/aya_dataset` and `allenai/tulu-3-hard-coded`;
# these are their `source` strings in the mixture.)
DROP_SOURCES = {
    "ai2-adapt-dev/tulu_v3.9_aya_100k",
    "ai2-adapt-dev/tulu_hard_coded_repeated_10",
}


def local_dataset_dir(repo_id: str) -> str:
    return snapshot_download(repo_id, repo_type="dataset", local_files_only=True)


def load_tulu(columns: list[str] | None = None) -> pd.DataFrame:
    root = local_dataset_dir(TULU_ID)
    files = sorted(glob.glob(os.path.join(root, "data", "*.parquet")))
    return pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in files],
                     ignore_index=True)
