"""GSM8K problems. The dev set (PLAN §2.4) is 500 problems from GSM8K *train*, drawn
once with the data seed; GSM8K test is only used for end-of-run evaluation (M2+)."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from curiosity.data.tulu import local_dataset_dir


def load_gsm8k(split: str) -> pd.DataFrame:
    root = local_dataset_dir("openai/gsm8k")
    f = sorted(glob.glob(os.path.join(root, "main", f"{split}-*.parquet")))
    df = pd.read_parquet(f[0])
    df["answer_final"] = df["answer"].str.split("####").str[-1].str.strip().str.replace(",", "")
    return df


def build_gsm8k_dev(out_dir: str, n: int = 500, seed: int = 0) -> pd.DataFrame:
    df = load_gsm8k("train")
    idx = np.random.default_rng(seed).choice(len(df), size=n, replace=False)
    dev = df.iloc[np.sort(idx)].reset_index(drop=True)
    dev.insert(0, "id", [f"gsm8k-train:{i}" for i in np.sort(idx)])
    dev[["id", "question", "answer", "answer_final"]].to_parquet(
        os.path.join(out_dir, "gsm8k_dev.parquet"), index=False)
    return dev
