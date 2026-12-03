"""Benchmark loaders (evaluation + decontamination). Each returns a DataFrame with at
least `id`, `prompt` and `text` (all benchmark text used for 13-gram decontamination)."""

from __future__ import annotations

import glob
import json
import os

import pandas as pd

from curiosity.data.gsm8k import load_gsm8k
from curiosity.data.tulu import local_dataset_dir


def gsm8k_test() -> pd.DataFrame:
    df = load_gsm8k("test")
    return pd.DataFrame({"id": [f"gsm8k-test:{i}" for i in range(len(df))],
                         "prompt": df["question"], "answer": df["answer_final"],
                         "text": df["question"] + "\n" + df["answer"]})


def math500() -> pd.DataFrame:
    root = local_dataset_dir("HuggingFaceH4/MATH-500")
    df = pd.read_json(os.path.join(root, "test.jsonl"), lines=True)
    return pd.DataFrame({"id": "math500:" + df["unique_id"].astype(str), "prompt": df["problem"],
                         "answer": df["answer"].astype(str), "level": df["level"],
                         "subject": df["subject"], "text": df["problem"] + "\n" + df["solution"]})


def ifeval() -> pd.DataFrame:
    root = local_dataset_dir("google/IFEval")
    rows = [json.loads(line) for line in open(os.path.join(root, "ifeval_input_data.jsonl"))]
    return pd.DataFrame({"id": [f"ifeval:{r['key']}" for r in rows],
                         "prompt": [r["prompt"] for r in rows],
                         "instruction_id_list": [r["instruction_id_list"] for r in rows],
                         "kwargs": [r["kwargs"] for r in rows],
                         "text": [r["prompt"] for r in rows]})


def _evalplus(repo: str, tag: str) -> pd.DataFrame:
    root = local_dataset_dir(repo)
    df = pd.read_parquet(sorted(glob.glob(os.path.join(root, "data", "*.parquet")))[0])
    sol = df["canonical_solution"] if "canonical_solution" in df else df.get("code", "")
    return pd.DataFrame({"id": f"{tag}:" + df["task_id"].astype(str), "prompt": df["prompt"],
                         "entry_point": df.get("entry_point"),
                         "text": df["prompt"].astype(str) + "\n" + sol.astype(str)})


def humanevalplus() -> pd.DataFrame:
    return _evalplus("evalplus/humanevalplus", "humanevalplus")


def mbppplus() -> pd.DataFrame:
    return _evalplus("evalplus/mbppplus", "mbppplus")


def decontam_sources(gsm8k_dev: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """Benchmark texts to decontaminate against (PLAN §2.1 + approved decision 11)."""
    out = {"gsm8k_test": gsm8k_test()["text"].tolist(), "math500": math500()["text"].tolist(),
           "humanevalplus": humanevalplus()["text"].tolist(),
           "mbppplus": mbppplus()["text"].tolist(), "ifeval": ifeval()["text"].tolist()}
    if gsm8k_dev is not None:
        out["gsm8k_train_dev"] = (gsm8k_dev["question"] + "\n" + gsm8k_dev["answer"]).tolist()
    return out


def _raw_evalplus(task: str) -> pd.DataFrame:
    """EvalPlus rows with their test suites: task_id, prompt, entry_point (HumanEval+),
    test_list / test_imports (MBPP+), test, and the canonical solution."""
    repo = {"humanevalplus": "evalplus/humanevalplus", "mbppplus": "evalplus/mbppplus"}[task]
    root = local_dataset_dir(repo)
    df = pd.read_parquet(sorted(glob.glob(os.path.join(root, "data", "*.parquet")))[0])
    if task == "humanevalplus":
        df["canonical"] = df["prompt"] + df["canonical_solution"]
    else:
        df["canonical"] = df["code"]
        df["entry_point"] = None
    return df
