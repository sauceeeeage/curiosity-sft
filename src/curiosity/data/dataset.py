"""Loading a built pool (see pool.py) and tokenizing its records for training."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from curiosity.data.chat import IGNORE, prompt_ids, tokenize_chat


@dataclass
class TokenizedSet:
    ids: list[str]
    clusters: np.ndarray
    input_ids: list[list[int]]
    labels: list[list[int]]
    n_tokens: np.ndarray
    n_trained: np.ndarray  # tokens with a label (assistant tokens)
    frame: pd.DataFrame

    def __len__(self) -> int:
        return len(self.ids)

    def subset(self, mask) -> "TokenizedSet":
        idx = np.nonzero(np.asarray(mask))[0]
        return TokenizedSet([self.ids[i] for i in idx], self.clusters[idx],
                            [self.input_ids[i] for i in idx], [self.labels[i] for i in idx],
                            self.n_tokens[idx], self.n_trained[idx],
                            self.frame.iloc[idx].reset_index(drop=True))


def tokenize_record(rec, tok) -> tuple[list[int], list[int]]:
    """Token ids and labels; NOISE records use their stored random reply tokens."""
    noise = rec.get("noise_ids")
    msgs = [dict(m) for m in rec["messages"]]
    if noise is not None and len(noise) > 0:
        p = prompt_ids(msgs[:1], tok)
        reply = [int(x) for x in noise] + [tok.eos_token_id]
        return p + reply, [IGNORE] * len(p) + reply
    t = tokenize_chat(msgs, tok)
    return t.input_ids, t.labels


def load_split(pool_dir: str, split: str, tok, max_len: int | None = None) -> TokenizedSet:
    df = pd.read_parquet(os.path.join(pool_dir, f"{split}.parquet"))
    ids, labels = [], []
    for rec in df.to_dict("records"):
        a, b = tokenize_record(rec, tok)
        if max_len is not None and len(a) > max_len:  # probes are truncated (PLAN §2.4)
            a, b = a[:max_len], b[:max_len]
        ids.append(a)
        labels.append(b)
    n_tok = np.array([len(x) for x in ids])
    n_tr = np.array([sum(1 for y in l[1:] if y != IGNORE) for l in labels])
    return TokenizedSet(df["id"].tolist(), df["cluster"].to_numpy(), ids, labels, n_tok, n_tr, df)
