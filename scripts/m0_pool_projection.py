"""Project the pool's composition and mean example length under two length rules:
A) 1,024 tokens for every source; B) 1,536 for the math sources that lose > 25% at
1,024 (PLAN §2.1), 1,024 elsewhere. Quotas follow the Tulu mixture's source sizes
(natural mix), drawn from the examples that fit.

Writes results/m0/pool_projection.csv. Usage: uv run python scripts/m0_pool_projection.py
"""

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from curiosity.data.chat import tokenize_chat
from curiosity.data.kodcode import annotate, load_kodcode, to_messages
from curiosity.data.tulu import DROP_SOURCES, load_tulu

LONG_MATH = {"ai2-adapt-dev/personahub_math_v5_regen_149960",
             "ai2-adapt-dev/tulu_v3.9_personahub_math_interm_algebra_20k"}
SAMPLE = 3000
KOD_SHARE = 0.10


def main():
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)
    tulu = load_tulu()
    tulu = tulu[~tulu["source"].isin(DROP_SOURCES)]
    sizes = tulu["source"].value_counts()
    rows = []
    for src, g in tulu.groupby("source"):
        s = g.sample(n=min(SAMPLE, len(g)), random_state=0)
        lens = np.array([len(tokenize_chat([dict(m) for m in msgs], tok).input_ids)
                         for msgs in s["messages"]])
        share = (1 - KOD_SHARE) * sizes[src] / sizes.sum()
        for rule, limit in [("A_1024", 1024), ("B_1536_long_math", 1536 if src in LONG_MATH else 1024)]:
            fit = lens[lens <= limit]
            rows.append({"rule": rule, "source": src, "limit": limit, "pool_share": share,
                         "fit_rate": len(fit) / len(lens), "mean_tokens_fit": fit.mean()})
    kod = annotate(load_kodcode(["style", "question_id", "question", "solution", "test",
                                 "test_info", "gpt_difficulty"]))
    kod = kod[kod["keep_base"] & kod["gpt_difficulty"].isin(["easy", "medium"])]
    s = kod.sample(n=SAMPLE, random_state=0)
    lens = np.array([len(tokenize_chat(to_messages(q, sig, sol), tok).input_ids)
                     for q, sig, sol in zip(s["question"], s["signature"], s["solution"])])
    fit = lens[lens <= 1024]
    for rule in ["A_1024", "B_1536_long_math"]:
        rows.append({"rule": rule, "source": "kodcode", "limit": 1024, "pool_share": KOD_SHARE,
                     "fit_rate": len(fit) / len(lens), "mean_tokens_fit": fit.mean()})
    df = pd.DataFrame(rows)
    df.to_csv("results/m0/pool_projection.csv", index=False, float_format="%.4f")
    for rule, g in df.groupby("rule"):
        mean = (g["pool_share"] * g["mean_tokens_fit"]).sum() / g["pool_share"].sum()
        print(f"{rule}: projected pool mean tokens = {mean:.1f}")


if __name__ == "__main__":
    main()
