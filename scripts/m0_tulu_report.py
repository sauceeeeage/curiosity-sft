"""M0 data report, Tulu part: per-source counts, token lengths, share lost at
each max length, and how often the final answer is extractable.

Writes results/m0/tulu_sources.csv. Usage: uv run python scripts/m0_tulu_report.py
"""

import os

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from curiosity.data.chat import tokenize_chat
from curiosity.data.tulu import DROP_SOURCES, load_tulu
from curiosity.eval.math_checker import extract_answer

SAMPLE_PER_SOURCE = 3000
OUT = "results/m0"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)
    df = load_tulu()
    total_kept = int((~df["source"].isin(DROP_SOURCES)).sum())
    rows = []
    for src, g in df.groupby("source"):
        s = g.sample(n=min(SAMPLE_PER_SOURCE, len(g)), random_state=0)
        lens, asst, turns, methods = [], [], [], []
        for msgs in s["messages"]:
            msgs = [dict(m) for m in msgs]
            t = tokenize_chat(msgs, tok)
            lens.append(len(t.input_ids))
            asst.append(t.n_assistant_tokens)
            turns.append(sum(m["role"] == "assistant" for m in msgs))
            last = [m for m in msgs if m["role"] == "assistant"]
            methods.append(extract_answer(last[-1]["content"])[1] if last else "none")
        lens, methods = np.array(lens), np.array(methods)
        dropped = src in DROP_SOURCES
        rows.append({
            "source": src,
            "n_total": len(g),
            "dropped_by_plan": dropped,
            "share_of_kept_mixture": 0.0 if dropped else len(g) / total_kept,
            "n_sampled": len(s),
            "tok_mean": lens.mean(),
            "tok_median": np.median(lens),
            "tok_p90": np.percentile(lens, 90),
            "asst_tok_mean": np.mean(asst),
            "multi_turn_share": np.mean(np.array(turns) > 1),
            "lost_at_1024": np.mean(lens > 1024),
            "lost_at_1536": np.mean(lens > 1536),
            "lost_at_2048": np.mean(lens > 2048),
            "ans_boxed": np.mean(methods == "boxed"),
            "ans_hash": np.mean(methods == "hash"),
            "ans_strict": np.mean((methods == "boxed") | (methods == "hash")),
            "ans_last_number": np.mean(methods == "last_number"),
        })
        print(f"{src}: n={len(g)} mean_tok={lens.mean():.0f} lost@1024={np.mean(lens > 1024):.1%} "
              f"strict_ans={rows[-1]['ans_strict']:.1%}", flush=True)
    out = pd.DataFrame(rows).sort_values("n_total", ascending=False)
    out.to_csv(f"{OUT}/tulu_sources.csv", index=False, float_format="%.4f")
    print(f"wrote {OUT}/tulu_sources.csv")


if __name__ == "__main__":
    main()
