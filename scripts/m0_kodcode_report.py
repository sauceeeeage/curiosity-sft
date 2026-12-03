"""M0 data report, KodCode part: counts by subset/style/difficulty, the filter
funnel (incl. third-party-library drops per subset), token lengths and share lost
at each max length, and a sandbox check that reference solutions pass their tests.

Writes results/m0/kodcode_*.csv and results/m0/kodcode_summary.json.
Usage: uv run python scripts/m0_kodcode_report.py
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from curiosity.data.chat import tokenize_chat
from curiosity.data.kodcode import annotate, load_kodcode, test_file, to_messages
from curiosity.eval.sandbox import run_tests

OUT = "results/m0"
LEN_SAMPLE = 3000
REF_CHECK = 150


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B-SFT", local_files_only=True)
    df = annotate(load_kodcode(["style", "subset", "question_id", "question", "solution",
                                "test", "test_info", "gpt_difficulty"]))
    summary = {"rows_train_split": len(df)}

    pd.crosstab([df["style"], df["subset"]], df["gpt_difficulty"], margins=True).to_csv(
        f"{OUT}/kodcode_counts.csv")

    ins = df[df["style"] == "instruct"]
    funnel = ins.groupby("subset").agg(
        instruct=("question_id", "size"),
        no_solution_import=("imports_solution", lambda s: int((~s).sum())),
        parse_error=("parse_ok", lambda s: int((~s).sum())),
        needs_third_party=("needs_third_party", "sum"),
        kept=("keep_base", "sum"),
    )
    funnel.loc["TOTAL"] = funnel.sum()
    funnel.to_csv(f"{OUT}/kodcode_funnel.csv")
    tp = pd.Series([m for lst in ins["third_party"] for m in lst]).value_counts().head(25)
    tp.to_csv(f"{OUT}/kodcode_third_party_modules.csv", header=["n_problems"])

    kept = df[df["keep_base"]]
    by_diff = kept["gpt_difficulty"].value_counts().to_dict()
    summary["kept_instruct_by_difficulty"] = {k: int(v) for k, v in by_diff.items()}

    len_rows = []
    for diff in ["easy", "medium", "hard"]:
        s = kept[kept["gpt_difficulty"] == diff].sample(n=min(LEN_SAMPLE, by_diff.get(diff, 0)),
                                                        random_state=0)
        lens = np.array([
            len(tokenize_chat(to_messages(q, sig, sol), tok).input_ids)
            for q, sig, sol in zip(s["question"], s["signature"], s["solution"])
        ])
        len_rows.append({"difficulty": diff, "n_sampled": len(s), "tok_mean": lens.mean(),
                         "tok_median": np.median(lens), "tok_p90": np.percentile(lens, 90),
                         "lost_at_1024": np.mean(lens > 1024), "lost_at_1536": np.mean(lens > 1536),
                         "lost_at_2048": np.mean(lens > 2048)})
    pd.DataFrame(len_rows).to_csv(f"{OUT}/kodcode_lengths.csv", index=False, float_format="%.4f")

    # Sandbox sanity check: reference solutions should pass their own tests.
    ref = pd.concat([kept[kept["gpt_difficulty"] == d].sample(n=REF_CHECK, random_state=1)
                     for d in ["easy", "medium"]])
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda r: run_tests(r[0], test_file(r[1])), zip(ref["solution"], ref["test"])))
    status = pd.Series([r.status for r in res]).value_counts().to_dict()
    summary["reference_solution_check"] = {
        "n": len(res), "pass_rate": float(np.mean([r.passed for r in res])), "status": status,
        "failed_ids": [qid for qid, r in zip(ref["question_id"], res) if not r.passed][:20],
    }
    with open(f"{OUT}/kodcode_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(funnel.to_string())
    print(pd.DataFrame(len_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
