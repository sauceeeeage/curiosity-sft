"""End-of-run target loss on the 500-example round subset (logging-only measurement, added for
M7's curve-based views).

Every run measures the target loss on a fixed 500-example subset of the held-out set at
rounds 0-7, and on the full 2,000-example set only at the end. The Exp 3 wall-clock and
one-time-costs-added views (PLAN §8.2) read a run's loss at a point in its last eighth,
between round 7 and the end, so they need the end point on the same 500 examples.

This loads each run's final adapter exactly as the training loop holds it (bf16 base,
fp32 LoRA weights, bf16 autocast) and measures the per-example losses on the full eval
set with the loop's own `measure_losses`. The full-set loss must reproduce the run's
logged final target loss (checked: |difference| < 1e-4), and the subset loss is the
same examples' share of that measurement.

Writes results/exp3/end_subset_loss.csv. Usage:
  uv run python scripts/end_subset_loss.py runs/<dir> [runs/<dir> ...]
"""

import argparse
import json
import os
import sys

import pandas as pd
import torch
import yaml
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from curiosity.data.dataset import load_split
from curiosity.train.loop import measure_losses
from curiosity.train.model import load_learner

OUT = "results/exp3/end_subset_loss.csv"
TOL = 1e-4


def measure(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(run_dir, "summary.json")) as f:
        logged = json.load(f)["final_target_loss"]
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True)
    ev = load_split(cfg["pool_dir"], cfg["eval"]["split"], tok)
    sub = ev.frame["round_subset"].to_numpy()
    model = load_learner(cfg["model"], cfg["mode"], cfg["lora"]["r"], cfg["lora"]["alpha"],
                         cfg["lora"]["dropout"], False)
    sd = load_file(os.path.join(run_dir, "final", "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    assert not res.unexpected_keys, res.unexpected_keys
    with torch.no_grad():
        s, c = measure_losses(model, ev, cfg["eval"]["microbatch_tokens"], tok.pad_token_id)
    full = float(s.sum() / c.sum())
    del model
    torch.cuda.empty_cache()
    return {"dir": run_dir, "exp": cfg["exp"], "method": cfg["method"], "seed": cfg["seed"],
            "n_full": len(ev), "n_subset": int(sub.sum()),
            "full_measured": full, "full_logged": logged, "full_abs_diff": abs(full - logged),
            "subset_end": float(s[sub].sum() / c[sub].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["dir"])
    rows = []
    for d in args.runs:
        d = d.rstrip("/")
        r = measure(d)
        ok = r["full_abs_diff"] < TOL
        print(f"{d}: full {r['full_measured']:.6f} (logged {r['full_logged']:.6f}, "
              f"{'ok' if ok else 'MISMATCH'}), subset end {r['subset_end']:.6f}", flush=True)
        rows.append(r)
        if not ok:
            sys.exit(f"full-set loss does not reproduce the logged value for {d}")
    df = pd.concat([old[~old["dir"].isin([r["dir"] for r in rows])], pd.DataFrame(rows)])
    df.sort_values(["exp", "method", "seed"]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
