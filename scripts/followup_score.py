"""Score saved final adapters on the fresh test sets (follow-ups after Exp 3; GPU).

Each run's final adapter is loaded exactly as the training loop holds it (bf16 base, fp32 LoRA
weights, bf16 autocast; the same code as scripts/end_subset_loss.py) and the loop's own
`measure_losses` gives per-example (summed token loss, token count) on:
- fresh_natural  (data/fresh_tests/fresh_natural.parquet, 2,000 examples in the natural mix)
- fresh_balanced (data/fresh_tests/fresh_balanced.parquet, up to 100 per real cluster)
Losses are pooled exactly like the runs' own eval: main loss = all summed token losses / all
tokens; per cluster = the same within each cluster; cluster-balanced (macro) loss = the plain mean
of the 32 real clusters' losses.

Check (--check-first): the first adapter of the call is also scored on the old held-out set (the
run's own eval split), which must reproduce its logged final target loss within 1e-4, or the call
stops. The queue turns it on for the first scoring job of each item.

Output, one pair of files per run, named <exp>_<method>_s<seed> (no date). Both are written
durably: temporary file, fsync, rename, fsync of the directory; the JSON goes last. A run is skipped
only if its JSON exists and matches its per-example arrays; otherwise it is scored again.
- results/followups/scores<tag>/<name>.json: per set n, main loss, per-cluster loss and tokens, macro
  loss, the hashes of the set files it was scored on; plus the check where it ran
- cache/followup_scores<tag>/<name>.npz: the per-example sums and counts (not committed)
--fresh-dir/--tag score on another copy of the sets: the rebuild (data/fresh_tests_rebuild, tag
"_rebuild") is a robustness check only; the original sets in data/fresh_tests are primary.

Usage: uv run python scripts/followup_score.py --runs <exp>/<method>/<seed> [...]
  (each spec is resolved to its finished run directory when the job starts)
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer

from curiosity.data.dataset import load_split
from curiosity.runlog import find_existing_run
from curiosity.train.loop import measure_losses
from curiosity.train.model import load_learner

FRESH = "data/fresh_tests"
SETS = ["fresh_natural", "fresh_balanced"]
OUT = "results/followups/scores"
CACHE = "cache/followup_scores"
TOL = 1e-4
REAL = range(32)


def summarize(data, s, c) -> dict:
    per, tok = {}, {}
    for cl in np.unique(data.clusters):
        m = data.clusters == cl
        per[int(cl)] = float(s[m].sum() / max(c[m].sum(), 1))
        tok[int(cl)] = int(c[m].sum())
    real = [per[k] for k in REAL if k in per]
    return {"n": len(data), "loss": float(s.sum() / c.sum()), "per_cluster": per, "per_cluster_tokens": tok,
            "macro": float(np.mean(real)), "n_real_clusters": len(real)}


def write_durable(path, data: bytes):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(os.path.dirname(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def valid(out, npz):
    """The score JSON parses and matches its per-example arrays."""
    try:
        with open(out) as f:
            rec = json.load(f)
        z = np.load(npz)
        return all(abs(z[f"{k}_sums"].sum() / z[f"{k}_counts"].sum() - v["loss"]) < 1e-9 for k, v in rec["sets"].items())
    except Exception:  # noqa: BLE001
        return False


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--check-first", action="store_true")
    ap.add_argument("--fresh-dir", default=FRESH)
    ap.add_argument("--tag", default="", help='"" for the primary sets, "_rebuild" for the rebuild')
    args = ap.parse_args()
    out_dir, cache_dir = OUT + args.tag, CACHE + args.tag
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(args.fresh_dir, "manifest.json")) as f:
        fresh_sha = json.load(f)["file_sha1"]
    for k in SETS:  # the files must be the ones their manifest describes
        if sha1(os.path.join(args.fresh_dir, f"{k}.parquet")) != fresh_sha[f"{k}.parquet"]:
            sys.exit(f"{args.fresh_dir}/{k}.parquet does not match its manifest")
    tok, sets, checked = None, {}, not args.check_first
    for spec in args.runs:
        exp, method, seed = spec.split("/")
        name = f"{exp}_{method}_s{seed}"
        d = find_existing_run("runs", exp, method, int(seed))
        if not d or not os.path.exists(os.path.join(d, "final", "adapter_model.safetensors")):
            sys.exit(f"{spec}: no finished run with a final adapter")
        out, npz = os.path.join(out_dir, f"{name}.json"), os.path.join(cache_dir, f"{name}.npz")
        if valid(out, npz):
            print(f"{name}: already scored", flush=True)
            continue
        t0 = time.time()
        with open(os.path.join(d, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        if cfg["mode"] != "lora":
            sys.exit(f"{d}: not a LoRA run")
        if tok is None:
            tok = AutoTokenizer.from_pretrained(cfg["tokenizer"], local_files_only=True)
            sets = {k: load_split(args.fresh_dir, k, tok) for k in SETS}
        model = load_learner(cfg["model"], cfg["mode"], cfg["lora"]["r"], cfg["lora"]["alpha"],
                             cfg["lora"]["dropout"], False)
        sd = load_file(os.path.join(d, "final", "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        assert not res.unexpected_keys, res.unexpected_keys
        mb = cfg["eval"]["microbatch_tokens"]
        rec = {"run": d, "exp": cfg["exp"], "method": cfg["method"], "seed": cfg["seed"],
               "pool_dir": cfg["pool_dir"], "fresh_dir": args.fresh_dir, "fresh_sha1": fresh_sha, "sets": {}}
        arrays = {}
        with torch.no_grad():
            if not checked:
                with open(os.path.join(d, "summary.json")) as f:
                    logged = json.load(f)["final_target_loss"]
                ev = load_split(cfg["pool_dir"], cfg["eval"]["split"], tok)
                s, c = measure_losses(model, ev, mb, tok.pad_token_id)
                full = float(s.sum() / c.sum())
                rec["check_old_heldout"] = {"measured": full, "logged": logged, "abs_diff": abs(full - logged)}
                print(f"{name}: old held-out {full:.6f} vs logged {logged:.6f}", flush=True)
                if abs(full - logged) >= TOL:
                    sys.exit(f"{d}: the old held-out loss does not reproduce the logged value")
                checked = True
            for k, data in sets.items():
                s, c = measure_losses(model, data, mb, tok.pad_token_id)
                rec["sets"][k] = summarize(data, s, c)
                arrays[f"{k}_sums"], arrays[f"{k}_counts"] = s, c
        del model
        torch.cuda.empty_cache()
        rec["wall_s"] = round(time.time() - t0, 1)
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        write_durable(npz, buf.getvalue())
        write_durable(out, json.dumps(rec, indent=1).encode())
        print(f"{name}: " + ", ".join(f"{k} {v['loss']:.5f} / macro {v['macro']:.5f}" for k, v in rec["sets"].items())
              + f" ({rec['wall_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
