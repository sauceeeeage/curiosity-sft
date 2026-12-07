"""E2 (post hoc, Dec 7): does WC-Count have a built-in pull toward short text? (GPU, about 5 min per seed)

1. Train WC-Count exactly as its Exp 1a runs did (configs/exp1a/wc-count.yaml, same seed) up to its round-1
   measurement at 1/8 of F (the shared uniform warmup), and stop there (`debug_stop_after_round: 1`). The
   adapter and optimizer state at that point are kept in cache/e2_wc_length/s<seed>/ckpt/ (not committed).
2. With that model and optimizer, compute WC-Count (wc_count_x1_A, the frozen variant) per cluster on its 4
   WC probes, exactly as the loop does (`_losses_with_wc`: one forward with gradients over the cluster's WC
   probes, backward of the mean token loss, `wc_numbers`), with each probe's reply cut to 64, 128 and 256
   tokens (the prompt unchanged; the first L reply tokens kept), and uncut. A probe whose reply is shorter
   than the cut is dropped at that length; the number kept is reported per cluster.
   Check: the uncut values must reproduce the logged round-1 WC-Count of the same seed's Exp 1a run.
3. Readings (fixed before the runs; computed by scripts/followup_e2_wc_length.py --analyse):
   - within clusters: if WC-Count at 256 tokens is lower than at 64 tokens in at least 75% of clusters (those
     with probes at both lengths), the score has a built-in pull toward short text;
   - across clusters at 128 tokens: rank correlation (Spearman) with the uncut WC-Count ranking of at least
     0.5: cluster differences are mostly content; at most 0.2: mostly length; in between: mixed.

Output: results/followups/e2_wc_length_s<seed>.json (written atomically).
Usage: uv run python scripts/followup_e2_wc_length.py --seed 0     (GPU)
       uv run python scripts/followup_e2_wc_length.py --analyse   (CPU: the readings over both seeds)
"""

import argparse
import json
import os
import shutil
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402

OUT = "results/followups"
CUTS = [64, 128, 256]
KEY = "wc_count_x1_A"


def cut(ids, labels, L, ignore):
    """The prompt and the first L reply tokens (label positions 1..), or None if the reply is shorter."""
    pos = [t for t in range(1, len(labels)) if labels[t] != ignore]
    if len(pos) < L:
        return None
    end = pos[L - 1] + 1
    return list(ids[:end]), list(labels[:end])


def measure(seed):
    import torch

    from curiosity.analysis.load import finished_runs
    from curiosity.config import load_config
    from curiosity.data.chat import IGNORE
    from curiosity.train.batching import collate
    from curiosity.train.loop import Run, SimulatedCrash
    from curiosity.train.losses import token_losses
    from curiosity.train.wc import wc_numbers

    torch.use_deterministic_algorithms(True)  # as curiosity.run does
    cfg = load_config("configs/exp1a/wc-count.yaml")
    cfg["debug_stop_after_round"] = 1
    path = f"cache/e2_wc_length/s{seed}"
    if os.path.exists(path):
        shutil.rmtree(path)
    r = Run(cfg, seed, path)
    r.setup()
    try:
        r.train(resume=False)
    except SimulatedCrash:
        pass
    lr = r.opt.param_groups[0]["lr"]
    P = r.probes
    wcmask = P.frame["wc_probe"].to_numpy()
    r.model.eval()

    def wc_of(items):
        ids, mask, lab = collate([a for a, _ in items], [b for _, b in items], r.pad_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, _ = token_losses(r.model, ids, mask, lab)
        (losses.sum() / losses.numel()).backward()
        out = wc_numbers(r.model, r.opt, lr)
        r.model.zero_grad(set_to_none=True)
        return float(out[KEY])

    src = [x for x in finished_runs("exp1a") if x["method"] == "wc-count" and x["seed"] == seed][0]
    logged = {}
    with open(os.path.join(src["dir"], "scores.jsonl")) as f:
        for line in f:
            x = json.loads(line)
            if x["round"] == 1 and not x["final"]:
                logged[x["cluster"]] = x[KEY]
    rows = []
    for c in sorted(np.unique(P.clusters)):
        idx = np.nonzero(wcmask & (P.clusters == c))[0]
        items = [(P.input_ids[i], P.labels[i]) for i in idx]
        reply = [sum(1 for t in range(1, len(lb)) if lb[t] != IGNORE) for _, lb in items]
        rec = {"cluster": int(c), "n_probes": len(items), "reply_tokens": reply, "uncut": wc_of(items),
               "logged_round1": logged.get(int(c))}
        for L in CUTS:
            kept = [x for x in (cut(a, b, L, IGNORE) for a, b in items) if x is not None]
            rec[f"n_{L}"] = len(kept)
            rec[f"wc_{L}"] = wc_of(kept) if kept else None
        rows.append(rec)
        print(f"cluster {c}: uncut {rec['uncut']:.6f} (logged {rec['logged_round1']}), "
              + ", ".join(f"{L}: {rec[f'wc_{L}']} (n={rec[f'n_{L}']})" for L in CUTS), flush=True)
    diff = max(abs(x["uncut"] - x["logged_round1"]) for x in rows if x["logged_round1"] is not None)
    out = {"seed": seed, "lr_at_round1": lr, "progress_at_round1": float(r.selector.progress),
           "max_abs_diff_uncut_vs_logged": diff, "clusters": rows, "ckpt": f"{path}/ckpt"}
    os.makedirs(OUT, exist_ok=True)
    tmp = f"{OUT}/e2_wc_length_s{seed}.json.tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, f"{OUT}/e2_wc_length_s{seed}.json")
    print(f"max |uncut - logged round 1| = {diff:.3e}")
    if diff > 1e-6:
        sys.exit("the uncut WC-Count does not reproduce the logged round-1 values")


def analyse():
    from scipy.stats import spearmanr

    L = ["# E2: does WC-Count have a built-in pull toward short text? (post hoc; WC-Count's round-1 point, seeds 0-1)", ""]
    for seed in (0, 1):
        p = f"{OUT}/e2_wc_length_s{seed}.json"
        if not os.path.exists(p):
            L += [f"Seed {seed}: not run yet.", ""]
            continue
        with open(p) as f:
            d = json.load(f)
        rows = [x for x in d["clusters"] if x["cluster"] < 32]  # real clusters
        both = [x for x in rows if x["wc_64"] is not None and x["wc_256"] is not None]
        k = sum(x["wc_256"] < x["wc_64"] for x in both)
        share = k / len(both) if both else float("nan")
        r128 = [x for x in rows if x["wc_128"] is not None]
        rho = spearmanr([x["wc_128"] for x in r128], [x["uncut"] for x in r128])[0]
        within = ("**built-in pull toward short text**" if share >= 0.75 else "no built-in pull toward short text by the rule")
        across = ("**mostly content**" if rho >= 0.5 else ("**mostly length**" if rho <= 0.2 else "**mixed**"))
        kept = {Lc: sum(x[f"n_{Lc}"] for x in rows) for Lc in CUTS}
        L += [f"**Seed {seed}.** Check: the uncut WC-Count reproduces the logged round-1 values (max difference "
              f"{d['max_abs_diff_uncut_vs_logged']:.1e}). Probes kept (of {sum(x['n_probes'] for x in rows)} over 32 real "
              f"clusters): {', '.join(f'{Lc} tokens: {n}' for Lc, n in kept.items())}.",
              f"- Within clusters: WC-Count at 256 tokens lower than at 64 tokens in {k} of {len(both)} clusters "
              f"({share:.0%}): {within}.",
              f"- Across clusters at 128 tokens: rank correlation with the uncut ranking {rho:.2f} "
              f"({len(r128)} clusters): {across}.", ""]
    with open(f"{OUT}/e2_wc_length.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    analyse() if a.analyse else measure(a.seed)
