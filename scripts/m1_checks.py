"""M1 acceptance checks (PLAN §14) computed from runs/ alone.

3. All methods end within 1% of the same total FLOPs, LR decay finished, RAND trains on
   more examples.
4. Target loss falls under RAND; NOISE probe loss never drops meaningfully below the
   uniform-guessing level.
5. HIGH-LOSS spends clearly more of its budget on NOISE than RAND; LP-rel's NOISE share
   falls to about RAND's level or below after the first few rounds.
Also: per-run summary table, generation-eval scores, wall time.
(Check 2, determinism and resume, is tests/test_determinism_gpu.py plus the seed
comparison below; checks 6–7 are the pytest suite and the wall-time total.)

Usage: uv run python scripts/m1_checks.py --exp mvp
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from curiosity.analysis.load import (
    cluster_ids,
    finished_runs,
    probe_losses,
    selection,
    target_loss_curve,
    window_shares,
)

MEANINGFUL = 0.05  # nats: "meaningfully below" the uniform-guessing loss
N_WINDOWS = 8


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v)
                                        for v in r) + " |")
    return "\n".join(lines)


def write_tables(df: pd.DataFrame, out: str) -> None:
    """Markdown tables for the milestone report: per run, and mean ± std per method."""
    cols = ["examples", "overhead_share", "target_loss_end", "noise_share_total",
            "noise_share_windows_4to8", "repeat_share_total", "noise_probe_min", "gsm8k_dev",
            "kodcode_heldout", "wall_clock_min"]
    g = df.groupby("method")[cols]
    mean, std = g.mean(), g.std(ddof=1)
    ms = pd.DataFrame({c: [f"{mean.loc[m, c]:.4f} ± {std.loc[m, c]:.4f}" for m in mean.index]
                       for c in cols}, index=mean.index).reset_index()
    text = ("### Per run\n\n" + _md(df) + "\n\n### Mean ± std over seeds (n = "
            f"{df.groupby('method').size().min()})\n\n" + _md(ms) + "\n")
    ref = os.path.join(out, "ref_probe_losses.csv")
    if os.path.exists(ref):
        text += "\n### AI2-SFT vs base-model probe losses (8 loss probes per cluster)\n\n" + \
            _md(pd.read_csv(ref)) + "\n"
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="mvp")
    args = ap.parse_args()
    runs = finished_runs(args.exp)
    ids = cluster_ids(runs[0]["cfg"])
    nc = ids["repeat"] + 1
    rows, sels = [], {}
    for r in runs:
        s = r["summary"]
        tl = target_loss_curve(r)
        pl = probe_losses(r)
        noise_pl = pl[pl["cluster"] == ids["noise"]]["probe_loss"]
        sel = selection(r)
        sels[(r["method"], r["seed"])] = sel
        sh = window_shares(sel, N_WINDOWS, nc)
        peak_lr = r["cfg"]["optim"]["lr"]
        rows.append({
            "method": r["method"], "seed": r["seed"], "steps": s["steps"],
            "examples": s["examples_trained"], "charged_over_F": s["charged_over_budget"],
            "final_lr_over_peak": s["final_lr"] / peak_lr,
            "overhead_share": (s["compute"]["flops"].get("probe", 0.0)) / s["budget_flops"],
            "target_loss_r0": tl["target_loss"].iloc[0], "target_loss_end": tl["target_loss"].iloc[-1],
            "noise_probe_r0": noise_pl.iloc[0], "noise_probe_min": noise_pl.min(),
            "noise_share_total": float((sel["cluster"] == ids["noise"]).mean()),
            "repeat_share_total": float((sel["cluster"] == ids["repeat"]).mean()),
            "noise_share_windows_4to8": float(sh[3:, ids["noise"]].mean()),
            "gsm8k_dev": s["generation_evals"].get("gsm8k_dev"),
            "kodcode_heldout": s["generation_evals"].get("kodcode_heldout"),
            "wall_clock_min": s["wall_clock_s"] / 60,
        })
    df = pd.DataFrame(rows)
    out = os.path.join("results", args.exp)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "runs_summary.csv"), index=False, float_format="%.5f")

    u = ids["uniform_guess_loss"]
    by_m = df.groupby("method")
    rand_ex = df[df.method == "rand"]["examples"].min()
    others_ex = df[df.method != "rand"]["examples"].max()
    noise_tot = by_m["noise_share_total"].mean()
    noise_late = by_m["noise_share_windows_4to8"].mean()
    same_seed_diff = {}
    for m in df.method.unique():
        a, b = sels.get((m, 0)), sels.get((m, 1))
        if a is not None and b is not None:
            same_seed_diff[m] = bool(not np.array_equal(a["cluster"].to_numpy()[:64],
                                                         b["cluster"].to_numpy()[:64])
                                     or len(a) != len(b))
    checks = {
        "3_flops_within_1pct": bool((df["charged_over_F"].sub(1).abs() <= 0.01).all()),
        "3_lr_decay_finished": bool((df["final_lr_over_peak"].sub(0.1).abs() < 0.005).all()),
        "3_rand_trains_more_examples": bool(rand_ex > others_ex),
        "4_target_loss_falls_under_rand": bool(
            (df[df.method == "rand"]["target_loss_end"] < df[df.method == "rand"]["target_loss_r0"]).all()),
        "4_noise_never_meaningfully_below_uniform": bool((df["noise_probe_min"] > u - MEANINGFUL).all()),
        "4_noise_probe_min_minus_uniform": float(df["noise_probe_min"].min() - u),
        "5_noise_share_total_by_method": noise_tot.to_dict(),
        "5_noise_share_after_round3_by_method": noise_late.to_dict(),
        "5_high_loss_more_noise_than_rand": bool(noise_tot.get("high-loss", 0) > 2 * noise_tot.get("rand", 1)),
        "5_lp_rel_noise_at_or_below_rand_after_round3": bool(
            noise_late.get("lp-rel", 1) <= noise_late.get("rand", 0) * 1.25),
        "2_seeds_differ_per_method": same_seed_diff,
        "7_total_wall_clock_min": float(df["wall_clock_min"].sum()),
        "rand_examples_min": int(rand_ex), "others_examples_max": int(others_ex),
    }
    with open(os.path.join(out, "acceptance.json"), "w") as f:
        json.dump(checks, f, indent=2)
    write_tables(df, out)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
