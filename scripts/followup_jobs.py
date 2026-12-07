"""Write the follow-up queue's job list (logs/followups/jobs.json) for the items that are ready.

The queue (scripts/followup_queue.py) re-reads the file before every job and runs the first job, in
file order, that hasn't run yet. The file is replaced atomically, never edited in place.

Order: item 6 first (it needed no new code and started the queue), then the items in the user's
priority order 1, 2, 3, 4, 5, 7. Added after the 16:44 power outage, between 5 and 7: item 1R, item 1's
20 adapters scored on the rebuilt fresh sets (data/fresh_tests_rebuild) as a robustness check; the
original sets stay primary. Each new sampler gets a 2-minute smoke test (--fast-dev-run)
before its runs, which wait for it. Scoring jobs for the fresh test sets are added once the sets
exist, after the training runs they score.

Expected times (s) are measured wall times of the same kind of job (see EXPECTED), so the hard
timeout (2 x expected + 5 min) leaves room.

Usage: uv run python scripts/followup_jobs.py --enable 6 1 2 ...   [--print]
"""

import argparse
import json
import os

OUT = "logs/followups"
JOBS = f"{OUT}/jobs.json"
ORDER = ["6", "1", "2", "3", "4", "5", "WC", "1R", "SN", "RS", "C", "E2", "7"]  # 1R (after the outage): item 1 on the rebuilt
# sets; WC (added later, post hoc): WC-ONCE, seeds 0-4; SN and RS (post hoc, Dec 6 evening): SHORT-N and
# RAND-STEPS, seeds 5-9. Items 3, 4 and 7 were cancelled for scope.

# Measured wall times (s), queue logs:
EXPECTED = {
    "train_full": 810,   # RAND/T-LEARN at F: logs/overnight/queue.log 763-810 s
    "train_half": 600,   # RAND at 0.5 F: 810 s minus half of the ~480 s of training, rounded up
    "score_adapter": 150,  # scoring one adapter on both fresh sets (5,200 examples); estimate
    "smoke": 240,        # --fast-dev-run: about 2 min (last night's T-LEARN junk20 smoke test)
}
SMOKE = {  # a 2-minute smoke test of each new sampler before its runs (job id -> config)
    "pretrain-t-main": "configs/fu-main/pretrain-t.yaml",
    "pretrain-t-junk20": "configs/fu-junk20/pretrain-t-s0.yaml",
    "mix-t": "configs/fu-main/mix-t.yaml",
    "rand-short": "configs/fu-main/rand-short.yaml",
    "wc-once": "configs/fu-main/wc-once.yaml",
    "short-n": "configs/fu-shortn/rand-short-s5.yaml",
    "rand-steps": "configs/fu-steps/rand-s5.yaml",
    "rand-short-junk20": "configs/fu-junk20/rand-short.yaml",
}
FRESH_READY = os.path.exists("data/fresh_tests/manifest.json")


def train(item, config, seed, kind="train_full", after=()):
    tag = os.path.splitext(os.path.basename(config))[0]
    exp = os.path.basename(os.path.dirname(config))
    return {"id": f"i{item}-{exp}-{tag}-s{seed}", "item": item, "kind": "train", "config": config,
            "seed": seed, "expected_s": EXPECTED[kind], "after": list(after)}


def smoke(item, key):
    return {"id": f"smoke-{key}", "item": item, "kind": "cmd", "expected_s": EXPECTED["smoke"],
            "cmd": ["python", "-m", "curiosity.run", "--config", SMOKE[key], "--seed", "0", "--fast-dev-run"]}


def spec(config, seed):
    """<exp>/<method>/<seed> of a config's run (the scorer finds the directory when it starts)."""
    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    return f"{cfg['exp']}/{cfg['method']}/{seed}"


def runs_of(exp, method, seeds):
    from curiosity.runlog import find_existing_run

    for s in seeds:
        d = find_existing_run("runs", exp, method, s)
        assert d and os.path.exists(os.path.join(d, "final", "adapter_model.safetensors")), (exp, method, s)
    return [f"{exp}/{method}/{s}" for s in seeds]


def trained_and_scored(item, configs_seeds, smoke_key, name, extra=()):
    """Training jobs (after their smoke test) and, once the fresh sets exist, one scoring job
    (plus existing adapters the item compares with on the fresh sets, `extra`)."""
    jobs = [smoke(item, smoke_key)]
    jobs += [train(item, c, s, after=[f"smoke-{smoke_key}"]) for c, s in configs_seeds]
    if FRESH_READY:
        jobs.append(score(item, name, [spec(c, s) for c, s in configs_seeds], after=[j["id"] for j in jobs[1:]],
                          check=True))
        if extra:
            jobs.append(score(item, f"{name}-comparisons", list(extra)))
    return jobs


# Item 7: every other saved main-pool LoRA adapter, most important first (Exp 1a, Exp 3 teachers,
# Exp 1b, FULL, Exp 2 orders, the tau and secondary-budget runs, then the M2 tuning runs). M5's
# full fine-tuning runs kept no final weights.
ITEM7 = [("exp1a", m) for m in ("unif", "wc-count", "lp-rel", "gold-ref", "high-loss", "lp-abs", "wc-adam",
                                 "mid-ppl", "static-e2h")] + \
        [("exp3", m) for m in ("t-excess", "t-llm", "t-llm-blind", "t-llm-shuffled")] + \
        [("exp1b", "lp-solve"), ("exp1b", "gold-solve"), ("full", "full")] + \
        [("exp2", m) for m in ("order-original", "order-shuffled", "order-reversed", "order-easy-to-hard")] + \
        [("exp2-followup", "order-easy-to-hard-clean"), ("exp2-followup", "order-hard-to-easy-clean"),
         ("exp2-lpabs", "order-shuffled"), ("exp2-constlr", "order-original"), ("exp2-constlr", "order-shuffled"),
         ("exp2-followup-constlr", "order-easy-to-hard-clean"), ("secondary", "wc-count"),
         ("tau-sens0.25", "wc-count"), ("tau-sens1.0", "wc-count")] + \
        [(f"tune-lr{x}", "rand") for x in ("1e-4", "2e-4", "4e-4", "5e-5")] + \
        [(f"tune-tau{x}", "lp-rel") for x in ("0.25", "0.5", "1.0")]


def saved_seeds(exp, method):
    from curiosity.analysis.load import finished_runs

    return sorted(r["seed"] for r in finished_runs(exp) if r["method"] == method
                  and os.path.exists(os.path.join(r["dir"], "final", "adapter_model.safetensors")))


def score(item, name, runs, after=(), check=False, tag=""):
    """Score each run's final adapter on the fresh sets (scripts/followup_score.py); with `check`,
    the first adapter must also reproduce its logged old held-out loss. tag "_rebuild" = the rebuilt sets."""
    outs = [f"results/followups/scores{tag}/{r.replace('/', '_', 1).replace('/', '_s')}.json" for r in runs]
    n = len(runs)
    extra = ["--fresh-dir", "data/fresh_tests_rebuild", "--tag", tag] if tag else []
    return {"id": f"i{item}-score-{name}", "item": item, "kind": "cmd",
            "cmd": ["python", "scripts/followup_score.py", *(["--check-first"] if check else []), *extra, "--runs", *runs],
            "outputs": outs, "after": list(after), "expected_s": 60 * (2 if check else 1) + n * EXPECTED["score_adapter"]}


def item_jobs(item):
    item = str(item)
    if item == "WC":  # WC-ONCE, seeds 0-4; WC-Count's own adapters are scored too, for the fresh-set comparison
        return trained_and_scored("WC", [("configs/fu-main/wc-once.yaml", s) for s in range(5)], "wc-once",
                                  "wc-once", runs_of("exp1a", "wc-count", range(5)) if FRESH_READY else ())
    if item == "SN":  # SHORT-N: one config per seed (RAND's example count on that seed)
        return trained_and_scored("SN", [(f"configs/fu-shortn/rand-short-s{s}.yaml", s) for s in range(5, 10)],
                                  "short-n", "short-n")
    if item == "RS":  # RAND-STEPS: one config per seed (batch size matching RAND-short's step count)
        return trained_and_scored("RS", [(f"configs/fu-steps/rand-s{s}.yaml", s) for s in range(5, 10)],
                                  "rand-steps", "rand-steps")
    if item == "C":  # RAND-short on junk20: scored on the clean held-out set inside each run (no fresh scoring)
        jobs = [smoke("C", "rand-short-junk20")]
        jobs += [train("C", "configs/fu-junk20/rand-short.yaml", s, after=["smoke-rand-short-junk20"]) for s in range(5)]
        return jobs
    if item == "E2":  # WC-Count's length pull at its round-1 point, seeds 0 and 1
        return [{"id": f"iE2-wc-length-s{s}", "item": "E2", "kind": "cmd", "expected_s": 420,
                 "cmd": ["python", "scripts/followup_e2_wc_length.py", "--seed", str(s)],
                 "outputs": [f"results/followups/e2_wc_length_s{s}.json"]} for s in (0, 1)]
    if item == "1R":
        assert os.path.exists("data/fresh_tests_rebuild/manifest.json")
        order = list(range(5, 10)) + list(range(5))
        return [score("1R", f"pair-s{s}", runs_of("exp1a", "rand", [s]) + runs_of("exp3", "t-learn", [s]),
                      tag="_rebuild") for s in order]
    item = int(item)
    if item == 6:
        jobs = [train(6, "configs/fu-half/rand.yaml", s, "train_half") for s in (0, 1, 2)]
        if FRESH_READY:  # FULL is the 5F anchor of analysis B, so it is scored here too
            jobs.append(score(6, "rand-half", [spec("configs/fu-half/rand.yaml", s) for s in (0, 1, 2)]
                              + runs_of("full", "full", [0]), after=[j["id"] for j in jobs], check=True))
        return jobs
    if item == 1:
        assert FRESH_READY
        order = list(range(5, 10)) + list(range(5))  # new seeds first, a RAND/T-LEARN pair per job
        return [score(1, f"pair-s{s}", runs_of("exp1a", "rand", [s]) + runs_of("exp3", "t-learn", [s]),
                      check=(s == order[0])) for s in order]
    if item == 2:
        return trained_and_scored(2, [("configs/fu-main/pretrain-t.yaml", s) for s in range(5, 10)],
                                  "pretrain-t-main", "pretrain-t-main")
    if item == 3:
        extra = [r for m in ("rand", "t-learn", "unif") for r in runs_of("junk20", m, range(5))]
        return trained_and_scored(3, [(f"configs/fu-junk20/pretrain-t-s{s}.yaml", s) for s in range(5)],
                                  "pretrain-t-junk20", "pretrain-t-junk20", extra if FRESH_READY else ())
    if item == 4:
        return trained_and_scored(4, [("configs/fu-main/mix-t.yaml", s) for s in range(5, 10)], "mix-t", "mix-t")
    if item == 5:
        return trained_and_scored(5, [("configs/fu-main/rand-short.yaml", s) for s in range(5, 10)],
                                  "rand-short", "rand-short")
    if item == 7:
        assert FRESH_READY
        jobs = []
        for exp, m in ITEM7:
            seeds = saved_seeds(exp, m)
            jobs.append(score(7, f"{exp}-{m}", runs_of(exp, m, seeds), check=not jobs))
        return jobs
    raise ValueError(f"item {item} is not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enable", nargs="+", required=True)
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--table", action="store_true", help="print the queue per item as a markdown table")
    args = ap.parse_args()
    jobs = [j for it in ORDER if it in args.enable for j in item_jobs(it)]
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    if args.print:
        print(json.dumps(jobs, indent=1))
        return
    if args.table:
        what = {"C": "RAND-short on junk20 (post hoc), seeds 0-4 (+ smoke); clean held-out loss from the runs",
                "E2": "WC-Count's length pull at its round-1 point (post hoc), seeds 0-1",
                "SN": "SHORT-N (post hoc): RAND-short stopped at RAND's example count, seeds 5-9 (+ smoke, scoring)",
                "RS": "RAND-STEPS (post hoc): RAND at F, batch matched to RAND-short's steps, seeds 5-9 (+ smoke, scoring)",
                "WC": "WC-ONCE (post hoc), main pool, seeds 0-4 (+ smoke test, scoring; WC-Count 0-4 scored too)",
                "1R": "item 1's 20 adapters on the rebuilt fresh sets (robustness check; originals stay primary)",
                6: "RAND at 0.5F, seeds 0-2 (+ scoring them and FULL on the fresh sets)",
                1: "score RAND and T-LEARN seeds 0-9 on the fresh sets (20 adapters)",
                2: "PRETRAIN-T, main pool, seeds 5-9 (+ smoke test, scoring)",
                3: "PRETRAIN-T, junk20, seeds 0-4 (+ smoke test, scoring; junk20 RAND/T-LEARN/UNIF scored too)",
                4: "MIX-T, main pool, seeds 5-9 (+ smoke test, scoring)",
                5: "RAND-short, main pool, seeds 5-9 (+ smoke test, scoring)",
                7: "score every other saved main-pool adapter on the fresh sets"}
        print("| Order | Item | What | Jobs | Estimated GPU time (h) |\n|---|---|---|---|---|")
        for k, it in enumerate([i for i in ORDER if i in args.enable], 1):
            js = [j for j in jobs if str(j["item"]) == it]
            print(f"| {k} | {it} | {what[it if it in ('1R', 'WC', 'SN', 'RS', 'C', 'E2') else int(it)]} | {len(js)} | {sum(j['expected_s'] for j in js) / 3600:.2f} |")
        print(f"| | | **total** | {len(jobs)} | **{sum(j['expected_s'] for j in jobs) / 3600:.2f}** |")
        return
    os.makedirs(OUT, exist_ok=True)
    tmp = JOBS + ".tmp"
    with open(tmp, "w") as f:
        json.dump(jobs, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, JOBS)
    fd = os.open(OUT, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    total = sum(j["expected_s"] for j in jobs)
    print(f"{len(jobs)} jobs, expected {total / 3600:.2f} h in all -> {JOBS}")


if __name__ == "__main__":
    main()
