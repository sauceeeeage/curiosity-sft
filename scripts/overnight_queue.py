"""Overnight GPU queue, Dec 6 2026 (follow-ups after Exp 3; docs/reports/overnight_2026-12-06.md).

One GPU job at a time, in this order:
  1. junk20: T-LEARN s0, s1, s2; then RAND, UNIF, T-LEARN s3; then RAND, UNIF, T-LEARN s4
  2. main pool, in pairs: RAND s5, T-LEARN s5, RAND s6, T-LEARN s6, ... s9
  3. if time remains: junk20 WC-Count s3, s4

Clock rules (the GPU must be free by 12:00):
- Before each run: start it only if now + expected duration < 11:45, where the expected duration
  is the longest measured wall time of the same kind of run (queue logs, listed in EXPECTED) plus
  15%. Tonight's own finished runs of the same kind raise it if they took longer. In part 2 the
  check covers the whole pair before its RAND run starts, so a cutoff leaves only complete pairs.
  The first run that fails the check is skipped together with everything after it.
- Each run is a new process group with a hard timeout: min(2 x measured, time left until 11:50).
  On timeout the group gets SIGTERM, then SIGKILL 30 s later, so nothing of ours runs past 11:51.
- A killed or crashed run is incomplete: its directory moves to runs/_failed/ (so no analysis can
  read it). A crashed (or hung) run is retried once from scratch if the clock allows; a run killed
  at the deadline is not. In part 2, if a pair's RAND run is incomplete, its T-LEARN run is skipped.

Stopping: `touch logs/overnight/STOP` stops after the current run; `kill <queue PID>` (in
logs/overnight/queue.pid) stops at once: the current run's process group is terminated and the run
marked incomplete.
Status: logs/overnight/queue.log (events), logs/overnight/status.json (one record per run).

Usage (in tmux): uv run python scripts/overnight_queue.py      # --plan prints the schedule only
"""

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time

from curiosity.runlog import find_existing_run

DAY = dt.date(2026, 12, 6)
LAST_FINISH = dt.datetime.combine(DAY, dt.time(11, 45))
HARD_KILL = dt.datetime.combine(DAY, dt.time(11, 50))
MARGIN = 1.15
OUT = "logs/overnight"
STOP = f"{OUT}/STOP"

# Longest measured wall time (s) of the same kind of run, from the queue logs ("ok ... in Ns").
EXPECTED = {
    ("junk20", "rand"): 822,      # logs/junk_queue.log: 822, 798, 796
    ("junk20", "unif"): 801,      # 796, 801, 798
    ("junk20", "wc-count"): 787,  # 786, 780, 787
    ("junk20", "t-learn"): 790,   # no junk20 T-LEARN yet: main-pool T-LEARN, logs/m7_queue.log and
                                  # logs/exp3_tlearn_s34.log: 768, 779, 775, 783, 790 (junk20 and
                                  # main-pool runs of the same method take the same time)
    ("exp1a", "rand"): 807,       # logs/m3_queue.log: 807, 796, 797, 799, 798
    ("exp3", "t-learn"): 790,     # 768, 779, 775, 783, 790
}


def plan():
    q = [("junk20", "t-learn", s, 1, None) for s in (0, 1, 2)]
    for s in (3, 4):
        q += [("junk20", m, s, 1, None) for m in ("rand", "unif", "t-learn")]
    for s in range(5, 10):
        q += [("exp1a", "rand", s, 2, f"pair{s}"), ("exp3", "t-learn", s, 2, f"pair{s}")]
    q += [("junk20", "wc-count", s, 3, None) for s in (3, 4)]
    return [dict(exp=e, method=m, seed=s, part=p, pair=pr) for e, m, s, p, pr in q]


def now():
    return dt.datetime.now()


def log(msg):
    line = f"[{now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(f"{OUT}/queue.log", "a") as f:
        f.write(line + "\n")


def expected_s(job, measured):
    k = (job["exp"], job["method"])
    return MARGIN * max([EXPECTED[k]] + measured.get(k, []))


def our_gpu_procs():
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if "python" in ln.lower() or "vllm" in ln.lower()]


class Queue:
    def __init__(self):
        self.child = None
        self.status = []
        self.measured = {}
        signal.signal(signal.SIGTERM, self.on_term)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def save(self):
        with open(f"{OUT}/status.json", "w") as f:
            json.dump(self.status, f, indent=1, default=str)

    def kill_child(self):
        if self.child and self.child.poll() is None:
            pg = os.getpgid(self.child.pid)
            os.killpg(pg, signal.SIGTERM)
            try:
                self.child.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(pg, signal.SIGKILL)
                self.child.wait()

    def on_term(self, *_):
        log("SIGTERM received: stopping the current run and the queue")
        self.kill_child()
        if self.status and self.status[-1].get("outcome") == "running":
            self.mark_incomplete(self.status[-1], "stopped (SIGTERM)")
        self.save()
        log("OVERNIGHT_QUEUE_STOPPED")
        sys.exit(1)

    def mark_incomplete(self, rec, why):
        """Label the run incomplete and move tonight's directory out of runs/ (never an older one)."""
        rec["outcome"] = f"incomplete: {why}"
        d = find_existing_run("runs", rec["exp"], rec["method"], rec["seed"])
        if d and os.path.basename(d).startswith(DAY.strftime("%Y%m%d")) and rec.get("moved") is None:
            os.makedirs("runs/_failed", exist_ok=True)
            dest = f"runs/_failed/overnight_{os.path.basename(d)}_attempt{rec['attempt']}"
            shutil.move(d, dest)
            rec["moved"] = dest
        self.save()

    def run_one(self, job, attempt):
        exp, method, seed = job["exp"], job["method"], job["seed"]
        rec = {**job, "attempt": attempt, "start": now().isoformat(timespec="seconds"), "outcome": "running"}
        self.status.append(rec)
        self.save()
        cfg = f"configs/{exp}/{method}.yaml"
        logf = f"logs/{exp}/{method}_s{seed}.log"
        os.makedirs(f"logs/{exp}", exist_ok=True)
        limit = min(2 * EXPECTED[(exp, method)], (HARD_KILL - now()).total_seconds())
        rec["timeout_s"] = round(limit)
        log(f"start {exp} {method} s{seed} (attempt {attempt}; hard timeout {limit / 60:.1f} min) -> {logf}")
        t = time.time()
        with open(logf, "a") as f:
            self.child = subprocess.Popen([sys.executable, "-m", "curiosity.run", "--config", cfg,
                                           "--seed", str(seed)], stdout=f, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            try:
                rc = self.child.wait(timeout=limit)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                self.kill_child()
                rc = None
        took = time.time() - t
        rec["end"] = now().isoformat(timespec="seconds")
        rec["wall_s"] = round(took)
        d = find_existing_run("runs", exp, method, seed)
        ok = (not timed_out and rc == 0 and d and os.path.exists(os.path.join(d, "summary.json")))
        if ok:
            rec["outcome"], rec["run_dir"] = "ok", d
            self.measured.setdefault((exp, method), []).append(took)
            log(f"ok {exp} {method} s{seed} in {took:.0f}s -> {d}")
        else:
            why = "killed at the hard timeout" if timed_out else f"crashed (exit {rc})"
            rec["deadline_kill"] = timed_out and limit < 2 * EXPECTED[(exp, method)]
            self.mark_incomplete(rec, why)
            log(f"INCOMPLETE {exp} {method} s{seed}: {why} after {took:.0f}s; dir moved to {rec.get('moved')}")
        self.child = None
        self.save()
        return rec

    def clock_ok(self, jobs):
        need = sum(expected_s(j, self.measured) for j in jobs)
        finish = now() + dt.timedelta(seconds=need)
        return finish < LAST_FINISH, finish

    def main(self):
        with open(f"{OUT}/queue.pid", "w") as f:
            f.write(str(os.getpid()))
        log(f"overnight queue started, PID {os.getpid()}")
        jobs = plan()
        failed_pairs = set()
        i = 0
        while i < len(jobs):
            job = jobs[i]
            if os.path.exists(STOP):
                log("STOP file found: stopping before the next run")
                self.skip_rest(jobs[i:], "STOP file")
                break
            done = find_existing_run("runs", job["exp"], job["method"], job["seed"])
            if done and os.path.exists(os.path.join(done, "summary.json")):
                log(f"[skip] already done: {done}")
                i += 1
                continue
            if job["pair"] in failed_pairs:
                self.status.append({**job, "outcome": "skipped: its pair's RAND run is incomplete"})
                log(f"skip {job['exp']} {job['method']} s{job['seed']}: pair RAND incomplete")
                self.save()
                i += 1
                continue
            # clock check (whole pair before its first run in part 2)
            group = [job]
            if job["pair"] and job["method"] == "rand" and i + 1 < len(jobs) and jobs[i + 1]["pair"] == job["pair"]:
                group = [job, jobs[i + 1]]
            fits, finish = self.clock_ok(group)
            if not fits:
                what = "pair" if len(group) == 2 else "run"
                log(f"clock: {what} starting with {job['exp']} {job['method']} s{job['seed']} would finish "
                    f"≈{finish:%H:%M} (after 11:45): skipping it and everything after it")
                self.skip_rest(jobs[i:], f"clock (expected finish {finish:%H:%M} > 11:45)")
                break
            procs = our_gpu_procs()
            if procs:
                log(f"GPU not free of python/vllm processes: {procs}; waiting 60 s")
                time.sleep(60)
                if our_gpu_procs():
                    log("still not free: stopping the queue (never two GPU jobs at once)")
                    self.skip_rest(jobs[i:], "GPU busy with another python process")
                    break
            rec = self.run_one(job, 1)
            if rec["outcome"] != "ok" and not rec.get("deadline_kill"):
                fits, finish = self.clock_ok([job])
                if fits and not os.path.exists(STOP):
                    log("retrying once from scratch")
                    rec = self.run_one(job, 2)
                else:
                    log(f"no retry (clock or STOP file; expected finish {finish:%H:%M})")
            if rec["outcome"] != "ok":
                if rec.get("deadline_kill"):
                    self.skip_rest(jobs[i + 1:], "deadline reached")
                    break
                if job["pair"] and job["method"] == "rand":
                    failed_pairs.add(job["pair"])
            i += 1
        self.save()
        left = our_gpu_procs()
        log(f"GPU python/vllm processes after the queue: {left or 'none'}")
        log("OVERNIGHT_QUEUE_DONE")

    def skip_rest(self, jobs, why):
        for j in jobs:
            self.status.append({**j, "outcome": f"skipped: {why}"})
        self.save()


def print_plan(start):
    t = start
    print(f"{'#':>2}  {'part':4}  {'run':28}  {'expected (min)':>14}  {'start':>5}  {'finish':>6}")
    for k, j in enumerate(plan(), 1):
        e = expected_s(j, {})
        f = t + dt.timedelta(seconds=e)
        name = f"{j['exp']} {j['method']} s{j['seed']}"
        print(f"{k:>2}  {j['part']:>4}  {name:28}  {e / 60:14.1f}  {t:%H:%M}  {f:%H:%M}{'  > 11:45' if f > LAST_FINISH else ''}")
        t = f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=None, help="print the schedule for a start time HH:MM and exit")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.plan:
        h, m = map(int, a.plan.split(":"))
        print_plan(dt.datetime.combine(DAY, dt.time(h, m)))
        sys.exit(0)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    Queue().main()
