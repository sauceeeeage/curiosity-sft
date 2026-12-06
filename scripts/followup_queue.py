"""GPU queue for the Dec 6 afternoon batch (follow-ups after Exp 3; docs/reports/followups_2026-12-06.md).
Restart-safe version, after the 16:44 power outage.

One GPU job at a time. The job list is a file, logs/followups/jobs.json, re-read before every job,
so items can be added while the queue runs: the file is only ever replaced atomically (write a
temporary file, then os.replace), never edited in place. Jobs run in file order; a job waits until
the jobs named in its "after" list are done, and is skipped if one of them failed.

Job kinds:
- "train": `python -m curiosity.run --config <config> --seed <seed>`. When the process exits with
  code 0, the queue checks the run directory (`verify_run`: summary.json parses; every .jsonl parses
  to its last line; the final adapter loads, is finite and has the reference adapter's tensors; the
  charged FLOPs reach the budget; the logged steps and examples match the summary; a final eval
  exists; no checkpoint is left), flushes every file to disk, and only then writes the done marker
  DONE.json (temporary file, fsync, rename, fsync of the directory). The marker lists every file's
  size and SHA-1. A run counts as done only with a valid marker (it parses and every file still has
  its recorded size and hash).
- "cmd": any other command (smoke tests, scoring). Done = exit code 0 and every file in "outputs"
  is valid: a score JSON parses and matches its per-example arrays (scripts/followup_score.py writes
  both atomically, with fsync); other outputs must exist.

Restart: the queue re-checks every job before it runs. A train job whose run has a valid marker is
skipped. A run directory without a valid marker (interrupted, crashed, or cut off) is moved to
runs/_incomplete/ and the run starts again from scratch with the same seed: the queue never lets
the training loop resume from a checkpoint. A job left "running" in the state file by a crash or an
outage is simply run again (that is not counted as a failure). Retries: a job that fails while the
queue is up is retried once from scratch; after a second failure it is given up, and the jobs that
depend on it are skipped.

Hard timeout per job: its "timeout_s" (2 x expected + 5 min unless the job says otherwise). Each job
is a new process group; on timeout it gets SIGTERM, then SIGKILL 30 s later.

Before every job the queue checks that no other python or vLLM process is on the GPU (never two GPU
jobs at once). When no job is ready it waits (checking every 30 s) until a new job is added; it exits
when logs/followups/FINISH exists and nothing is left to run.

Stopping: `touch logs/followups/STOP` stops after the current job; `kill <queue PID>` (in
logs/followups/queue.pid) stops at once: the current job's process group is terminated and the job
marked incomplete.
Status: logs/followups/queue.log (events), logs/followups/state.json (one record per job).

Paths can be overridden for tests: FOLLOWUP_OUT (queue files), FOLLOWUP_RUNS (run root),
FOLLOWUP_REF_ADAPTER (reference adapter), FOLLOWUP_NO_GPU_CHECK=1.

Usage (in tmux): bash scripts/followup_queue.sh
"""

import datetime as dt
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import yaml

from curiosity.runlog import find_existing_run

OUT = os.environ.get("FOLLOWUP_OUT", "logs/followups")
RUNS = os.environ.get("FOLLOWUP_RUNS", "runs")
REF_ADAPTER = os.environ.get("FOLLOWUP_REF_ADAPTER", "runs/20261203_exp1a_rand_s0/final/adapter_model.safetensors")
GPU_CHECK = os.environ.get("FOLLOWUP_NO_GPU_CHECK") != "1"
JOBS = f"{OUT}/jobs.json"
STATE = f"{OUT}/state.json"
STOP = f"{OUT}/STOP"
FINISH = f"{OUT}/FINISH"
MARKER = "DONE.json"
INCOMPLETE = os.path.join(RUNS, "_incomplete")


# ---------- durable writes ----------
def fsync_dir(d):
    fd = os.open(d or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json_atomic(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(os.path.dirname(path))


def sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_files(d):
    out = []
    for root, _, files in os.walk(d):
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.relpath(p, d) != MARKER:
                out.append(p)
    return sorted(out)


# ---------- run checks ----------
def _jsonl_ok(path):
    with open(path, "rb") as f:
        data = f.read()
    if data and not data.endswith(b"\n"):
        return "cut off (no final newline)"
    for i, line in enumerate(data.splitlines()):
        if line.strip():
            try:
                json.loads(line)
            except ValueError:
                return f"line {i + 1} does not parse"
    return None


def verify_run(d):
    """Problems that make a finished run directory incomplete ([] = complete)."""
    p = []
    try:
        with open(os.path.join(d, "summary.json")) as f:
            s = json.load(f)
        with open(os.path.join(d, "config.yaml")) as f:
            yaml.safe_load(f)
    except (OSError, ValueError, yaml.YAMLError) as e:
        return [f"summary/config: {e}"]
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".jsonl"):
            err = _jsonl_ok(os.path.join(d, fn))
            if err:
                p.append(f"{fn}: {err}")
    try:
        from safetensors import safe_open

        ref = {}
        with safe_open(REF_ADAPTER, "pt") as f:
            for k in f.keys():
                ref[k] = tuple(f.get_slice(k).get_shape())
        with safe_open(os.path.join(d, "final", "adapter_model.safetensors"), "pt") as f:
            got = {k: f.get_tensor(k) for k in f.keys()}
        if {k: tuple(v.shape) for k, v in got.items()} != ref:
            p.append("final adapter tensors differ from the reference adapter's")
        elif not all(bool(v.float().isfinite().all()) for v in got.values()):
            p.append("final adapter has non-finite values")
    except Exception as e:  # noqa: BLE001
        p.append(f"final adapter does not load: {e!r}"[:200])
    if s.get("budget_mode") == "flops" and not 0.999 <= s.get("charged_over_budget", 0) <= 1.0 + 1e-9:
        p.append(f"charged FLOPs {s.get('charged_over_budget')} of the budget")
    try:
        met = [json.loads(x) for x in open(os.path.join(d, "metrics.jsonl")) if x.strip()]
        steps = [m for m in met if "loss" in m and "step" in m]
        if not steps or steps[-1]["step"] != s["steps"] - 1:
            p.append("last logged step does not match the summary")
        if sum(m["n_examples"] for m in steps) != s["examples_trained"]:
            p.append("logged examples do not match the summary")
        ev = [json.loads(x) for x in open(os.path.join(d, "eval.jsonl")) if x.strip()]
        if not any(e.get("final") and e.get("task") == "target_loss" for e in ev):
            p.append("no final target-loss eval")
    except (OSError, ValueError, KeyError) as e:
        p.append(f"metrics/eval: {e!r}"[:200])
    if os.path.exists(os.path.join(d, "ckpt")):
        p.append("checkpoint directory still present")
    return p


def write_marker(d):
    """Flush every file of a verified run to disk, then write DONE.json atomically."""
    files = run_files(d)
    for fp in files:
        fd = os.open(fp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    for root, _, _ in os.walk(d):
        fsync_dir(root)
    rec = {"verified_at": dt.datetime.now().isoformat(timespec="seconds"),
           "files": {os.path.relpath(fp, d): {"size": os.path.getsize(fp), "sha1": sha1(fp)} for fp in files}}
    write_json_atomic(os.path.join(d, MARKER), rec)


def marker_valid(d):
    try:
        with open(os.path.join(d, MARKER)) as f:
            rec = json.load(f)
        files = rec["files"]
    except (OSError, ValueError, KeyError):
        return False
    if set(files) != {os.path.relpath(fp, d) for fp in run_files(d)}:
        return False
    return all(os.path.getsize(os.path.join(d, k)) == v["size"] and sha1(os.path.join(d, k)) == v["sha1"]
               for k, v in files.items())


def score_output_valid(path):
    """A score file (results/followups/scores*/<run>.json) must parse and match its per-example arrays
    (cache/followup_scores*/<run>.npz); any other output only has to exist."""
    if "results/followups/scores" not in path:
        return os.path.exists(path)
    try:
        import numpy as np

        with open(path) as f:
            s = json.load(f)
        z = np.load(path.replace("results/followups/scores", "cache/followup_scores").replace(".json", ".npz"))
        return all(abs(z[f"{k}_sums"].sum() / z[f"{k}_counts"].sum() - v["loss"]) < 1e-9
                   for k, v in s["sets"].items())
    except Exception:  # noqa: BLE001
        return False


# ---------- the queue ----------
def log(msg):
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(f"{OUT}/queue.log", "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def our_gpu_procs():
    if not GPU_CHECK:
        return []
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if "python" in ln.lower() or "vllm" in ln.lower()]


def run_key(job):
    with open(job["config"]) as f:
        cfg = yaml.safe_load(f)
    return cfg["exp"], cfg["method"], job["seed"]


def run_dir(job):
    return find_existing_run(RUNS, *run_key(job))


class Queue:
    def __init__(self):
        self.child = None
        self.state = {}
        if os.path.exists(STATE):
            with open(STATE) as f:
                self.state = json.load(f)
        signal.signal(signal.SIGTERM, self.on_term)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def save(self):
        write_json_atomic(STATE, self.state)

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
        log("SIGTERM received: stopping the current job and the queue")
        self.kill_child()
        for rec in self.state.values():
            if rec.get("outcome") == "running":
                self.mark_incomplete(rec, "stopped (SIGTERM)")
        self.save()
        log("FOLLOWUP_QUEUE_STOPPED")
        sys.exit(1)

    def set_aside(self, job, why):
        """Move a train job's run directory without a valid marker out of runs/."""
        d = run_dir(job)
        if d and not marker_valid(d):
            os.makedirs(INCOMPLETE, exist_ok=True)
            dest = os.path.join(INCOMPLETE, f"{os.path.basename(d)}_{dt.datetime.now():%H%M%S}")
            shutil.move(d, dest)
            log(f"moved incomplete run {d} -> {dest} ({why})")
            return dest
        return None

    def mark_incomplete(self, rec, why):
        rec["outcome"] = f"incomplete: {why}"
        if rec["job"]["kind"] == "train":
            dest = self.set_aside(rec["job"], why)
            if dest:
                rec.setdefault("moved", []).append(dest)
        self.save()

    def done(self, job):
        if job["kind"] == "train":
            d = run_dir(job)
            return bool(d) and marker_valid(d)
        return all(os.path.exists(p) and score_output_valid(p) for p in job.get("outputs", []))

    def run_one(self, job):
        rec = self.state.setdefault(job["id"], {})
        attempt = rec.get("attempt", 0) + 1
        rec.update(job=job, attempt=attempt, start=dt.datetime.now().isoformat(timespec="seconds"),
                   outcome="running", end=None, wall_s=None)
        if job["kind"] == "train":  # never resume: anything left from an earlier attempt goes aside
            dest = self.set_aside(job, "left by an earlier attempt; starting from scratch")
            if dest:
                rec.setdefault("moved", []).append(dest)
        self.save()
        limit = job.get("timeout_s") or 2 * job["expected_s"] + 300
        logf = job.get("log") or f"{OUT}/jobs/{job['id']}.log"
        os.makedirs(os.path.dirname(logf), exist_ok=True)
        if job.get("cmd"):
            cmd = [sys.executable if c == "python" else c for c in job["cmd"]]
        else:
            cmd = [sys.executable, "-m", "curiosity.run", "--config", job["config"], "--seed", str(job["seed"])]
        log(f"start {job['id']} (item {job['item']}, attempt {attempt}; expected "
            f"{job['expected_s'] / 60:.1f} min, hard timeout {limit / 60:.1f} min) -> {logf}")
        t = time.time()
        with open(logf, "a") as f:
            self.child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = self.child.wait(timeout=limit)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                self.kill_child()
                rc = None
        took = time.time() - t
        rec["end"] = dt.datetime.now().isoformat(timespec="seconds")
        rec["wall_s"] = round(took)
        problems = []
        if not timed_out and rc == 0:
            if job["kind"] == "train":
                d = run_dir(job)
                problems = verify_run(d) if d else ["no run directory"]
                if not problems:
                    write_marker(d)
                    rec["run_dir"] = d
            elif not self.done(job):
                problems = ["outputs missing or invalid"]
        ok = not timed_out and rc == 0 and not problems
        if ok:
            rec["outcome"] = "ok"
            log(f"ok {job['id']} in {took:.0f}s")
        else:
            why = "killed at the hard timeout" if timed_out else (f"failed (exit {rc})" if rc else f"invalid: {problems}")
            rec["fails"] = rec.get("fails", 0) + 1
            self.mark_incomplete(rec, why)
            log(f"INCOMPLETE {job['id']}: {why} after {took:.0f}s; moved: {rec.get('moved')}")
        self.child = None
        self.save()
        return rec

    def load_jobs(self):
        try:
            with open(JOBS) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            log(f"could not read {JOBS}: {e}")
            return []

    def next_job(self, jobs):
        """First job in file order that is not done and whose dependencies are done. A job recorded
        as ok is re-checked (a valid marker or valid outputs), so damage after the fact is caught.
        A job that failed twice while the queue was up is given up; an interrupted job is not a failure."""
        for job in jobs:
            rec = self.state.get(job["id"], {})
            out = rec.get("outcome") or ""
            if out == "ok":
                if self.done(job):
                    continue
                log(f"{job['id']} was ok but its run or outputs are no longer valid: running it again")
                rec["outcome"] = "redo"
            if out.startswith("skipped") or rec.get("fails", 0) >= 2:
                continue
            given_up = [d for d in job.get("after", []) if (self.state.get(d, {}).get("outcome") or "").startswith("skipped")
                        or self.state.get(d, {}).get("fails", 0) >= 2]
            if given_up:
                self.state[job["id"]] = {"job": job, "outcome": f"skipped: {given_up} did not finish"}
                log(f"skip {job['id']}: {given_up} did not finish")
                self.save()
                continue
            if all(self.state.get(d, {}).get("outcome") == "ok" for d in job.get("after", [])):
                return job
        return None

    def main(self):
        os.makedirs(OUT, exist_ok=True)
        with open(f"{OUT}/queue.pid", "w") as f:
            f.write(str(os.getpid()))
        log(f"follow-up queue started, PID {os.getpid()}")
        for jid, rec in self.state.items():
            if rec.get("outcome") == "running":  # left by an outage or a crash of the queue itself
                rec["outcome"] = "interrupted"
                log(f"{jid} was interrupted: it will run again from scratch (not counted as a failure)")
        self.save()
        waiting = False
        while True:
            if os.path.exists(STOP):
                log("STOP file found: stopping before the next job")
                break
            job = self.next_job(self.load_jobs())
            if job is None:
                if os.path.exists(FINISH):
                    log("FINISH file found and no job left")
                    break
                if not waiting:
                    log("no job ready: waiting for new jobs (checking every 30 s)")
                    waiting = True
                time.sleep(30)
                continue
            waiting = False
            if job["kind"] == "train" and self.done(job):
                rec = self.state.setdefault(job["id"], {})
                rec.update(job=job, outcome="ok", run_dir=run_dir(job), note="already done (valid marker)")
                log(f"[skip] already done: {run_dir(job)}")
                self.save()
                continue
            procs = our_gpu_procs()
            if procs:
                log(f"GPU not free of python/vllm processes: {procs}; waiting 60 s")
                time.sleep(60)
                if our_gpu_procs():
                    log("still not free: stopping the queue (never two GPU jobs at once)")
                    break
            rec = self.run_one(job)
            if rec["outcome"] != "ok" and rec.get("fails", 0) < 2 and not os.path.exists(STOP):
                log("retrying once from scratch")
                self.run_one(job)
        self.save()
        log(f"GPU python/vllm processes after the queue: {our_gpu_procs() or 'none'}")
        log("FOLLOWUP_QUEUE_DONE")


if __name__ == "__main__":
    Queue().main()
