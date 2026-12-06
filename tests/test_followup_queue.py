"""Restart safety of the follow-up queue (scripts/followup_queue.py), end to end on the CPU:
a fake trainer stands in for curiosity.run, the queue runs as a real process and is SIGKILLed
mid-run together with its job (as in a power outage), then restarted."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest
import torch
import yaml
from safetensors.torch import save_file

from curiosity.runlog import run_dir_name

QUEUE = os.environ.get("FOLLOWUP_QUEUE_SCRIPT", os.path.abspath("scripts/followup_queue.py"))

FAKE_TRAINER = textwrap.dedent('''
    """Writes a run directory like curiosity.run: config first, a checkpoint mid-run, the rest at the end."""
    import json, os, shutil, sys, time
    import torch, yaml
    from safetensors.torch import save_file
    from curiosity.runlog import find_existing_run, run_dir_name
    cfg = yaml.safe_load(open(sys.argv[1])); seed = int(sys.argv[2])
    with open("calls.log", "a") as f:
        f.write(f"{seed}\\n")
    d = find_existing_run("runs", cfg["exp"], cfg["method"], seed)
    if d and os.path.exists(os.path.join(d, "ckpt")):
        with open("resumed.log", "a") as f:  # the queue must never let this happen
            f.write(f"{seed}\\n")
    d = d or os.path.join("runs", run_dir_name(cfg["exp"], cfg["method"], seed))
    os.makedirs(os.path.join(d, "ckpt"), exist_ok=True)
    yaml.safe_dump({**cfg, "seed": seed}, open(os.path.join(d, "config.yaml"), "w"))
    json.dump({"step": 1}, open(os.path.join(d, "ckpt", "state.json"), "w"))
    with open(os.path.join(d, "metrics.jsonl"), "a") as f:
        f.write(json.dumps({"step": 0, "loss": 1.0, "n_examples": 2}) + "\\n")
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")) if seed == 1 else 0)
    with open(os.path.join(d, "metrics.jsonl"), "a") as f:
        f.write(json.dumps({"step": 1, "loss": 0.9, "n_examples": 2}) + "\\n")
    with open(os.path.join(d, "eval.jsonl"), "w") as f:
        f.write(json.dumps({"round": 2, "final": True, "task": "target_loss", "target_loss": 0.9}) + "\\n")
    os.makedirs(os.path.join(d, "final"), exist_ok=True)
    save_file({"a.lora_A.weight": torch.ones(2, 3)}, os.path.join(d, "final", "adapter_model.safetensors"))
    json.dump({"steps": 2, "examples_trained": 4, "budget_mode": "flops", "charged_over_budget": 1.0},
              open(os.path.join(d, "summary.json"), "w"))
    shutil.rmtree(os.path.join(d, "ckpt"))
''')


def _setup(tmp):
    os.makedirs(tmp / "runs")
    os.makedirs(tmp / "logs")
    save_file({"a.lora_A.weight": torch.zeros(2, 3)}, str(tmp / "ref.safetensors"))
    (tmp / "trainer.py").write_text(FAKE_TRAINER)
    (tmp / "dummy.yaml").write_text(yaml.safe_dump({"exp": "dummy", "method": "m"}))
    trainer = ["python", str(tmp / "trainer.py"), str(tmp / "dummy.yaml")]
    jobs = [{"id": f"train-s{s}", "item": 0, "kind": "train", "config": str(tmp / "dummy.yaml"), "seed": s,
             "expected_s": 60, "cmd": trainer + [str(s)]} for s in (0, 1)]
    jobs.append({"id": "after-s1", "item": 0, "kind": "cmd", "expected_s": 60, "after": ["train-s1"],
                 "cmd": ["python", "-c", "open('out.txt', 'w').write('x')"], "outputs": ["out.txt"]})
    (tmp / "logs" / "jobs.json").write_text(json.dumps(jobs))
    env = {**os.environ, "FOLLOWUP_OUT": "logs", "FOLLOWUP_RUNS": "runs", "FOLLOWUP_REF_ADAPTER": "ref.safetensors",
           "FOLLOWUP_NO_GPU_CHECK": "1", "PYTHONPATH": os.pathsep.join(sys.path)}
    return env


def _state(tmp):
    return json.loads((tmp / "logs" / "state.json").read_text())


def _run_to_end(tmp, env):
    (tmp / "logs" / "FINISH").write_text("")
    subprocess.run([sys.executable, QUEUE], cwd=tmp, env=env, timeout=120, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _calls(tmp):
    return (tmp / "calls.log").read_text().split()


def test_queue_survives_a_kill_and_never_resumes(tmp_path):
    env = _setup(tmp_path)
    q = subprocess.Popen([sys.executable, QUEUE], cwd=tmp_path, env={**env, "FAKE_SLEEP": "120"},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run1 = tmp_path / "runs" / run_dir_name("dummy", "m", 1)
    t0 = time.time()
    while not (run1 / "ckpt" / "state.json").exists():  # seed 1 is mid-run, with a checkpoint
        assert time.time() - t0 < 60 and q.poll() is None
        time.sleep(0.2)
    # power outage: the queue and its job die at once
    st = _state(tmp_path)
    job_pgid = int(subprocess.run(["pgrep", "-f", f"trainer.py {tmp_path / 'dummy.yaml'} 1"],
                                  capture_output=True, text=True).stdout.split()[0])
    os.kill(q.pid, signal.SIGKILL)
    os.killpg(os.getpgid(job_pgid), signal.SIGKILL)
    q.wait()
    assert st["train-s0"]["outcome"] == "ok" and st["train-s1"]["outcome"] == "running"
    assert (tmp_path / "runs" / run_dir_name("dummy", "m", 0) / "DONE.json").exists()
    assert not (run1 / "DONE.json").exists()

    _run_to_end(tmp_path, env)  # restart, now without the slow step
    st = _state(tmp_path)
    assert {k: v["outcome"] for k, v in st.items()} == {"train-s0": "ok", "train-s1": "ok", "after-s1": "ok"}
    assert _calls(tmp_path) == ["0", "1", "1"]  # seed 0 not rerun; seed 1 rerun once
    assert not (tmp_path / "resumed.log").exists()  # the rerun started from scratch
    moved = os.listdir(tmp_path / "runs" / "_incomplete")
    assert len(moved) == 1 and moved[0].startswith(run_dir_name("dummy", "m", 1))
    assert (run1 / "DONE.json").exists() and st["train-s1"].get("fails", 0) == 0
    log = (tmp_path / "logs" / "queue.log").read_text()
    assert "train-s1 was interrupted" in log and "moved incomplete run" in log


def test_damage_after_the_marker_is_caught(tmp_path):
    env = _setup(tmp_path)
    _run_to_end(tmp_path, env)
    assert _calls(tmp_path) == ["0", "1"]
    run0 = tmp_path / "runs" / run_dir_name("dummy", "m", 0)
    with open(run0 / "summary.json", "a") as f:  # e.g. a file cut off or changed after the marker
        f.write(" ")
    _run_to_end(tmp_path, env)
    assert _calls(tmp_path) == ["0", "1", "0"]  # only the damaged run is redone, from scratch
    assert len(os.listdir(tmp_path / "runs" / "_incomplete")) == 1
    assert {k: v["outcome"] for k, v in _state(tmp_path).items()} == {"train-s0": "ok", "train-s1": "ok", "after-s1": "ok"}


def test_a_run_that_fails_its_check_gets_no_marker(tmp_path):
    env = _setup(tmp_path)
    trainer = tmp_path / "trainer.py"
    trainer.write_text(trainer.read_text().replace('"charged_over_budget": 1.0', '"charged_over_budget": 0.5'))
    _run_to_end(tmp_path, env)
    st = _state(tmp_path)
    assert st["train-s0"]["fails"] == 2 and st["train-s0"]["outcome"].startswith("incomplete")
    assert st["train-s1"]["fails"] == 2
    assert st["after-s1"]["outcome"].startswith("skipped")
    assert not any((tmp_path / "runs").glob("*/DONE.json"))
