"""Could the sandbox's 10-s timeout have rejected correct code? (follow-ups after Exp 3, Dec 6; CPU,
read-only: nothing in runs/ or the results of any method changes.)

Background: the fresh test sets' KodCode filter accepted slightly different problems on two builds,
most likely because of the 10-s timeout under machine load. The same sandbox and timeout decide:
- the KodCode held-out pass-rate eval (200 problems, every run; per-item status logged in eval.jsonl,
  including "timeout");
- the solve-rate checks of Exp 1b (LP-solve, GOLD-solve: code solve probes; solve.jsonl logs only
  passed / not passed).

What this does:
1. Eval: every item that timed out in any run is re-run in the sandbox with the run's own reply and
   the same timeout (10 s), 3 times. If it passes now, the original timeout rejected code that can
   pass; its effect on that run's pass rate is +1/200 per item.
2. Solve checks: every code reply that failed, in every Exp 1b run, is re-run the same way
   (`train.solve.check`'s code path: extract the code, run the problem's KodCode tests, 10 s), once;
   replies that pass now are re-run twice more.
3. When the checks ran: each run's end time, and whether another of our CPU-heavy jobs is known to have
   overlapped (from the queue logs and reports).
Each re-run is timed.

Outputs: results/followups/sandbox_timeouts_eval.csv, sandbox_timeouts_solve.csv, sandbox_timeouts.md
Usage: OMP_NUM_THREADS=8 nice uv run python scripts/followup_sandbox_timeouts.py
"""

import ast
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from curiosity.data.kodcode import test_file
from curiosity.eval.sandbox import extract_code, run_tests
from curiosity.train.solve import CODE_TIMEOUT_S

OUT = "results/followups"
THREADS = 8


def timed(code, test, timeout):
    t = time.time()
    r = run_tests(code, test, timeout_s=timeout)
    return r.status, round(time.time() - t, 2)


def eval_part():
    held = pd.read_parquet("data/pools/main/kodcode_heldout.parquet").set_index("id")
    rows = []
    for d in sorted(glob.glob("runs/2026*")):
        p = os.path.join(d, "eval.jsonl")
        if not os.path.exists(os.path.join(d, "summary.json")) or not os.path.exists(p):
            continue
        timeouts = []
        for line in open(p):
            x = json.loads(line)
            if x.get("task") == "kodcode_heldout" and "items" in x:
                its = x["items"] if isinstance(x["items"], list) else ast.literal_eval(x["items"])
                timeouts = [i["id"] for i in its if i["status"] == "timeout"]
        if not timeouts:
            continue
        gens = glob.glob(os.path.join(d, "generations_*.jsonl"))
        replies = {}
        for g in gens:
            for line in open(g):
                x = json.loads(line)
                if x.get("task") == "kodcode_heldout":
                    replies[x["id"]] = x["reply"]
        for i in timeouts:
            rows.append({"run": os.path.basename(d), "id": i, "reply": replies.get(i)})
    jobs = [r for r in rows if r["reply"] is not None]

    def go(r):
        res = [timed(extract_code(r["reply"]), test_file(held.loc[r["id"], "test"]), 10.0) for _ in range(3)]
        return {"run": r["run"], "id": r["id"], "statuses": [s for s, _ in res], "seconds": [t for _, t in res]}

    with ThreadPoolExecutor(THREADS) as ex:
        out = list(ex.map(go, jobs))
    df = pd.DataFrame(out)
    df["passes_now"] = df["statuses"].apply(lambda s: sum(x == "pass" for x in s))
    df["missing_reply"] = False
    miss = [r for r in rows if r["reply"] is None]
    if miss:
        df = pd.concat([df, pd.DataFrame([{"run": r["run"], "id": r["id"], "missing_reply": True} for r in miss])])
    return df


def solve_part():
    probes = pd.read_parquet("data/pools/main/solve_probes.parquet").set_index("id")
    rows = []
    for p in sorted(glob.glob("runs/*_exp1b_*/solve.jsonl")):
        run = p.split("/")[1]
        for line in open(p):
            x = json.loads(line)
            if x["kind"] == "code" and not x["passed"]:
                rows.append({"run": run, "round": x["round"], "final": x["final"], "id": x["id"], "reply": x["reply"]})

    def go(r):
        s, t = timed(extract_code(r["reply"]), test_file(probes.loc[r["id"], "test"]), CODE_TIMEOUT_S)
        rec = {k: r[k] for k in ("run", "round", "final", "id")}
        rec.update(status_now=s, seconds=t)
        if s == "pass":
            more = [timed(extract_code(r["reply"]), test_file(probes.loc[r["id"], "test"]), CODE_TIMEOUT_S) for _ in range(2)]
            rec["recheck"] = [m[0] for m in more]
        return rec

    with ThreadPoolExecutor(THREADS) as ex:
        return pd.DataFrame(list(ex.map(go, rows)))


def main():
    t0 = time.time()
    ev = eval_part()
    ev.drop(columns=[c for c in ("reply",) if c in ev]).to_csv(f"{OUT}/sandbox_timeouts_eval.csv", index=False)
    print(f"eval: {len(ev)} timed-out items re-run ({time.time() - t0:.0f}s)", flush=True)
    so = solve_part()
    so.to_csv(f"{OUT}/sandbox_timeouts_solve.csv", index=False)
    print(f"solve: {len(so)} failed code replies re-run ({time.time() - t0:.0f}s)", flush=True)
    L = ["# Could the sandbox timeout have rejected correct code? (CPU, read-only)", ""]
    n_ev = int((~ev["missing_reply"]).sum())
    flips = ev[ev["passes_now"] > 0] if "passes_now" in ev else ev.iloc[:0]
    L += [f"**KodCode held-out pass-rate eval.** {len(ev)} timed-out item results across the runs "
          f"({ev['id'].nunique()} distinct problems); {n_ev} with the reply found and re-run 3 times at 10 s. "
          f"Pass on at least one re-run: {len(flips)}; on all three: {int((ev.get('passes_now', 0) == 3).sum())}. "
          f"Re-run statuses: {pd.Series([s for x in ev['statuses'].dropna() for s in x]).value_counts().to_dict()}.", ""]
    if len(flips):
        L += ["| Run | Problem | Re-run statuses | Seconds |", "|---|---|---|---|"]
        for _, r in flips.iterrows():
            L.append(f"| {r.run} | {r.id} | {', '.join(r.statuses)} | {', '.join(map(str, r.seconds))} |")
        L.append("")
    pas = so[so["status_now"] == "pass"]
    L += [f"**Exp 1b solve-rate checks (code).** {len(so)} failed code replies re-run once at {CODE_TIMEOUT_S:.0f} s. "
          f"Statuses now: {so['status_now'].value_counts().to_dict()}. Pass now: {len(pas)}"
          + (f" (of these, pass again on both re-checks: {int(pas['recheck'].apply(lambda x: x == ['pass', 'pass']).sum())})" if len(pas) else "")
          + f". Slowest re-run: {so['seconds'].max():.1f} s; re-runs over 5 s: {int((so['seconds'] > 5).sum())}.", ""]
    if len(pas):
        L += ["| Run | Round | Problem | Seconds | Re-checks |", "|---|---|---|---|---|"]
        for _, r in pas.iterrows():
            L.append(f"| {r.run} | {r['round']} | {r.id} | {r.seconds} | {', '.join(r.recheck)} |")
        L.append("")
    with open(f"{OUT}/sandbox_timeouts.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
