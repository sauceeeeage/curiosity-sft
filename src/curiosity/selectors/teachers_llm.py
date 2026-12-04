"""T-LLM and T-LLM-BLIND (PLAN §7): an LLM judge picks which clusters to study next.

Once, before any run: the judge writes a one-sentence description of each cluster from 5
sample prompts (scripts/one_time_cluster_descriptions.py).

Each scoring round r ≥ 1:
- T-LLM builds a shortlist of 24 candidate clusters: up to 12 it picked in the previous two
  rounds (most recent first), filled with random active clusters. For each it shows the
  description, the current probe loss and the change since the last round. The judge
  returns JSON naming k = 8 clusters.
- T-LLM-BLIND: the same judge, a random shortlist of 24 active clusters, and no learner
  numbers (so it needs no probing; its probe measurements are logging only).
- T-LLM-SHUFFLED (ablation added after M7, STATUS decision 33.4): exactly T-LLM's shortlist
  (the same up-to-12 recent picks and random fill), shown in random order, so its previous
  picks are not listed first. T-LLM vs T-LLM-SHUFFLED isolates the list order.
- Sampling: p = (1 − ε) · uniform over the picks + ε · uniform over active clusters.
  If the judge fails 3 times, the round uses uniform over the shortlist instead.
Before round 1 (warmup) sampling is uniform over active clusters, as for every
score-based method.
"""

from __future__ import annotations

import numpy as np

from curiosity.selectors.base import ClusterSampler, Selector

DESC_FILE = "cluster_descriptions.json"
DESC_PROMPT = ("Here are 5 example requests from one group of training data for a language "
               "model:\n\n{examples}\n\nDescribe in one short sentence (at most 15 words) what "
               "this group of requests is about. Answer with the sentence only.")


def sample_prompts(pool_frame, n: int = 5, seed: int = 0, max_chars: int = 400) -> dict[int, list[str]]:
    """n fixed sample prompts per cluster (first user message, cut to max_chars), the
    judge's only view of a cluster when it writes the description."""
    from curiosity.data.pool import first_user

    rng = np.random.default_rng(seed)
    out = {}
    for c in sorted(set(int(x) for x in pool_frame["cluster"])):
        rows = pool_frame[pool_frame["cluster"] == c]
        # REPEAT holds ~20 examples copied many times: sample distinct prompts
        texts = list(dict.fromkeys(first_user(list(m)) for m in rows["messages"]))
        pick = rng.choice(len(texts), size=min(n, len(texts)), replace=False)
        out[c] = [texts[i][:max_chars] for i in sorted(pick)]
    return out


def load_descriptions(pool_dir: str, judge_model: str) -> dict[int, str]:
    import json
    import os

    path = os.path.join(pool_dir, DESC_FILE)
    if not os.path.exists(path):
        raise RuntimeError(f"cluster descriptions missing: run scripts/one_time_cluster_descriptions.py "
                           f"--pool-dir {pool_dir}")
    with open(path) as f:
        d = json.load(f)
    if d["judge_model"] != judge_model:
        raise RuntimeError(f"descriptions were written by {d['judge_model']}, not {judge_model}")
    return {int(c): t for c, t in d["descriptions"].items()}

INTRO = ("You are the study planner for a small language model that is being fine-tuned. Its "
         "training data is grouped into topics. Each round you choose which topics it should "
         "study next, so that it learns as much as possible.")


def build_prompt(shortlist: list[int], desc: dict[int, str], k: int,
                 loss: dict[int, float] | None = None, change: dict[int, float | None] | None = None) -> str:
    lines = [INTRO, ""]
    if loss is None:
        lines.append("Here are the candidate topics, each with an id and a short description:")
    else:
        lines.append("Here are the candidate topics. For each: an id, a short description, the "
                     "model's current loss on held-out examples of that topic (lower means it "
                     "already knows the topic better), and how much that loss changed since the "
                     "last round (negative means it is improving).")
    lines.append("")
    for c in shortlist:
        s = f"id {c}: {desc[c]}"
        if loss is not None:
            ch = change.get(c) if change else None
            s += f"; loss {loss[c]:.3f}; change " + ("n/a" if ch is None else f"{ch:+.3f}")
        lines.append(s)
    lines += ["", f"Choose exactly {k} different topic ids from the list above for the model to "
              "study next. Answer with JSON only, in this form: "
              '{"topics": [' + ", ".join(["<id>"] * 3) + ", ...]}"]
    return "\n".join(lines)


class TLLM(Selector):
    name = "t-llm"
    uses_rounds = True  # uses the probe losses (charged probing)
    blind = False

    def __init__(self, eps: float, k: int = 8, shortlist: int = 24, recent: int = 12):
        self.eps, self.k, self.n_short, self.n_recent = eps, k, shortlist, recent

    def init(self, pool, rng) -> None:
        super().init(pool, rng)
        self.n_clusters = int(pool.clusters.max()) + 1
        self.sampler = ClusterSampler(pool.clusters, self.n_clusters, rng)
        self.p = None
        self.loss: dict[int, list[float]] = {}
        self.picks: dict[int, list[int]] = {}
        self.n_fail = 0

    def prepare(self, ctx: dict) -> None:
        self.judge = ctx["judge"]
        self.desc = {int(c): d for c, d in ctx["cluster_descriptions"].items()}

    def shortlist(self, r: int, active: np.ndarray) -> list[int]:
        act = [int(c) for c in np.nonzero(active)[0]]
        out: list[int] = []
        if not self.blind:
            for rr in (r - 1, r - 2):  # up to 12 of its picks from the previous two rounds
                for c in self.picks.get(rr, []):
                    if c in act and c not in out and len(out) < self.n_recent:
                        out.append(c)
        rest = [c for c in act if c not in out]
        n_fill = min(self.n_short - len(out), len(rest))
        out += [int(c) for c in self.rng.choice(rest, size=n_fill, replace=False)] if n_fill else []
        return out

    def score_round(self, r: int, stats: dict):
        self.loss[r] = [float(stats["probe_loss"][c]) for c in range(self.n_clusters)]
        if r == 0:
            return None
        active = self.sampler.active()
        short = self.shortlist(r, active)
        k = min(self.k, len(short))
        if self.blind:
            prompt = build_prompt(short, self.desc, k)
        else:
            cur = dict(enumerate(self.loss[r]))
            prev = self.loss.get(r - 1)
            change = {c: (cur[c] - prev[c]) if prev is not None else None for c in short}
            prompt = build_prompt(short, self.desc, k, cur, change)
        res = self.judge.ask(prompt, short, k)
        picks = res["picks"]
        fallback = picks is None
        if fallback:
            self.n_fail += 1
            picks = short
        self.picks[r] = list(picks)
        chosen = np.zeros(self.n_clusters, dtype=bool)
        chosen[picks] = True
        chosen &= active
        p = self.eps * active / active.sum()
        if chosen.any():
            p = p + (1 - self.eps) * chosen / chosen.sum()
        self.p = p / p.sum()
        raw = chosen.astype(float)
        return {"raw": raw, "rank": raw, "p": self.p, "active": active,
                "log": {"shortlist": short, "picks": list(picks), "fallback": fallback,
                        "attempts": res["attempts"], "failures_so_far": self.n_fail,
                        "prompt": prompt}}

    def pop_costs(self) -> dict:
        """The judge's costs since the last call; {} when the judge didn't run (round 0 and
        the end-of-run measurement), so teacher.jsonl holds only the judge's rounds."""
        c = self.judge.pop_costs()
        if not c["flops"] and not c["load_s"]:
            return {}
        return {"teacher": (c["flops"], c["tokens"], c["gpu_s"]), "_judge_load_s": c["load_s"]}

    def sampling_probs(self) -> np.ndarray:
        if self.p is None:
            act = self.sampler.active()
            return act / act.sum()
        return self.p

    def select(self, n: int) -> list[int]:
        return self.sampler.draw(self.sampling_probs(), n)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "sampler": self.sampler.state_dict(),
                "p": None if self.p is None else self.p.tolist(),
                "loss": {int(r): v for r, v in self.loss.items()},
                "picks": {int(r): v for r, v in self.picks.items()}, "n_fail": self.n_fail}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.sampler.load_state_dict(d["sampler"])
        self.p = None if d["p"] is None else np.array(d["p"])
        self.loss = {int(r): v for r, v in d["loss"].items()}
        self.picks = {int(r): [int(c) for c in v] for r, v in d["picks"].items()}
        self.n_fail = d["n_fail"]


class TLLMShuffled(TLLM):
    name = "t-llm-shuffled"

    def shortlist(self, r: int, active: np.ndarray) -> list[int]:
        out = super().shortlist(r, active)
        return [int(c) for c in self.rng.permutation(out)]


class TLLMBlind(TLLM):
    name = "t-llm-blind"
    uses_rounds = False  # sees no learner numbers, so its probe measurements are logging only
    blind = True
