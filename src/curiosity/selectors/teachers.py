"""Exp 3 teachers (PLAN §7, RQ3): does a teacher choose the learner's data better than the
learner itself (SELF = the best Exp 1a measure, reused from Exp 1a)?

- T-EXCESS: a stronger model's loss shows how much of the learner's loss is removable.
  score_c = max(0, L_c(r) − L_c^teacher): the loss the learner could still remove
  (RHO-LOSS-style). L^teacher is the 7B SFT model's loss on the same probes, computed once
  for the whole project (scripts/one_time_teacher.py).
- T-LEARN: a small learned model (ridge regression) predicts each cluster's next SELF score,
  so only some clusters need probing each round (teachers_learn.py).
- T-LLM / T-LLM-BLIND: an LLM judge picks clusters to study (teachers_llm.py).
"""

from __future__ import annotations

import numpy as np

from curiosity.selectors.score_based import ScoreSelector


class TExcess(ScoreSelector):
    name = "t-excess"

    def prepare(self, ctx: dict) -> None:
        t = ctx["teacher_loss"]
        self.teacher = np.array([t[c] for c in range(self.n_clusters)])

    def raw_scores(self, r: int) -> np.ndarray:
        return np.maximum(0.0, self.history[r] - self.teacher)
