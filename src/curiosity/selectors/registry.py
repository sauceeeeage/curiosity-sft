"""Method name → selector."""

from __future__ import annotations

from curiosity.selectors.base import Selector
from curiosity.selectors.rand import Rand
from curiosity.selectors.score_based import HighLoss, LPRel


def make_selector(method: str, cfg: dict) -> Selector:
    sel = cfg["selection"]
    if method == "rand":
        return Rand()
    if method == "high-loss":
        return HighLoss(sel["tau"], sel["epsilon"])
    if method == "lp-rel":
        return LPRel(sel["tau"], sel["epsilon"])
    raise ValueError(f"selector {method!r} is not implemented yet")
