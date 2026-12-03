"""RAND (PLAN §6): random examples from the pool, i.e. the pool's natural mix.
No selection overhead."""

from __future__ import annotations

import numpy as np

from curiosity.selectors.base import Selector


class Rand(Selector):
    name = "rand"
    uses_rounds = False

    def init(self, pool, rng: np.random.Generator) -> None:
        super().init(pool, rng)
        self.order = [int(i) for i in rng.permutation(len(pool))]
        self.pos = 0

    def select(self, n: int) -> list[int]:
        out = self.order[self.pos : self.pos + n]
        return out

    def update(self, selected: list[int]) -> None:
        # `select` returns the next block of the permutation; advance past what was used.
        assert selected == self.order[self.pos : self.pos + len(selected)]
        self.pos += len(selected)

    def state_dict(self) -> dict:
        return {**super().state_dict(), "pos": self.pos}

    def load_state_dict(self, d: dict) -> None:
        super().load_state_dict(d)
        self.pos = d["pos"]


def make_selector(name: str, cfg: dict) -> Selector:
    if name == "rand":
        return Rand()
    raise ValueError(f"selector {name!r} is not implemented yet")
