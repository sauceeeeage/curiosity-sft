"""13-gram decontamination (PLAN §2.1).

In words: lowercase the text, split it into words (runs of letters/digits), and slide a
window of 13 consecutive words over it. If any 13-word window of a pool example also
appears in any benchmark text, the example counts as contaminated and is not used.
"""

from __future__ import annotations

import re
from collections import Counter

N = 13
_WORD_RE = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def ngrams(text: str, n: int = N) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


class Decontaminator:
    def __init__(self, sources: dict[str, list[str]], n: int = N):
        self.n = n
        self.index: dict[tuple[str, ...], str] = {}
        for name, texts in sources.items():
            for t in texts:
                for g in ngrams(t, n):
                    self.index.setdefault(g, name)
        self.hits: Counter = Counter()  # benchmark -> examples flagged
        self.hit_sources: Counter = Counter()  # pool source -> examples flagged
        self.top_ngrams: Counter = Counter()

    def contaminated(self, text: str, pool_source: str = "") -> bool:
        w = words(text)
        for i in range(len(w) - self.n + 1):
            g = tuple(w[i:i + self.n])
            bench = self.index.get(g)
            if bench is not None:
                self.hits[bench] += 1
                self.hit_sources[pool_source] += 1
                self.top_ngrams[" ".join(g)] += 1
                return True
        return False

    def report(self) -> dict:
        return {"n": self.n, "benchmark_ngrams": len(self.index),
                "flagged_by_benchmark": dict(self.hits),
                "flagged_by_pool_source": dict(self.hit_sources),
                "top_ngrams": self.top_ngrams.most_common(15)}
