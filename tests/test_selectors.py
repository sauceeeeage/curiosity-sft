import numpy as np
import pytest

from curiosity.selectors.base import ClusterSampler
from curiosity.selectors.rand import Rand
from curiosity.selectors.score_based import HighLoss, LPRel, mix_probs, rank_normalize


class FakePool:
    def __init__(self, clusters):
        self.clusters = np.asarray(clusters)

    def __len__(self):
        return len(self.clusters)


def test_rank_normalize():
    act = np.array([True, True, False, True])
    r = rank_normalize(np.array([0.3, 0.1, 99.0, 0.2]), act)
    assert r[0] == 1.0 and r[1] == 0.0 and r[3] == 0.5 and np.isnan(r[2])
    ties = rank_normalize(np.array([1.0, 1.0, 2.0]), np.array([True, True, True]))
    assert ties[0] == ties[1] == 0.25 and ties[2] == 1.0


def test_mix_probs_floor_and_sum():
    act = np.array([True, True, True, False])
    rank = rank_normalize(np.array([0.0, 1.0, 2.0, 5.0]), act)
    p = mix_probs(rank, act, tau=0.5, eps=0.1)
    assert p.sum() == pytest.approx(1.0)
    assert p[3] == 0.0
    assert (p[:3] >= 0.1 / 3).all()
    assert p[2] > p[1] > p[0]
    # lower temperature concentrates more on the top cluster
    assert mix_probs(rank, act, 0.1, 0.1)[2] > p[2]


def test_cluster_sampler_uses_each_example_once_and_deactivates():
    rng = np.random.default_rng(0)
    s = ClusterSampler(np.array([0, 0, 1, 1, 1, 2]), 3, rng)
    got = s.draw(np.array([1.0, 0.0, 0.0]), 6)
    assert len(got) == 6 and sorted(got) == list(range(6))  # falls back once cluster 0 runs out
    assert not s.active().any()


def test_rand_determinism_and_no_repeats():
    pool = FakePool(np.zeros(100, dtype=int))
    a, b, c = Rand(), Rand(), Rand()
    a.init(pool, np.random.default_rng(1))
    b.init(pool, np.random.default_rng(1))
    c.init(pool, np.random.default_rng(2))
    sa = a.select(30) + a.select(30)
    assert sa == b.select(30) + b.select(30)
    assert sa != c.select(60)
    assert len(set(sa)) == 60


def test_score_selectors():
    pool = FakePool(np.repeat(np.arange(3), 50))
    hl, lp = HighLoss(0.5, 0.1), LPRel(0.5, 0.1)
    for s in (hl, lp):
        s.init(pool, np.random.default_rng(0))
        assert np.allclose(s.sampling_probs(), 1 / 3)  # warmup
        s.score_round(0, {"probe_loss": {0: 2.0, 1: 4.0, 2: 10.0}})
        assert np.allclose(s.sampling_probs(), 1 / 3)  # round 0 doesn't end warmup
    # cluster 0 dropped 50%, cluster 1 10%, cluster 2 (noise-like) 1%
    stats = {"probe_loss": {0: 1.0, 1: 3.6, 2: 9.9}}
    hl.score_round(1, stats)
    lp.score_round(1, stats)
    assert np.argmax(hl.sampling_probs()) == 2  # highest loss
    assert np.argmax(lp.sampling_probs()) == 0  # most relative progress
    st = lp.state_dict()
    lp2 = LPRel(0.5, 0.1)
    lp2.init(pool, np.random.default_rng(99))
    lp2.load_state_dict(st)
    assert lp.select(20) == lp2.select(20)
