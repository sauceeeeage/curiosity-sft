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


def _probe_stats(n):
    return {"probe_loss": {c: 1.0 + 0.1 * c for c in range(n)}}


def test_natural_warmup_draws_like_rand_then_scores_take_over():
    """Decision 34.4: `warmup = "natural"` samples clusters in proportion to their unused
    examples until round 1 (RAND's mix); from round 1 the usual score-based mix applies."""
    clusters = np.repeat([0, 1, 2], [600, 300, 100])
    s = HighLoss(tau=0.5, eps=0.1)
    s.warmup = "natural"
    s.init(FakePool(clusters), np.random.default_rng(0))
    assert np.allclose(s.sampling_probs(), [0.6, 0.3, 0.1])
    s.score_round(0, _probe_stats(3))  # round 0 only sets the starting point
    picked = s.select(400)
    share = np.bincount(clusters[picked], minlength=3) / 400
    assert np.allclose(share, [0.6, 0.3, 0.1], atol=0.06)
    left = np.array([600, 300, 100]) - np.bincount(clusters[picked], minlength=3)
    assert np.allclose(s.sampling_probs(), left / left.sum())  # tracks the unused examples
    info = s.score_round(1, _probe_stats(3))
    assert np.allclose(s.sampling_probs(), info["p"])  # scores take over


def test_default_warmup_is_uniform_and_unchanged():
    clusters = np.repeat([0, 1, 2], [600, 300, 100])
    a, b = HighLoss(tau=0.5, eps=0.1), HighLoss(tau=0.5, eps=0.1)
    b.warmup = "uniform"
    a.init(FakePool(clusters), np.random.default_rng(3))
    b.init(FakePool(clusters), np.random.default_rng(3))
    assert a.warmup == "uniform" and np.allclose(a.sampling_probs(), [1 / 3] * 3)
    assert a.select(200) == b.select(200)


def test_registry_warmup_option():
    from curiosity.config import load_config
    from curiosity.selectors.registry import make_selector

    cfg = load_config("configs/exp1a/wc-count.yaml")
    assert cfg["selection"]["warmup"] == "uniform"
    assert make_selector("wc-count", cfg).warmup == "uniform"
    nat = load_config("configs/m5-natwarm/wc-count.yaml")
    assert make_selector("wc-count", nat).warmup == "natural"
    with pytest.raises(ValueError):
        make_selector("rand", nat)  # not a score-based selector
    with pytest.raises(ValueError):
        make_selector("t-llm", {**nat, "teacher": {"k": 8, "shortlist": 16}})  # own sampling
    bad = {**nat, "selection": {**nat["selection"], "warmup": "sorted"}}
    with pytest.raises(ValueError):
        make_selector("wc-count", bad)


def test_natwarm_config_differs_from_m5_wc_count_only_in_exp_and_warmup():
    import yaml

    a = yaml.safe_load(open("configs/m5-full/wc-count.yaml"))
    b = yaml.safe_load(open("configs/m5-natwarm/wc-count.yaml"))
    assert b.pop("exp") == "m5-natwarm" and a.pop("exp") == "m5-full"
    assert b["selection"].pop("warmup") == "natural"
    assert a == b
