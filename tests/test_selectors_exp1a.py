import numpy as np
import pytest
import torch

from curiosity.selectors.score_based import GoldRef, LPAbs, WCAdam, WCCount
from curiosity.selectors.static import MidPPL, StaticE2H, Unif, middle_band


class FakePool:
    def __init__(self, clusters):
        self.clusters = np.asarray(clusters)

    def __len__(self):
        return len(self.clusters)


def test_unif_is_uniform_over_active_clusters():
    pool = FakePool([0] * 90 + [1] * 5 + [2] * 5)
    u = Unif()
    u.init(pool, np.random.default_rng(0))
    assert np.allclose(u.sampling_probs(), 1 / 3)
    got = u.select(15)
    counts = np.bincount(pool.clusters[got], minlength=3)
    assert counts[1] >= 3 and counts[2] >= 3  # small clusters are over-sampled vs their 5%


def test_middle_band_centers_on_median_and_covers_budget():
    loss = np.arange(100, dtype=float)
    flops = np.ones(100)
    band = middle_band(loss, flops, budget=20)
    assert 20 <= len(band) <= 22
    assert set(band) <= set(range(35, 65))  # around the median (49.5)
    assert 0 not in band and 99 not in band


def test_mid_ppl_trains_band_in_seeded_order():
    pool = FakePool(np.zeros(100, int))
    a, b = MidPPL(), MidPPL()
    for s, seed in ((a, 0), (b, 1)):
        s.init(pool, np.random.default_rng(seed))
        s.prepare({"pool_loss": np.arange(100.0), "example_flops": np.ones(100), "F": 30})
    sa, sb = a.select(100), b.select(100)
    assert sorted(sa) == sorted(sb) and sa != sb  # same band, different order


def test_static_e2h_slides_from_easy_to_hard():
    pool = FakePool(np.repeat(np.arange(5), 20))
    s = StaticE2H(eps=0.1)
    s.init(pool, np.random.default_rng(0))
    s.score_round(0, {"probe_loss": {0: 3.0, 1: 1.0, 2: 2.0, 3: 5.0, 4: 4.0}})
    s.progress = 0.0
    assert np.argmax(s.sampling_probs()) == 1  # easiest cluster first
    s.progress = 1.0
    assert np.argmax(s.sampling_probs()) == 3  # hardest cluster at the end
    assert s.sampling_probs().sum() == pytest.approx(1.0)
    assert s.sampling_probs().min() >= 0.1 / 5 - 1e-12


def _round(sel, r, losses, wc=None):
    return sel.score_round(r, {"probe_loss": dict(enumerate(losses)), "wc": wc})


def test_lp_abs_catches_forgetting():
    pool = FakePool(np.repeat(np.arange(3), 10))
    s = LPAbs(0.5, 0.1)
    s.init(pool, np.random.default_rng(0))
    _round(s, 0, [2.0, 2.0, 2.0])
    out = _round(s, 1, [1.9, 2.0, 2.5])  # cluster 2 got worse (forgetting)
    assert np.argmax(out["raw"]) == 2


def test_gold_ref_formula():
    pool = FakePool(np.repeat(np.arange(4), 10))
    s = GoldRef(0.5, 0.1)
    s.init(pool, np.random.default_rng(0))
    s.prepare({"ref_loss": {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.98}})
    _round(s, 0, [2.0, 2.0, 2.0, 2.0])
    out = _round(s, 1, [1.5, 2.0, 1.0, 1.99])
    # cluster 0 half-learned -> 1; cluster 1 not started -> 0; cluster 2 fully learned -> 0;
    # cluster 3 gap < 0.05 -> nothing learnable -> f = 1 -> 0
    assert np.allclose(out["raw"], [1.0, 0.0, 0.0, 0.0])


def test_wc_selectors_read_their_key():
    pool = FakePool(np.repeat(np.arange(2), 10))
    wc = {0: {"wc_adam": 1.0, "wc_count_x1": 0.9, "wc_count_x10": 0.1},
          1: {"wc_adam": 2.0, "wc_count_x1": 0.5, "wc_count_x10": 0.3}}
    a, c, c10 = WCAdam(0.5, 0.1), WCCount(0.5, 0.1), WCCount(0.5, 0.1, "wc_count_x10")
    for s in (a, c, c10):
        s.init(pool, np.random.default_rng(0))
        _round(s, 0, [1.0, 1.0])
    assert np.argmax(_round(a, 1, [1, 1], wc)["raw"]) == 1
    assert np.argmax(_round(c, 1, [1, 1], wc)["raw"]) == 0
    assert np.argmax(_round(c10, 1, [1, 1], wc)["raw"]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="wc_numbers runs on CUDA")
def test_wc_numbers_against_manual_adam_step():
    from curiosity.train.wc import wc_numbers

    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 4, bias=False).cuda()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    for _ in range(3):  # build up a second moment
        lin(torch.randn(16, 8, device="cuda")).pow(2).mean().backward()
        opt.step()
        opt.zero_grad()
    lin(torch.randn(16, 8, device="cuda")).pow(2).mean().backward()
    g = lin.weight.grad.clone()
    v = opt.state[lin.weight]["exp_avg_sq"].clone()
    out = wc_numbers(lin, opt, lr=1e-2)
    step = 1e-2 * g / ((v / (1 - 0.999 ** 3)).sqrt() + 1e-8)
    assert out["wc_adam"] == pytest.approx(step.norm().item(), rel=1e-5)
    assert out["wc_sgd"] == pytest.approx(g.norm().item(), rel=1e-5)
    frac = (step.abs() > lin.weight.abs() / 256).float().mean().item()
    assert out["wc_count_x1"] == pytest.approx(frac)
    assert out["wc_count_x01"] >= out["wc_count_x1"] >= out["wc_count_x10"]
    assert torch.equal(opt.state[lin.weight]["exp_avg_sq"], v)  # optimizer state untouched
