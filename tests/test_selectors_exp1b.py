"""Exp 1b selectors (LP-solve, GOLD-solve): scoring formulas, grouped ranks, resume."""

import numpy as np
import pytest

from curiosity.selectors.registry import make_selector
from curiosity.selectors.solve import grouped_rank


class _Pool:
    def __init__(self, clusters):
        self.clusters = np.asarray(clusters)


def _make(method, n_clusters=6, per=20, verifiable=(0, 1, 2), ref=None):
    cfg = {"selection": {"tau": 0.5, "epsilon": 0.1}}
    sel = make_selector(method, cfg)
    sel.init(_Pool(np.repeat(np.arange(n_clusters), per)), np.random.default_rng(0))
    ctx = {"verifiable_clusters": list(verifiable)}
    if ref is not None:
        ctx["ref_loss"] = {c: ref[c] for c in range(n_clusters)}
    sel.prepare(ctx)
    return sel


def _stats(loss, solve):
    return {"probe_loss": dict(enumerate(loss)), "wc": None,
            "solve_rate": {c: s for c, s in solve.items()}}


def test_grouped_rank_ranks_within_each_group():
    raw = np.array([0.5, 0.1, 0.3, 100.0, -5.0, 7.0])
    group = np.array([True, True, True, False, False, False])
    r = grouped_rank(raw, np.ones(6, bool), group)
    # verifiable: 0.1 < 0.3 < 0.5 ; others: -5 < 7 < 100 -> both spread over [0, 1]
    assert np.allclose(r, [1.0, 0.0, 0.5, 1.0, 0.0, 0.5])


def test_grouped_rank_skips_inactive():
    raw = np.array([0.5, 0.1, 0.3, 1.0])
    group = np.array([True, True, False, False])
    active = np.array([True, False, True, True])
    r = grouped_rank(raw, active, group)
    assert np.isnan(r[1]) and r[0] == 1.0 and np.allclose(r[2:], [0.0, 1.0])


def test_lp_solve_uses_solve_change_on_verifiable_and_lp_rel_elsewhere():
    sel = _make("lp-solve")
    assert sel.needs_solve and sel.uses_rounds and not sel.needs_wc
    l0 = np.array([1.0, 1.0, 1.0, 2.0, 1.0, 1.0])
    l1 = np.array([0.9, 0.9, 0.9, 1.0, 0.9, 0.99])
    s0 = {0: 0.25, 1: 0.5, 2: 0.0}
    s1 = {0: 0.5, 1: 0.375, 2: 0.0625}
    assert sel.score_round(0, _stats(l0, s0)) is None
    assert np.allclose(sel.sampling_probs(), 1 / 6)  # warmup: uniform
    out = sel.score_round(1, _stats(l1, s1))
    assert np.allclose(out["raw"][:3], [0.25, -0.125, 0.0625])
    assert np.allclose(out["raw"][3:], [0.5, 0.1, 0.01])  # (L0 - L1) / L0
    assert np.allclose(out["rank"], [1.0, 0.0, 0.5, 1.0, 0.5, 0.0])
    assert np.isclose(out["p"].sum(), 1.0) and (out["p"] >= 0.1 / 6 - 1e-12).all()


def test_gold_solve_uses_s_times_1_minus_s_and_gold_ref_elsewhere():
    ref = np.array([0.5] * 6)
    sel = _make("gold-solve", ref=ref)
    l0 = np.array([1.0] * 6)
    l1 = np.array([0.9, 0.9, 0.9, 0.75, 0.55, 0.98])
    sel.score_round(0, _stats(l0, {0: 0.0, 1: 0.0, 2: 0.0}))
    out = sel.score_round(1, _stats(l1, {0: 0.5, 1: 0.875, 2: 0.0}))
    assert np.allclose(out["raw"][:3], [0.25, 0.875 * 0.125, 0.0])
    f = (1.0 - l1[3:]) / 0.5  # fraction of the gap to the reference closed
    assert np.allclose(out["raw"][3:], 1 - 2 * np.abs(f - 0.5))


def test_gold_solve_resume_reproduces_scores():
    ref = np.array([0.5] * 6)
    a = _make("gold-solve", ref=ref)
    l0, l1, l2 = np.ones(6), np.full(6, 0.8), np.full(6, 0.7)
    a.score_round(0, _stats(l0, {0: 0.0, 1: 0.1, 2: 0.2}))
    a.score_round(1, _stats(l1, {0: 0.2, 1: 0.3, 2: 0.4}))
    a.select(10)
    state = a.state_dict()
    b = _make("gold-solve", ref=ref)
    b.load_state_dict(state)
    oa = a.score_round(2, _stats(l2, {0: 0.5, 1: 0.6, 2: 0.9}))
    ob = b.score_round(2, _stats(l2, {0: 0.5, 1: 0.6, 2: 0.9}))
    assert np.allclose(oa["p"], ob["p"]) and a.select(12) == b.select(12)


@pytest.mark.parametrize("method", ["lp-solve", "gold-solve"])
def test_solve_selectors_draw_mixed_batches_without_reuse(method):
    sel = _make(method, ref=np.full(6, 0.5))
    seen = set()
    for _ in range(5):
        b = sel.select(16)
        assert len(b) == 16 and not (set(b) & seen)
        seen |= set(b)
