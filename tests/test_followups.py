"""Follow-ups after Exp 3 (Dec 6): PRETRAIN-T, MIX-T and RAND-short on the CPU, plus the follow-up
configs and fit files they read."""

import glob
import json
import os

import numpy as np
import pytest
import yaml

from curiosity.selectors.followups import short_tilt_order
from curiosity.selectors.registry import make_selector
from curiosity.selectors.score_based import mix_probs, rank_normalize

N = 6
SEL = {"tau": 0.5, "epsilon": 0.1, "wc_count_variant": "wc_count_x1_A"}


class _Pool:
    def __init__(self, n=N, per=40, seed=0):
        self.clusters = np.repeat(np.arange(n), per)
        self.n_tokens = np.random.default_rng(seed).integers(20, 1000, size=n * per)

    def __len__(self):
        return len(self.clusters)


def _roundtrip(sel):
    return json.loads(json.dumps(sel.state_dict()))  # checkpoints store the state as JSON


# ---------- PRETRAIN-T ----------
@pytest.fixture
def pretrain(tmp_path):
    rng = np.random.default_rng(1)
    pca = rng.normal(size=(N, 32))
    np.savez(tmp_path / "cluster_features.npz", pca=pca)
    fit = {"mu": rng.normal(size=34).tolist(), "sd": (1 + rng.random(34)).tolist(),
           "w": rng.normal(size=34).tolist(), "ym": 0.3}
    (tmp_path / "fit.json").write_text(json.dumps(fit))
    cfg = {"selection": SEL, "pool_dir": str(tmp_path), "followup": {"pretrained_fit": str(tmp_path / "fit.json")}}
    sel = make_selector("pretrain-t", cfg)
    pool = _Pool()
    sel.init(pool, np.random.default_rng(0))
    sel.prepare({})
    return sel, pca, fit, pool


def test_pretrain_t_measures_nothing_and_warms_up_uniformly(pretrain):
    sel, *_ = pretrain
    assert not sel.uses_rounds and not sel.needs_wc and not sel.needs_solve
    assert sel.clusters_to_probe(1) is None
    assert sel.score_round(0, {"probe_loss": dict.fromkeys(range(N), 1.0), "wc": None}) is None
    assert np.allclose(sel.sampling_probs(), np.full(N, 1 / N))


def test_pretrain_t_predicts_from_free_inputs_and_mixes_like_t_learn(pretrain):
    sel, pca, fit, pool = pretrain
    sel.select(50)
    sel.progress = 0.25
    out = sel.score_round(2, {"probe_loss": dict.fromkeys(range(N), 9.0), "wc": None})
    left = np.array([len(sel.sampler.queues[c]) for c in range(N)]) / 40
    X = np.column_stack([pca, np.full(N, 0.25), left])
    pred = ((X - np.array(fit["mu"])) / np.array(fit["sd"])) @ np.array(fit["w"]) + fit["ym"]
    assert np.allclose(out["raw"], pred)
    active = sel.sampler.active()
    assert np.allclose(out["p"], mix_probs(rank_normalize(pred, active), active, 0.5, 0.1))
    assert np.allclose(sel.sampling_probs(), out["p"])
    # ignores the learner's measurements: other probe losses give the same mix
    out2 = sel.score_round(2, {"probe_loss": dict.fromkeys(range(N), 0.1), "wc": {c: {} for c in range(N)}})
    assert np.allclose(out2["p"], out["p"])
    costs = sel.pop_costs()
    assert set(costs) == {"teacher"} and costs["teacher"][0] > 0 and sel.pop_costs() == {}


def test_pretrain_t_state_roundtrip(pretrain, tmp_path):
    sel, *_ = pretrain
    sel.progress = 0.3
    sel.score_round(1, {"probe_loss": {}, "wc": None})
    sel.select(30)
    st = _roundtrip(sel)
    nxt = sel.select(20)
    cfg = {"selection": SEL, "pool_dir": str(tmp_path), "followup": {"pretrained_fit": str(tmp_path / "fit.json")}}
    sel2 = make_selector("pretrain-t", cfg)
    sel2.init(_Pool(), np.random.default_rng(0))
    sel2.load_state_dict(st)
    assert sel2.select(20) == nxt


def test_pretrain_t_features_match_last_nights_replay_columns():
    """[topic PCA, budget used, examples left] = the replay's FREE columns, in that order."""
    import sys

    sys.path.insert(0, "scripts")
    from overnight_tlearn_ablation import FREE, cols

    assert cols(FREE) == list(range(32)) + [35, 36]


# ---------- MIX-T ----------
def _mix(tmp_path, share):
    (tmp_path / "mix.json").write_text(json.dumps({"share": share}))
    return make_selector("mix-t", {"selection": SEL, "followup": {"mix_shares": str(tmp_path / "mix.json")}})


def test_mix_t_follows_its_fixed_shares(tmp_path):
    share = [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]
    sel = _mix(tmp_path, share)
    pool = _Pool(per=2000)
    sel.init(pool, np.random.default_rng(0))
    assert not sel.uses_rounds and np.allclose(sel.sampling_probs(), share)
    idx = sel.select(3000)
    assert len(set(idx)) == len(idx)
    got = np.bincount(pool.clusters[idx], minlength=N) / len(idx)
    assert np.abs(got - np.array(share)).max() < 0.03


def test_mix_t_moves_on_when_a_cluster_runs_out(tmp_path):
    sel = _mix(tmp_path, [0.9, 0.02, 0.02, 0.02, 0.02, 0.02])
    pool = _Pool(per=40)
    sel.init(pool, np.random.default_rng(0))
    idx = sel.select(len(pool))
    assert sorted(idx) == list(range(len(pool)))


def test_mix_t_deterministic_and_resumable(tmp_path):
    share = [0.4, 0.3, 0.1, 0.1, 0.05, 0.05]
    a, b = _mix(tmp_path, share), _mix(tmp_path, share)
    a.init(_Pool(), np.random.default_rng(3))
    b.init(_Pool(), np.random.default_rng(3))
    assert a.select(40) == b.select(40)
    st = _roundtrip(a)
    nxt = a.select(30)
    c = _mix(tmp_path, share)
    c.init(_Pool(), np.random.default_rng(3))
    c.load_state_dict(st)
    assert c.select(30) == nxt


# ---------- RAND-short ----------
def test_short_tilt_draw_probabilities():
    """The first draw picks example i with probability ∝ exp(−λ·n_i)."""
    n = np.array([100, 400, 900])
    lam = 0.002
    first = [short_tilt_order(n, lam, np.random.default_rng(s))[0] for s in range(20000)]
    got = np.bincount(first, minlength=3) / len(first)
    want = np.exp(-lam * n) / np.exp(-lam * n).sum()
    assert np.abs(got - want).max() < 0.012


def test_rand_short_is_a_shorter_random_order():
    pool = _Pool(per=500)
    sel = make_selector("rand-short", {"selection": SEL, "followup": {"length_lambda": 0.002}})
    sel.init(pool, np.random.default_rng(0))
    assert not sel.uses_rounds and sel.sampling_probs() is None
    first = sel.select(600)
    rest = sel.select(len(pool))
    assert sorted(first + rest) == list(range(len(pool)))
    assert pool.n_tokens[first].mean() < pool.n_tokens.mean() - 50
    st = _roundtrip(sel)
    s2 = make_selector("rand-short", {"selection": SEL, "followup": {"length_lambda": 0.002}})
    s2.init(pool, np.random.default_rng(0))
    s2.load_state_dict(st)
    assert s2.select(10) == sel.select(10) == []


def test_rand_short_lambda_zero_is_plain_random():
    pool = _Pool(per=500)
    sel = make_selector("rand-short", {"selection": SEL, "followup": {"length_lambda": 0.0}})
    sel.init(pool, np.random.default_rng(0))
    first = sel.select(1500)
    assert abs(pool.n_tokens[first].mean() - pool.n_tokens.mean()) < 25


# ---------- the follow-up configs and fit files ----------
needs_files = pytest.mark.skipif(not os.path.exists("configs/fu-main/pretrain-t.yaml"),
                                 reason="follow-up configs not generated")


@needs_files
def test_followup_configs_share_settings_with_rand():
    for path, ref in [*[(p, "configs/exp1a/rand.yaml") for p in glob.glob("configs/fu-main/*.yaml")],
                      *[(p, "configs/junk20/rand.yaml") for p in glob.glob("configs/fu-junk20/*.yaml")]]:
        cfg, base = yaml.safe_load(open(path)), yaml.safe_load(open(ref))
        for k in base:
            if k not in ("exp", "method"):
                assert cfg[k] == base[k], (path, k)
        make_selector(cfg["method"], cfg)  # builds


@needs_files
def test_pretrain_t_fits_leave_out_the_run_seed():
    main = json.load(open("results/followups/pretrain_t/main.json"))
    assert set(main["train_seeds"]) <= set(range(5)) and main["pool_dir"] == "data/pools/main"
    for k in range(5):
        cfg = yaml.safe_load(open(f"configs/fu-junk20/pretrain-t-s{k}.yaml"))
        fit = json.load(open(cfg["followup"]["pretrained_fit"]))
        assert cfg["followup"]["for_seed"] == k and k not in fit["train_seeds"]
        assert len(fit["train_seeds"]) == 4 and fit["pool_dir"] == "data/pools/junk20"


@needs_files
def test_mix_t_shares_are_a_distribution_over_all_clusters():
    d = json.load(open("results/followups/mix_t_shares.json"))
    s = np.array(d["share"])
    assert len(s) == 34 and abs(s.sum() - 1) < 1e-9 and (s > 0).all()


# ---------- WC-ONCE (post hoc) ----------
def _wc_stats(vals, key="wc_count_x1_A"):
    return {"probe_loss": dict.fromkeys(range(N), 1.0), "wc": {c: {key: float(v)} for c, v in enumerate(vals)}}


def _wc_once():
    cfg = {"selection": SEL}
    a, b = make_selector("wc-once", cfg), make_selector("wc-count", cfg)
    for s in (a, b):
        s.init(_Pool(), np.random.default_rng(0))
        s.prepare({})
        s.score_round(0, {"probe_loss": dict.fromkeys(range(N), 1.0), "wc": None})
    return a, b


def test_wc_once_measures_every_cluster_once_then_nothing():
    a, _ = _wc_once()
    assert a.needs_wc and a.uses_rounds  # round 1 is measured and charged exactly like WC-Count's
    assert a.clusters_to_probe(1) is None
    assert all(a.clusters_to_probe(r) == [] for r in range(2, 8))  # empty list: the loop measures nothing


def test_wc_once_round1_is_wc_count_then_frozen():
    a, b = _wc_once()
    v1 = [0.3, 0.1, 0.5, 0.2, 0.6, 0.4]
    out_a, out_b = a.score_round(1, _wc_stats(v1)), b.score_round(1, _wc_stats(v1))
    assert np.allclose(out_a["p"], out_b["p"])  # identical to WC-Count at round 1
    p1 = out_a["p"].copy()
    later = a.score_round(2, {"probe_loss": {}, "wc": {}})  # what the loop passes when nothing is probed
    assert np.allclose(later["p"], p1) and np.allclose(later["raw"], v1) and later["log"]["probed"] == []
    out_b2 = b.score_round(2, _wc_stats(list(reversed(v1))))  # WC-Count would move with new scores
    assert not np.allclose(out_b2["p"], p1)


def test_wc_once_reforms_the_mix_over_active_clusters():
    a, _ = _wc_once()
    a.score_round(1, _wc_stats([0.3, 0.1, 0.5, 0.2, 0.6, 0.4]))
    a.sampler.queues[4] = []  # the top cluster runs out
    out = a.score_round(3, {"probe_loss": {}, "wc": {}})
    assert out["p"][4] == 0 and abs(out["p"].sum() - 1) < 1e-12


def test_wc_once_state_roundtrip():
    a, _ = _wc_once()
    a.score_round(1, _wc_stats([0.3, 0.1, 0.5, 0.2, 0.6, 0.4]))
    st = _roundtrip(a)
    b = make_selector("wc-once", {"selection": SEL})
    b.init(_Pool(), np.random.default_rng(0))
    b.load_state_dict(st)
    assert np.allclose(b.score_round(2, {"probe_loss": {}, "wc": {}})["p"], a.score_round(2, {"probe_loss": {}, "wc": {}})["p"])


@pytest.mark.skipif(not os.path.exists("configs/fu-shortn/rand-short-s5.yaml"), reason="SHORT-N configs not generated")
def test_shortn_and_steps_configs_differ_only_where_intended():
    short = yaml.safe_load(open("configs/fu-main/rand-short.yaml"))
    rand = yaml.safe_load(open("configs/exp1a/rand.yaml"))
    for k in range(5, 10):
        sn = yaml.safe_load(open(f"configs/fu-shortn/rand-short-s{k}.yaml"))
        assert {x for x in short if sn[x] != short[x]} == {"exp", "budget"}
        assert sn["budget"]["mode"] == "examples" and sn["method"] == "rand-short"
        rs = yaml.safe_load(open(f"configs/fu-steps/rand-s{k}.yaml"))
        assert {x for x in rand if rs[x] != rand[x]} == {"exp", "optim"}
        assert {x for x in rand["optim"] if rs["optim"][x] != rand["optim"][x]} == {"batch_size"}
        assert 40 <= rs["optim"]["batch_size"] < 64 and rs["method"] == "rand"


def test_e2_cut_keeps_the_prompt_and_the_first_reply_tokens():
    import sys

    sys.path.insert(0, "scripts")
    from followup_e2_wc_length import cut

    IG = -100
    ids = list(range(10))
    labels = [IG, IG, IG, 3, 4, 5, 6, 7, 8, 9]  # prompt 0-2, reply 3-9 (7 reply tokens)
    assert cut(ids, labels, 4, IG) == (ids[:7], labels[:7])
    assert cut(ids, labels, 7, IG) == (ids, labels)
    assert cut(ids, labels, 8, IG) is None
