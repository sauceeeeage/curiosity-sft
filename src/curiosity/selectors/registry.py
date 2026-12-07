"""Method name → selector."""

from __future__ import annotations

from curiosity.selectors.base import Selector
from curiosity.selectors.followups import MixT, PretrainT, RandShort, WCOnce
from curiosity.selectors.rand import Rand
from curiosity.selectors.score_based import GoldRef, HighLoss, LPAbs, LPRel, ScoreSelector, WCAdam, WCCount
from curiosity.selectors.solve import GoldSolve, LPSolve
from curiosity.selectors.replay import ORDERS, Replay
from curiosity.selectors.teachers import TExcess
from curiosity.selectors.teachers_learn import TLearn
from curiosity.selectors.teachers_llm import TLLM, TLLMBlind, TLLMShuffled
from curiosity.selectors.static import MidPPL, StaticE2H, Unif


def make_selector(method: str, cfg: dict) -> Selector:
    sel = cfg["selection"]
    tau, eps = sel["tau"], sel["epsilon"]
    makers = {
        "rand": lambda: Rand(),
        "full": lambda: Rand(),  # FULL: one pass over the whole pool in random order
        "unif": lambda: Unif(),
        "mid-ppl": lambda: MidPPL(),
        "static-e2h": lambda: StaticE2H(eps),
        "high-loss": lambda: HighLoss(tau, eps),
        "lp-rel": lambda: LPRel(tau, eps),
        "lp-abs": lambda: LPAbs(tau, eps),
        "gold-ref": lambda: GoldRef(tau, eps),
        "wc-adam": lambda: WCAdam(tau, eps),
        "wc-count": lambda: WCCount(tau, eps, sel.get("wc_count_variant", "wc_count_x1")),
        "lp-solve": lambda: LPSolve(tau, eps),
        "gold-solve": lambda: GoldSolve(tau, eps),
    }
    t = cfg.get("teacher") or {}  # Exp 3 teachers (configs/exp3)
    makers["t-excess"] = lambda: TExcess(tau, eps)
    makers["t-learn"] = lambda: TLearn(tau, eps, t["target"], sel.get("wc_count_variant", "wc_count_x1"),
                                       t["probe_frac"], t["random_frac"])
    makers["t-llm"] = lambda: TLLM(eps, t["k"], t["shortlist"])
    makers["t-llm-blind"] = lambda: TLLMBlind(eps, t["k"], t["shortlist"])
    makers["t-llm-shuffled"] = lambda: TLLMShuffled(eps, t["k"], t["shortlist"])
    fu = cfg.get("followup") or {}  # follow-ups after Exp 3 (Dec 6): selectors/followups.py
    makers["pretrain-t"] = lambda: PretrainT(tau, eps, fu["pretrained_fit"], cfg["pool_dir"])
    makers["mix-t"] = lambda: MixT(fu["mix_shares"])
    makers["rand-short"] = lambda: RandShort(fu["length_lambda"])
    makers["wc-once"] = lambda: WCOnce(tau, eps, sel.get("wc_count_variant", "wc_count_x1"))
    for order in ORDERS:  # Exp 2 order replay; `replay.lr` picks source or constant LR
        makers[f"order-{order}"] = (lambda o=order: Replay(o, (cfg.get("replay") or {}).get("lr", "source"),
                                                           cfg["optim"]["warmup_frac"]))
    if method not in makers:
        raise ValueError(f"selector {method!r} is not implemented yet")
    s = makers[method]()
    warmup = sel.get("warmup", "uniform")
    if warmup != "uniform":  # decision 34.4: only for selectors that use the shared warmup
        if warmup != "natural" or not isinstance(s, ScoreSelector) \
                or type(s).sampling_probs is not ScoreSelector.sampling_probs:
            raise ValueError(f"selection.warmup={warmup!r} is not supported for {method!r}")
        s.warmup = warmup
    return s
