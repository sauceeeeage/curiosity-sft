import pytest

from curiosity.compute import (
    Accountant,
    backward_flops,
    budget_flops,
    forward_flops,
    generation_flops,
    train_flops,
)
from curiosity.train.loop import lr_at


def test_flops_formulas():
    n = 1_000
    assert forward_flops(n, 10) == 2 * n * 10
    assert backward_flops(n, 10, "full") == 4 * n * 10
    assert backward_flops(n, 10, "lora") == 2 * n * 10
    assert train_flops(n, 10, "full") == 6 * n * 10
    assert train_flops(n, 10, "lora") == 4 * n * 10
    assert generation_flops(n, 5, 7) == 2 * n * 12
    assert budget_flops(n, 100, 50.0, "lora") == 4 * n * 100 * 50


def test_accountant_charges_only_charged_categories():
    a = Accountant()
    a.add("train", 10.0)
    a.add("probe", 2.0)
    a.add("logging", 100.0)
    a.add("one_time", 1000.0)
    assert a.charged() == 12.0
    with pytest.raises(ValueError):
        a.add("bogus", 1.0)
    b = Accountant()
    b.load_state_dict(a.state_dict())
    assert b.charged() == 12.0


def test_lr_schedule():
    peak = 1e-4
    assert lr_at(0.0, peak, 0.03, 0.1) < peak * 0.05
    assert lr_at(0.03, peak, 0.03, 0.1) == pytest.approx(peak)
    assert lr_at(1.0, peak, 0.03, 0.1) == pytest.approx(0.1 * peak)
    mid = lr_at(0.515, peak, 0.03, 0.1)
    assert mid == pytest.approx(peak * (1 - 0.5 * 0.9))
    xs = [lr_at(f / 100, peak, 0.03, 0.1) for f in range(3, 101)]
    assert all(a >= b for a, b in zip(xs, xs[1:]))
