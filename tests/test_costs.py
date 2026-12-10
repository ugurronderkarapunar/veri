import numpy as np

from mlkit.costs import choose_threshold, cost_curve


def test_expensive_false_negative_lowers_threshold():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    low = choose_threshold(y, p, fn_cost=10, fp_cost=1).threshold
    high = choose_threshold(y, p, fn_cost=1, fp_cost=10).threshold
    assert low < high


def test_cost_curve_matches_choice():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    table = cost_curve(y, p, 5, 1)
    choice = choose_threshold(y, p, 5, 1)
    assert choice.expected_cost == table["cost"].min()


def test_single_class_raises():
    import pytest
    with pytest.raises(ValueError):
        choose_threshold(np.zeros(5), np.linspace(0, 1, 5), 1, 1)
