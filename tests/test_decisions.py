import importlib.util

import numpy as np
import pandas as pd
import pytest

from mlkit.costs import asymmetric_cost, decision_offset
from mlkit.forecast import ForecastConfig, run_forecast
from mlkit.regression import RegressionConfig, run_regression


def test_decision_offset_matches_newsvendor_quantile():
    r = np.random.default_rng(0).normal(size=20000)
    # eksik tahmin 3 kat pahalı → q = 0.75 → normal için ~0.674
    assert decision_offset(r, 3, 1) == pytest.approx(0.674, abs=0.03)
    # eşit maliyet → medyan (~0)
    assert abs(decision_offset(r, 1, 1)) < 0.03


def test_asymmetric_cost_values():
    y = np.array([10.0])
    assert asymmetric_cost(y, [8.0], 5, 1) == pytest.approx(10.0)   # eksik: 2 * 5
    assert asymmetric_cost(y, [12.0], 5, 1) == pytest.approx(2.0)   # fazla: 2 * 1


def test_regression_offset_follows_costs():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(scale=1.0, size=n)})
    up = run_regression(RegressionConfig(target="y", models=("ridge",), search_iter=2, cv_folds=3,
                                         under_cost=5, over_cost=1), df)
    down = run_regression(RegressionConfig(target="y", models=("ridge",), search_iter=2, cv_folds=3,
                                           under_cost=1, over_cost=5), df)
    assert up.offset > down.offset
    assert up.cost_adjusted is not None and np.isfinite(up.cost_adjusted)


def test_forecast_offset_is_reported():
    rng = np.random.default_rng(1)
    t = pd.date_range("2024-01-01", periods=300, freq="D")
    v = 20 + np.sin(np.arange(300) / 5) * 5 + rng.normal(size=300)
    cfg = ForecastConfig(time_col="t", value_col="v", models=("ridge",), search_iter=2, cv_folds=3,
                         under_cost=4, over_cost=1)
    res = run_forecast(cfg, pd.DataFrame({"t": t, "v": v}))
    assert np.isfinite(res.cost_adjusted) and np.isfinite(res.cost_plain)


def test_small_data_disables_early_stopping():
    from mlkit.boost import EarlyStopWrapper
    lgb = pytest.importorskip("lightgbm")
    from lightgbm import LGBMClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = (X[:, 0] > 0).astype(int)
    w = EarlyStopWrapper(LGBMClassifier(n_estimators=1000, verbose=-1), rounds=10).fit(X, y)
    assert w.early_stopped_ is False
    assert w.estimator_.n_estimators == 200
    assert w.predict_proba(X[:4]).shape == (4, 2)


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm kurulu değil")
def test_large_data_uses_early_stopping_without_eval_warning():
    import warnings
    from mlkit.boost import EarlyStopWrapper
    from lightgbm import LGBMClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = (X[:, 0] + rng.normal(scale=0.5, size=600) > 0).astype(int)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        w = EarlyStopWrapper(LGBMClassifier(n_estimators=1000, verbose=-1), rounds=10).fit(X, y)
    assert w.early_stopped_ is True
    assert not any("eval_set" in str(r.message) for r in rec)
