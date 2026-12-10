import importlib.util

import numpy as np
import pandas as pd
import pytest

from mlkit import PipelineConfig, run
from mlkit.advanced import feature_stability
from mlkit.forecast import ForecastConfig, make_features, run_forecast, walk_forward
from mlkit.regression import RegressionConfig, regression_subgroup_table, run_regression, target_transform_experiment

FAST = dict(models=("logistic",), search_iter=2, cv_folds=3, test_size=0.25)


def _series(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", periods=n, freq="D")
    y = 50 + 0.05 * np.arange(n) + 10 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(scale=2, size=n)
    return pd.DataFrame({"tarih": t, "satis": y})


def test_forecast_features_do_not_see_future():
    df = _series(120)
    cfg = ForecastConfig(time_col="tarih", value_col="satis", lags=(1, 2), windows=(3,))
    X_full, _, _, _ = make_features(cfg, df)
    X_part, _, _, _ = make_features(cfg, df.iloc[:60])
    # İlk 60 satırın özellikleri, dosyanın geri kalanı olsa da aynı olmalı (gelecek sızmaz)
    pd.testing.assert_frame_equal(X_full.iloc[:60], X_part, check_dtype=False)


def test_forecast_runs_and_reports_baselines():
    cfg = ForecastConfig(time_col="tarih", value_col="satis", seasonal_period=7,
                         models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, _series())
    assert np.isfinite(res.metrics["MAE"]) and np.isfinite(res.naive_mae)
    assert res.seasonal_mae is not None
    assert {"gerçek", "tahmin", "naif tahmin", "mevsimsel naif"} <= set(res.predictions.columns)
    assert res.next_time > _series()["tarih"].iloc[-1]


def test_forecast_beats_naive_on_seasonal_signal():
    cfg = ForecastConfig(time_col="tarih", value_col="satis", seasonal_period=7,
                         models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, _series(500))
    assert res.metrics["MAE"] < res.naive_mae


def test_forecast_config_rejects_zero_lag():
    with pytest.raises(ValueError):
        ForecastConfig(time_col="t", value_col="v", lags=(0, 1))


def test_walk_forward_blocks():
    cfg = ForecastConfig(time_col="tarih", value_col="satis", models=("ridge",))
    t = walk_forward(cfg, _series(400), folds=2)
    assert len(t) >= 1 and "naife göre iyileşme %" in t.columns


def test_regression_subgroup_and_log_experiment():
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"x1": rng.normal(size=n), "bolge": rng.choice(["K", "B"], n)})
    df["y"] = np.exp(0.5 * df["x1"] + rng.normal(scale=0.2, size=n)) + 1
    cfg = RegressionConfig(target="y", models=("ridge",), search_iter=2, cv_folds=3)
    res = run_regression(cfg, df)
    sg = regression_subgroup_table(res.test_X, res.test_pred["gerçek"], res.test_pred["tahmin"], "bolge", min_n=5)
    assert sg["satır"].sum() == res.n_test
    t = target_transform_experiment(cfg, df)
    assert list(t["hedef"]) == ["ham", "log1p dönüşümlü"]


def test_log_target_rejects_negative():
    df = pd.DataFrame({"x": np.arange(100.0), "y": np.arange(100.0) - 50})
    with pytest.raises(ValueError):
        run_regression(RegressionConfig(target="y", models=("ridge",), log_target=True), df)


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm kurulu değil")
def test_lightgbm_early_stopping_uses_validation(df):
    from mlkit.boost import EarlyStopWrapper
    from lightgbm import LGBMClassifier
    X = df.drop(columns=["Gecikti", "kategori", "tarih", "x2_metin", "aktif"]).fillna(0).to_numpy()
    y = df["Gecikti"].to_numpy()
    w = EarlyStopWrapper(LGBMClassifier(n_estimators=1000, verbose=-1), rounds=10).fit(X, y)
    assert w.best_iteration_ is not None and w.best_iteration_ < 1000
    assert w.predict_proba(X[:5]).shape == (5, 2)


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="xgboost kurulu değil")
def test_xgboost_early_stopping_runs(df):
    from mlkit.boost import EarlyStopWrapper
    from xgboost import XGBClassifier
    X = df.drop(columns=["Gecikti", "kategori", "tarih", "x2_metin", "aktif"]).fillna(0).to_numpy()
    y = df["Gecikti"].to_numpy()
    w = EarlyStopWrapper(XGBClassifier(n_estimators=1000), rounds=10).fit(X, y)
    assert w.predict_proba(X[:5]).shape == (5, 2)
    assert w.best_iteration_ is not None and w.best_iteration_ < 1000


@pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm kurulu değil")
def test_lightgbm_in_search_with_early_stopping(df):
    res = run(PipelineConfig(target="Gecikti", models=("lightgbm",), search_iter=2, cv_folds=3,
                             test_size=0.25), df)
    assert res.best_model == "lightgbm"
