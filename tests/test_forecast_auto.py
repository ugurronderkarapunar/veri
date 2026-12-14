import numpy as np
import pandas as pd

from mlkit.forecast import ForecastConfig, auto_forecast, detect_season, run_forecast, run_forecast_by_group


def _daily(n=240, period=7, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=n, freq="D")
    y = 100 + 0.3 * np.arange(n) + 20 * np.sin(2 * np.pi * np.arange(n) / period) + rng.normal(scale=3, size=n)
    return pd.DataFrame({"tarih": t, "satis": y})


def test_detect_season_finds_weekly_cycle_and_none_for_noise():
    df = _daily()
    assert detect_season(df["satis"]) == 7
    noise = pd.Series(np.random.default_rng(1).normal(size=240))
    assert detect_season(noise) is None


def test_auto_forecast_sets_season_and_explains():
    df = _daily()
    cfg, decisions = auto_forecast(df, "tarih", "satis")
    assert cfg.seasonal_period == 7
    assert 7 in cfg.lags
    topics = [t for t, _ in decisions]
    assert "mevsimsellik" in topics and "gecikmeler" in topics


def test_forecast_interval_brackets_next_value():
    cfg = ForecastConfig(time_col="tarih", value_col="satis", seasonal_period=7, models=("ridge",),
                         search_iter=2, cv_folds=3)
    res = run_forecast(cfg, _daily())
    assert res.interval is not None
    lo, hi = res.interval
    assert lo < hi


def test_group_forecast_reports_skipped_and_fitted_groups():
    a = _daily(200, seed=2)
    b = _daily(20, seed=3)
    df = pd.concat([a.assign(urun="A"), b.assign(urun="B")], ignore_index=True)
    cfg = ForecastConfig(time_col="tarih", value_col="satis", seasonal_period=7, models=("ridge",),
                         search_iter=2, cv_folds=3)
    table = run_forecast_by_group(cfg, df, "urun")
    status = dict(zip(table["grup"], table["durum"], strict=True))
    assert status["A"] == "tamam"
    assert status["B"].startswith("atlandı")
