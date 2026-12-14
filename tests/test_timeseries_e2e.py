"""Zaman serisi uçtan uca: CSV baytları → okuma → kapı → eğitim → doğrulama → ileri tahmin.

Veri gerçekçi: Türkçe gün.ay.yıl tarihleri, haftalık mevsimsellik, eksik değerler ve tekrarlayan trend.
"""
import numpy as np
import pandas as pd

from mlkit.forecast import ForecastConfig, run_forecast
from mlkit.gates import forecast_gate
from mlkit.loading import read_table
from mlkit.suggest import skill_verdict


def _csv_bytes(n=240, seed=7):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=n, freq="D")
    y = 200 + 0.8 * np.arange(n) + 25 * np.sin(2 * np.pi * np.arange(n) / 7) + rng.normal(scale=5, size=n)
    y[[30, 90, 150]] = np.nan  # eksik gözlemler
    df = pd.DataFrame({"Tarih": t.strftime("%d.%m.%Y"), "Satış": np.round(y, 2)})
    return df.to_csv(index=False).encode("utf-8")


def test_turkish_dates_pass_gate_and_read_back_in_order():
    df = read_table("satis.csv", _csv_bytes())
    gate = forecast_gate(df, "Tarih", "Satış")
    assert gate["durum"] != "kapalı", gate
    cfg = ForecastConfig(time_col="Tarih", value_col="Satış", horizon=1, seasonal_period=7,
                         models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, df)
    # Sonraki dönem, son tarihten bir gün sonra olmalı (gün.ay.yıl okunmuş olmalı)
    assert res.next_time == pd.Timestamp("2025-01-01") + pd.Timedelta(days=240)
    assert np.isfinite(res.next_value)
    assert res.n_train > 0 and res.n_test > 0
    assert set(res.predictions.columns) >= {"zaman", "gerçek", "tahmin", "naif tahmin"}


def test_model_beats_naive_on_seasonal_turkish_series():
    df = read_table("satis.csv", _csv_bytes())
    cfg = ForecastConfig(time_col="Tarih", value_col="Satış", horizon=1, seasonal_period=7,
                         models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, df)
    verdict = skill_verdict(res.improvement_vs_naive, "son değeri tekrarlama")
    assert res.improvement_vs_naive > 0
    assert verdict["level"] in {"iyi", "benzer"}


def test_predictions_follow_time_order_without_gaps():
    df = read_table("satis.csv", _csv_bytes())
    cfg = ForecastConfig(time_col="Tarih", value_col="Satış", models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, df)
    times = pd.to_datetime(res.predictions["zaman"])
    assert times.is_monotonic_increasing
    assert times.diff().dropna().eq(pd.Timedelta(days=1)).all()


def test_turkish_decimal_comma_values_are_used():
    rng = np.random.default_rng(3)
    t = pd.date_range("2025-01-01", periods=120, freq="D")
    y = 1000 + 2.5 * np.arange(120) + rng.normal(scale=3, size=120)
    df = pd.DataFrame({"Tarih": t.strftime("%d.%m.%Y"), "Ciro": [f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") for v in y]})
    loaded = read_table("ciro.csv", df.to_csv(index=False, sep=";").encode("utf-8"))
    assert forecast_gate(loaded, "Tarih", "Ciro")["durum"] != "kapalı"
    cfg = ForecastConfig(time_col="Tarih", value_col="Ciro", models=("ridge",), search_iter=2, cv_folds=3)
    res = run_forecast(cfg, loaded)
    # Değerler ~1000–1300 aralığında olmalı; virgül yanlış okunsaydı NaN ya da çok büyük olurdu
    assert 900 < res.next_value < 1400
