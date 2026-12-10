import numpy as np
import pandas as pd

from mlkit.health import check_health


def test_detects_leakage(df):
    leak = df.copy()
    leak["sizinti"] = leak["Gecikti"] + np.random.default_rng(0).normal(scale=0.01, size=len(df))
    titles = [f.title for f in check_health(leak, "Gecikti")]
    assert any("sizinti" in t for t in titles)


def test_missing_target_is_critical(df):
    findings = check_health(df, "yok")
    assert findings[0].level == "KRİTİK"


def test_one_class_is_critical(df):
    one = df.assign(Gecikti=0)
    assert any(f.level == "KRİTİK" for f in check_health(one, "Gecikti"))
