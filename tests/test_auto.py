import numpy as np
import pandas as pd
import pytest

from mlkit import run
from mlkit.auto import auto_plan, detect_task


def _base(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({
        "gelir": x * 100 + 500,
        "yas": rng.integers(18, 70, n),
        "sabit": 1,
        "musteri_no": [f"M{i}" for i in range(n)],
        "email": [f"kisi{i}@ornek.com" for i in range(n)],
        "kredi_riski": (x + rng.normal(scale=0.8, size=n) > 0).astype(int),
    })


def test_detect_task():
    assert detect_task(pd.Series([0, 1, 1, 0])) == "binary"
    assert detect_task(pd.Series(["a", "b", "c"])) == "multiclass"
    assert detect_task(pd.Series([1, 2, 3, 1, 2])) == "multiclass"
    assert detect_task(pd.Series(np.linspace(0, 1, 50))) == "regression"


def test_plan_drops_constant_id_pii_and_explains():
    plan = auto_plan(_base(), "kredi_riski")
    assert plan.task == "binary"
    assert plan.dropped["sabit"].startswith("sabit")
    assert "kimlik" in plan.dropped["musteri_no"]
    assert plan.dropped["email"].startswith("KVKK")
    assert "gelir" not in plan.dropped and "yas" not in plan.dropped
    topics = [t for t, _ in plan.decisions]
    assert {"görev", "bölme", "ölçüt", "karar kuralı", "olasılık düzeltme"} <= set(topics)


def test_leak_column_is_detected_and_dropped():
    df = _base()
    df["sizinti"] = df["kredi_riski"] * 10 + 0.001 * np.arange(len(df))
    plan = auto_plan(df, "kredi_riski")
    assert "sizinti" in plan.dropped and "sızıntı" in plan.dropped["sizinti"]


def test_time_and_group_detection():
    df = _base()
    df["islem_tarihi"] = pd.date_range("2023-01-01", periods=len(df), freq="D").astype(str)
    assert auto_plan(df, "kredi_riski").config.time_col == "islem_tarihi"
    df2 = _base()
    df2["musteri_kodu"] = np.repeat([f"K{i}" for i in range(60)], 5)
    plan2 = auto_plan(df2, "kredi_riski")
    assert plan2.config.group_col == "musteri_kodu"


def test_capacity_overrides_costs_in_decisions():
    plan = auto_plan(_base(), "kredi_riski", capacity=0.1, fn_cost=10, fp_cost=1)
    assert plan.config.capacity == 0.1
    assert any("Kapasite kuralı" in text for _, text in plan.decisions)


def test_auto_plan_runs_end_to_end():
    df = _base(n=260)
    plan = auto_plan(df, "kredi_riski", budget="hızlı", capacity=0.2)
    res = run(plan.config, df)
    assert res.capacity is not None
    assert res.config.capacity == 0.2


def test_regression_plan():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "teslim_suresi": np.exp(x * 0.3 + 2)})
    plan = auto_plan(df, "teslim_suresi", budget="hızlı")
    assert plan.task == "regression"
    assert plan.config.log_target is True


def test_too_small_data_rejected():
    with pytest.raises(ValueError):
        auto_plan(pd.DataFrame({"x": range(10), "y": [0, 1] * 5}), "y")
