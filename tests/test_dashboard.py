import numpy as np
import pandas as pd
import pytest

from mlkit.dashboard import apply_filters, breakdown, kpi, trend


def _sales():
    return pd.DataFrame({
        "tarih": pd.to_datetime(["2025-01-05", "2025-01-20", "2025-02-03", "2025-02-18", "2025-03-07"]),
        "sube": ["A", "B", "A", "A", "C"],
        "tutar": [100.0, 50.0, 200.0, np.nan, 25.0],
    })


def test_kpi_sum_mean_count_ignore_missing():
    df = _sales()
    assert kpi(df, "tutar", "toplam") == 375.0
    assert kpi(df, "tutar", "ortalama") == pytest.approx(93.75)
    assert kpi(df, "tutar", "adet") == 4.0


def test_kpi_rejects_unknown_aggregation():
    with pytest.raises(ValueError):
        kpi(_sales(), "tutar", "karesel")


def test_monthly_trend_groups_by_month():
    t = trend(_sales(), "tarih", "tutar", period="ay")
    assert list(t["değer"]) == [150.0, 200.0, 25.0]
    assert t["dönem"].dt.month.tolist() == [1, 2, 3]


def test_breakdown_sorted_with_shares():
    b = breakdown(_sales(), "sube", "tutar")
    assert b.iloc[0]["sube"] == "A"
    assert b["pay %"].sum() == pytest.approx(100.0, abs=0.5)


def test_filters_by_list_and_range():
    df = _sales()
    f1 = apply_filters(df, {"sube": ["A"]})
    assert set(f1["sube"]) == {"A"}
    f2 = apply_filters(df, {"tutar": (50.0, 200.0)})
    assert f2["tutar"].between(50, 200).all()
    assert len(apply_filters(df, {"sube": []})) == len(df)
