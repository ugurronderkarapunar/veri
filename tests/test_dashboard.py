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


from mlkit.dashboard import breakdown_grouped, change_last, filter_dates, monthly_table  # noqa: E402


def test_grouped_breakdown_keeps_total_and_adds_other():
    df = pd.DataFrame({"sube": list("ABCDEFG") * 3, "tutar": np.arange(21, dtype=float)})
    b = breakdown_grouped(df, "sube", "tutar", top=3)
    assert len(b) == 4 and str(b.iloc[-1]["sube"]).startswith("Diğer")
    assert b["değer"].sum() == pytest.approx(df["tutar"].sum())


def test_change_last_returns_none_without_two_points():
    assert change_last(pd.DataFrame({"dönem": [1], "değer": [5.0]})) is None
    last, prev, pct = change_last(pd.DataFrame({"dönem": [1, 2], "değer": [100.0, 150.0]}))
    assert pct == pytest.approx(50.0)


def test_filter_dates_inclusive_end_day():
    df = pd.DataFrame({"t": pd.to_datetime(["2025-01-01 10:00:00", "2025-01-31 23:00:00", "2025-02-01 00:00:00"]), "v": [1, 2, 3]})
    out = filter_dates(df, "t", pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-01-31").date())
    assert list(out["v"]) == [1, 2]


def test_monthly_table_per_category_totals():
    df = pd.DataFrame({"t": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-02-01"]),
                       "k": ["A", "A", "B"], "v": [10.0, 5.0, 7.0]})
    m = monthly_table(df, "t", "v", "k")
    row = m[(m["dönem"] == "2025-01") & (m["kategori"] == "A")].iloc[0]
    assert row["toplam"] == 15.0 and row["adet"] == 2


def test_with_count_measure_added_only_when_no_numeric_column():
    import pandas as pd

    from mlkit.dashboard import COUNT_MEASURE, with_count_measure

    text_only = pd.DataFrame({"birim": ["A", "A", "B"]})
    out, added = with_count_measure(text_only)
    assert added and out[COUNT_MEASURE].tolist() == [1, 1, 1]
    with_num = pd.DataFrame({"tutar": [5.0, 6.0]})
    out2, added2 = with_count_measure(with_num)
    assert not added2 and COUNT_MEASURE not in out2.columns


def test_dashboard_config_roundtrip_with_multiple_dims():
    import pytest

    from mlkit.dashboard import dashboard_config_from_json, dashboard_config_to_json

    cfg = {"measure": "tutar", "agg": "toplam", "date_col": "tarih", "period": "ay", "dims": ["sube", "urun"],
           "filter_cols": [], "top_n": 10, "formulas": {"x": "a/b"}}
    assert dashboard_config_from_json(dashboard_config_to_json(cfg))["dims"] == ["sube", "urun"]
    with pytest.raises(ValueError):
        dashboard_config_from_json('{"dims": "sube"}')
    with pytest.raises(ValueError):
        dashboard_config_from_json('{"bilinmeyen": 1}')


def test_with_count_measure_ignores_all_empty_numeric_column():
    import numpy as np
    import pandas as pd

    from mlkit.dashboard import COUNT_MEASURE, with_count_measure

    df = pd.DataFrame({"birim": ["A", "B"], "bos_sayi": [np.nan, np.nan]})
    out, added = with_count_measure(df)
    assert added and COUNT_MEASURE in out.columns
