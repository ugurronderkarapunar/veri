import io

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from mlkit.export import to_excel_bytes, to_html_report
from mlkit.insights import auto_insights


def _sales():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-01-01", periods=120, freq="D")
    df = pd.DataFrame({"tarih": dates, "sube": rng.choice(["A", "B", "C"], 120, p=[0.8, 0.1, 0.1]),
                       "tutar": rng.normal(100, 10, 120)})
    df.loc[5, "tutar"] = np.nan
    df.loc[7:21, "tutar"] = 5000.0          # %12 aşırı uç değer
    return df


def test_insights_mention_dominant_category_missing_and_outliers():
    text = " ".join(auto_insights(_sales(), "tutar", dim="sube", date_col="tarih"))
    assert "boş" in text
    assert "uç değer" in text
    assert "'A'" in text
    assert "toplamın yarısından" in text


def test_insights_always_returns_something():
    df = pd.DataFrame({"x": [1.0, 1.0, 1.0, 1.0]})
    assert auto_insights(df, "x")


def test_excel_has_one_sheet_per_table():
    data = to_excel_bytes({"Veri": _sales(), "Özet": pd.DataFrame({"a": [1]})})
    wb = load_workbook(io.BytesIO(data))
    assert wb.sheetnames == ["Veri", "Özet"]


def test_excel_sheet_name_is_truncated():
    data = to_excel_bytes({"x" * 40: pd.DataFrame({"a": [1]})})
    assert len(load_workbook(io.BytesIO(data)).sheetnames[0]) <= 31


def test_html_report_escapes_content():
    html_text = to_html_report("<script>x</script>", {"Toplam": "1.000"}, ["<b>not</b>"],
                               {"Tablo": pd.DataFrame({"a": ["<i>"]})})
    assert "<script>x</script>" not in html_text
    assert "&lt;script&gt;" in html_text
    assert "&lt;b&gt;not&lt;/b&gt;" in html_text


def test_partial_last_month_is_not_compared():
    dates = list(pd.date_range("2025-01-01", "2025-01-31", freq="D")) + \
            list(pd.date_range("2025-02-01", "2025-02-28", freq="D")) + \
            list(pd.date_range("2025-03-01", "2025-03-10", freq="D"))   # mart yarım
    df = pd.DataFrame({"tarih": dates, "tutar": [10.0] * len(dates)})
    text = " ".join(auto_insights(df, "tutar", date_col="tarih"))
    assert "Son ay (2025-03) eksik" in text
    assert "2025-03) öncekine" not in text


def test_interactive_report_is_self_contained_and_escapes_data():
    from mlkit.export import to_interactive_html
    m = pd.DataFrame({"dönem": ["2025-01"], "kategori": ["</script><img>"], "toplam": [1.0], "adet": [1]})
    page = to_interactive_html("Rapor", m, "tutar", "sube", ["</script>x"])
    assert "plotly" in page.lower()
    assert "application/json" in page
    data_part = page.split("id='data'", 1)[1]
    assert "</script><img>" not in data_part  # veri HTML'i kıramaz
    assert page.count("<script") >= 3


def test_dashboard_html_works_without_date_and_escapes_text():
    import pandas as pd

    from mlkit.export import to_dashboard_html

    bd = pd.DataFrame({"sube": ["A</script>", "B"], "değer": [10.0, 5.0], "pay %": [66.7, 33.3]})
    html_text = to_dashboard_html("t <b>", measure="tutar", agg="toplam", kpis={"Toplam": "15"},
                                  insights=["x <i>"],
                                  sections=[{"dim": "sube", "breakdown": bd, "pareto": None}], embed_plotly=False)
    assert "cdn.plot.ly" in html_text
    assert "</script>" not in html_text.split("id='data'")[1].split("</script>")[0]
    assert "&lt;b&gt;" in html_text
    assert "id='trend'" in html_text and "off('trend')" in html_text  # tarih yoksa trend kartı gizlenir
    assert "A<\\/script>" in html_text  # kategori adı veri içinde güvenle kaçışlanmış


def test_dashboard_html_is_light_only_and_has_one_section_per_dimension():
    import pandas as pd

    from mlkit.export import to_dashboard_html

    bd = pd.DataFrame({"x": ["A"], "değer": [1.0], "pay %": [100.0]})
    html_text = to_dashboard_html("t", measure="m", agg="toplam", kpis={}, insights=[],
                                  sections=[{"dim": "bir", "breakdown": bd}, {"dim": "iki", "breakdown": bd}],
                                  embed_plotly=False)
    assert "prefers-color-scheme" not in html_text  # koyu tema zorlaması yok: grafik yazıları okunur kalır
    assert "id='bars0'" in html_text and "id='bars1'" in html_text
    assert "color:'#0f172a'" in html_text  # grafik yazı rengi açık temaya sabit
