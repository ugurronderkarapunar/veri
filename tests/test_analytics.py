import numpy as np
import pandas as pd
import pytest

from mlkit.dashboard import distribution_stats, kpi_formulas, pareto, pivot, yoy_table
from mlkit.quality import quality_score
from mlkit.standardize import StandardRules, standardize, standardize_full


def _two_years():
    dates = pd.date_range("2024-01-01", "2025-06-30", freq="D")
    return pd.DataFrame({"t": dates, "v": np.where(dates.year == 2025, 2.0, 1.0)})


def test_yoy_compares_same_month_previous_year():
    table = yoy_table(_two_years(), "t", "v", agg="ortalama")
    row = table[table["ay"] == "2025-03"].iloc[0]
    assert row["bu yıl"] == pytest.approx(2.0)
    assert row["geçen yıl"] == pytest.approx(1.0)
    assert row["fark %"] == pytest.approx(100.0)
    assert pd.isna(table[table["ay"] == "2024-03"]["fark %"].iloc[0])


def test_pareto_counts_categories_needed_for_80_percent():
    df = pd.DataFrame({"k": ["A"] * 5 + ["B"] * 4 + ["C"] * 1, "v": [10.0] * 5 + [10.0] * 4 + [10.0]})
    df.loc[df["k"] == "A", "v"] = 10.0   # A %50, B %40, C %10
    table, needed = pareto(df, "k", "v")
    assert table.iloc[0]["k"] == "A"
    assert table["kümülatif %"].iloc[-1] == pytest.approx(100.0)
    assert needed == 2


def test_pivot_with_margins():
    df = pd.DataFrame({"sube": ["A", "A", "B"], "urun": ["x", "y", "x"], "tutar": [1.0, 2.0, 4.0]})
    p = pivot(df, "sube", "urun", "tutar")
    assert "Genel toplam" in set(p["sube"])
    total = p[p["sube"] == "Genel toplam"]
    assert total[["x", "y"]].iloc[0].tolist() == [5.0, 2.0]


def test_distribution_stats_ignore_blanks():
    s = pd.Series([1.0, 2.0, 3.0, None, 4.0])
    d = distribution_stats(s)
    assert d["n"] == 4 and d["medyan"] == pytest.approx(2.5)
    assert distribution_stats(pd.Series([None])) == {"n": 0}


def test_kpi_formula_is_ratio_of_sums():
    df = pd.DataFrame({"tutar_tl": [100.0, 300.0], "adet": [2.0, 2.0]})
    out = kpi_formulas(df, {"sepet": "tutar_tl / adet", "bolen_sifir": "tutar_tl / (adet - adet)"})
    assert out["sepet"] == (100.0, "")
    assert out["bolen_sifir"][0] is None and out["bolen_sifir"][1]


def test_kpi_formula_syntax_error_is_reported():
    out = kpi_formulas(pd.DataFrame({"a": [1.0]}), {"bozuk": "a * ("})
    assert out["bozuk"][0] is None and out["bozuk"][1]


def test_quality_score_penalises_missing_and_dropped():
    clean = pd.DataFrame({"a": [1.0, np.nan, 3.0, np.nan], "b": [1.0, 2.0, 3.0, 4.0]})
    score, reasons = quality_score(clean, total_raw=10, dropped=2, unparsed=1)
    assert score < 100 and any("Boş" in r for r in reasons) and any("silindi" in r for r in reasons)
    perfect, none = quality_score(pd.DataFrame({"a": [1.0, 2.0, 3.0]}), total_raw=3, dropped=0, unparsed=0)
    assert perfect == 100 and none == []


def test_mask_replaces_values_consistently_and_is_logged():
    df = pd.DataFrame({"tc": ["123", "123", "456"], "v": [1, 2, 3]})
    clean, log, stats = standardize_full(df, StandardRules(mask=("tc",)))
    assert clean["tc"].iloc[0] == clean["tc"].iloc[1] != clean["tc"].iloc[2]
    assert "123" not in clean["tc"].astype(str).tolist()
    assert stats["masked"] == 1 and any("KVKK" in line for line in log)


def test_rules_reject_unknown_fields_and_wrong_types():
    with pytest.raises(ValueError, match="Bilinmeyen"):
        StandardRules.from_json('{"olmayan": 1}')
    with pytest.raises(ValueError, match="liste"):
        StandardRules.from_json('{"numeric": "tutar"}')
    with pytest.raises(ValueError, match="JSON"):
        StandardRules.from_json("{bozuk")


def test_descriptions_survive_json_roundtrip():
    r = StandardRules(descriptions={"tutar_tl": "Fatura tutarı (KDV dahil)"}, mask=("tc",))
    again = StandardRules.from_json(r.to_json())
    assert again.descriptions == r.descriptions and again.mask == ("tc",)


def test_standardize_wrapper_matches_full_version():
    df = pd.DataFrame({"A b": [1.0, 2.0]})
    clean, log = standardize(df, StandardRules())
    full, log2, _ = standardize_full(df, StandardRules())
    pd.testing.assert_frame_equal(clean, full)
    assert log == log2
