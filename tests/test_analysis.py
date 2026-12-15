import json

import numpy as np
import pandas as pd
import pytest

from mlkit.analysis import (
    compare_periods,
    drill_detail,
    drop_partial_last,
    executive_summary,
    last_period_partial,
    target_table,
    validation_findings,
)
from mlkit.dashboard import breakdown, breakdown_grouped, pareto
from mlkit.standardize import StandardRules, standardize_full
from mlkit.template import template_from_json, template_to_json


def test_breakdown_share_only_for_additive_measures():
    d = pd.DataFrame({"k": ["A", "A", "B"], "v": [10.0, 20.0, 30.0]})
    assert breakdown(d, "k", "v", agg="toplam")["pay %"].notna().all()
    assert breakdown(d, "k", "v", agg="ortalama")["pay %"].isna().all()
    pt, needed = pareto(d, "k", "v", agg="ortalama")
    assert needed == 0 and pt["kümülatif %"].isna().all()


def test_grouped_other_value_is_recomputed_for_mean():
    d = pd.DataFrame({"k": list("ABCDE"), "v": [100.0, 1.0, 2.0, 3.0, 4.0]})
    g = breakdown_grouped(d, "k", "v", agg="ortalama", top=1)
    other = g.iloc[-1]
    assert other["değer"] == pytest.approx(np.mean([1, 2, 3, 4]))  # toplamı değil, ortalaması


def test_compare_marks_new_lost_and_zero_base():
    a = pd.DataFrame({"k": ["A", "A", "B"], "v": [10.0, 20.0, 5.0]})
    b = pd.DataFrame({"k": ["A", "C"], "v": [15.0, 7.0]})
    t = compare_periods(a, b, "k", "v").set_index("k")
    assert t.loc["B", "durum"] == "kayboldu" and t.loc["B", "şimdiki"] == 0
    assert t.loc["C", "durum"] == "yeni" and pd.isna(t.loc["C", "değişim %"])
    assert t.loc["A", "değişim %"] == pytest.approx(-50.0)


def test_target_table_only_computes_percent_with_positive_target():
    d = pd.DataFrame({"k": ["A", "B"], "v": [15.0, 5.0]})
    t = target_table(d, "k", "v", "toplam", {"A": 30.0, "Z": 0.0}).set_index("k")
    assert t.loc["A", "gerçekleşme %"] == pytest.approx(50.0)
    assert pd.isna(t.loc["B", "hedef"]) and pd.isna(t.loc["B", "gerçekleşme %"])
    assert pd.isna(t.loc["Z", "gerçekleşme %"])  # hedef 0: yüzde hesaplanmaz


def test_partial_last_month_detected_and_dropped():
    d = pd.DataFrame({"t": pd.to_datetime(["2026-10-05", "2026-10-20", "2026-11-18"]), "v": [1, 2, 3]})
    assert last_period_partial(d, "t", "ay")
    trend = pd.DataFrame({"dönem": pd.to_datetime(["2026-10-01", "2026-11-01"]), "değer": [3, 3]})
    assert len(drop_partial_last(trend, d, "t", "ay")) == 1
    full = pd.DataFrame({"t": pd.to_datetime(["2026-10-05", "2026-10-31"])})
    assert not last_period_partial(full, "t", "ay")


def test_validation_flags_negative_amounts_and_empty_columns():
    d = pd.DataFrame({"tutar": [1.0, -5.0, 3.0], "not": [None, None, None]})
    msgs = [m for _, m in validation_findings(d, ["tutar"])]
    assert any("negatif" in m for m in msgs)
    assert any("boş" in m for m in msgs)


def test_summary_mentions_partial_and_non_additive():
    text = executive_summary("tutar", "ortalama", 12.0, lambda v: f"{v:.0f}", None, ("A", 60.0), True, "sube")
    assert "eksik" in text
    assert "pay hesaplanmadı" in text and "%60" not in text  # ortalamada 'en büyük pay' iddiası yapılmaz
    text2 = executive_summary("tutar", "toplam", 1.0, lambda v: str(v), (1, 2, -50.0), ("A", 60.0), False, "sube")
    assert "azaldı" in text2 and "%60" in text2


def test_exclusion_rule_removes_rows_and_logs_count():
    d = pd.DataFrame({"durum": ["Raporlu", "Yıllık", "raporlu "], "gun": [1, 2, 3]})
    rules = StandardRules(exclude=[{"column": "durum", "op": "eq", "value": "raporlu"}])
    clean, log, stats = standardize_full(d, rules)
    assert clean["durum"].tolist() == ["Yıllık"]
    assert stats["excluded"] == 2
    assert any("2 satır çıkarıldı" in line for line in log)


def test_exclusion_rule_validation():
    with pytest.raises(ValueError):
        StandardRules.from_json(json.dumps({"exclude": [{"column": "a", "op": "bozuk", "value": "x"}]}))
    with pytest.raises(ValueError):
        StandardRules.from_json(json.dumps({"exclude": [{"column": "a"}]}))


def test_template_roundtrip_with_dashboard_config():
    rules = StandardRules(exclude=[{"column": "a", "op": "contains", "value": "x"}])
    dash = {"measure": "tutar", "dims": ["sube"], "top_n": 5}
    r2, d2 = template_from_json(template_to_json(rules, dash))
    assert r2.exclude == rules.exclude and d2["dims"] == ["sube"]
    r3, d3 = template_from_json(rules.to_json())  # düz kural dosyası da kabul edilir
    assert d3 is None and r3.exclude == rules.exclude


def test_drill_detail_breaks_first_dim_by_second():
    d = pd.DataFrame({"sube": ["A", "A", "B"], "urun": ["x", "y", "x"], "v": [1.0, 2.0, 4.0]})
    det = drill_detail(d, ["sube", "urun"], "v")
    assert det["sube"]["sub"] == "urun"
    a_rows = {r["urun"]: r["değer"] for r in det["sube"]["rows"]["A"]}
    assert a_rows == {"y": 2.0, "x": 1.0}


def test_exclusion_accepts_original_column_name():
    d = pd.DataFrame({"Şube Adı": ["Ankara", "İzmir"], "Adet": [1, 2]})
    rules = StandardRules(exclude=[{"column": "Şube Adı", "op": "eq", "value": "Ankara"}])
    clean, log, stats = standardize_full(d, rules)
    assert stats["excluded"] == 1 and clean["sube_adi"].tolist() == ["İzmir"]


def test_thin_categories_counts_only_small_groups():
    from mlkit.analysis import MIN_RECORDS, thin_categories

    d = pd.DataFrame({"şube": ["A"] * 6 + ["B"] * 2 + [None]})
    assert thin_categories(d, "şube") == ["B"]
    assert thin_categories(d, "şube", min_n=MIN_RECORDS + 10) == ["A", "B"]
    assert thin_categories(d.iloc[0:0], "şube") == []


def test_applied_notes_describe_each_rule_and_stay_silent_when_nothing_applies():
    from mlkit.analysis import applied_notes

    assert applied_notes() == []
    notes = applied_notes(excluded=3, filters={"şube": ["A"]}, partial=True, additive=False, agg="ortalama",
                          compare_name="ekim.xlsx", targets=2, thin=["B"])
    text = " | ".join(notes)
    for fragment in ("3 satırı", "şube (1 değer)", "Son dönem eksik", "ekim.xlsx", "2 kategori için hedef",
                     "toplanamaz", "B"):
        assert fragment in text
