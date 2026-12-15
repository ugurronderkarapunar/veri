"""Arayüzün saf yardımcıları: biçimlendirme, metin ayrıştırma ve grafik düzeni (Streamlit gerekmez)."""
import plotly.graph_objects as go

from mlkit.ui.helpers import (
    chart_layout,
    exclusions_text,
    fmt,
    fmt_int,
    parse_computed,
    parse_exclusions,
    parse_targets,
)


def test_fmt_turkish_and_missing():
    assert fmt(1234.5) == "1.234,50"
    assert fmt(None) == "—"
    assert fmt(float("nan")) == "—"
    assert fmt_int(12345) == "12.345"


def test_parse_targets_accepts_turkish_numbers_and_skips_bad_lines():
    out = parse_targets("Kadıköy = 150.000,50\nBeşiktaş = 1000\nbozuk satır\n = 5\nÜsküdar = abc")
    assert out == {"Kadıköy": 150000.5, "Beşiktaş": 1000.0}


def test_parse_computed_ignores_blank_and_invalid_lines():
    assert parse_computed("a = b * 2\n\n= 3\nc =\nd = e") == {"a": "b * 2", "d": "e"}


def test_exclusions_roundtrip_with_turkish_operators():
    text = "Devam durumu | içerir | Raporlu\nŞube | eşit değil | Ankara\nkötü satır"
    rules = parse_exclusions(text)
    assert rules == [
        {"column": "Devam durumu", "op": "contains", "value": "Raporlu"},
        {"column": "Şube", "op": "neq", "value": "Ankara"},
    ]
    assert parse_exclusions(exclusions_text(rules)) == rules


def test_exclusion_rejects_unknown_operator():
    assert parse_exclusions("Şube | büyüktür | 5") == []


def test_chart_layout_switches_text_color_for_dark_theme():
    light = chart_layout(go.Figure(), 300, "t", dark=False)
    dark = chart_layout(go.Figure(), 300, "t", dark=True)
    assert light.layout.font.color == "#0f172a"
    assert dark.layout.font.color == "#e5e7eb"
    assert light.layout.template.layout.paper_bgcolor is not None
