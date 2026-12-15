"""Arayüz için saf yardımcılar: biçimlendirme, metin ayrıştırma ve grafik düzeni. Streamlit içermez."""
from __future__ import annotations

import plotly.graph_objects as go

UPLOAD_TYPES = ["csv", "xlsx", "xlsm", "xls"]
NONE = "(yok)"
PALETTE = ["#2563eb", "#7c3aed", "#0891b2", "#db2777", "#d97706", "#059669", "#64748b"]
MEASURE_HINTS = ("tutar", "ciro", "satis", "satış", "gelir", "toplam", "miktar", "fiyat")
EXCL_LABELS = {"eşittir": "eq", "eşit değil": "neq", "içerir": "contains", "içermez": "not_contains"}
EXCL_NAMES = {v: k for k, v in EXCL_LABELS.items()}
CHART_TEXT_LIGHT, CHART_TEXT_DARK = "#0f172a", "#e5e7eb"


def fmt(v: float | None) -> str:
    """Türkçe biçim: 1.234,50. Eksik değer için '—'."""
    if v is None or v != v:
        return "—"
    return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int(v: float) -> str:
    return f"{int(v):,}".replace(",", ".")


def parse_computed(text: str) -> dict[str, str]:
    """Her satır 'ad = ifade'. Boş ya da eşittir içermeyen satırlar atlanır."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            name, expr = line.split("=", 1)
            if name.strip() and expr.strip():
                out[name.strip()] = expr.strip()
    return out


def parse_targets(text: str) -> dict[str, float]:
    """Her satır 'kategori = hedef'. Türkçe sayı biçimi (150.000,50) kabul edilir; okunamayan satır atlanır."""
    from mlkit.parsing import parse_number

    out: dict[str, float] = {}
    for line in text.splitlines():
        if "=" in line:
            name, value = line.split("=", 1)
            num = parse_number(value.strip())
            if name.strip() and num == num:
                out[name.strip()] = float(num)
    return out


def parse_exclusions(text: str) -> list[dict[str, str]]:
    """Her satır 'kolon | işlem | değer'. İşlem: eşittir, eşit değil, içerir, içermez."""
    rules = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 3 and parts[0] and parts[2] and parts[1] in EXCL_LABELS:
            rules.append({"column": parts[0], "op": EXCL_LABELS[parts[1]], "value": parts[2]})
    return rules


def exclusions_text(rules: list[dict[str, str]]) -> str:
    return "\n".join(f"{r['column']} | {EXCL_NAMES.get(r['op'], r['op'])} | {r['value']}" for r in rules)


def chart_layout(fig: go.Figure, height: int, title: str | None = None, dark: bool = False) -> go.Figure:
    """Tüm grafikler için tek düzen. Koyu temada metin ve zemin açık renge döner."""
    text = CHART_TEXT_DARK if dark else CHART_TEXT_LIGHT
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white", height=height,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=50 if title else 20, b=30),
        font=dict(family="Inter, system-ui, Segoe UI, sans-serif", color=text),
        title=dict(text=title, font=dict(size=15, color=text)) if title else None,
        hoverlabel=dict(bgcolor="#1f2937" if dark else "#ffffff", font=dict(size=13, color=text)),
        legend=dict(orientation="h", y=1.12, font=dict(color=text)))
    return fig
