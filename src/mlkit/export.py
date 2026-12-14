"""Dışa aktarma: Excel (çoklu sayfa) ve bağımsız HTML rapor."""
from __future__ import annotations

import html
import io

import pandas as pd


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Her tablo ayrı bir sayfaya yazılır. Excel sayfa adı en çok 31 karakter olabilir."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=str(name)[:31], index=False)
    return buf.getvalue()


def to_html_report(title: str, kpis: dict[str, str], insights: list[str], tables: dict[str, pd.DataFrame]) -> str:
    """Tek dosyalık, internet bağlantısı gerektirmeyen rapor. Tüm metinler kaçışlanır."""
    e = html.escape
    parts = [f"<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>{e(title)}</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#0f172a}"
             "table{border-collapse:collapse;margin:.5rem 0 1.5rem}td,th{border:1px solid #e2e8f0;padding:.35rem .6rem}"
             "th{background:#f1f5f9;text-align:left}.kpi{display:inline-block;margin:.4rem 1rem .4rem 0;"
             "padding:.6rem 1rem;border:1px solid #e2e8f0;border-radius:12px}</style></head><body>",
             f"<h1>{e(title)}</h1>", "<div>"]
    for k, v in kpis.items():
        parts.append(f"<span class='kpi'><small>{e(k)}</small><br><b>{e(v)}</b></span>")
    parts.append("</div><h2>İçgörüler</h2><ul>")
    parts.extend(f"<li>{e(i)}</li>" for i in insights)
    parts.append("</ul>")
    for name, table in tables.items():
        parts.append(f"<h2>{e(name)}</h2>{table.to_html(index=False, escape=True)}")
    parts.append("</body></html>")
    return "".join(parts)
