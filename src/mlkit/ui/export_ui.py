"""4. sekme: içgörü ve dışa aktarma (Excel, HTML dashboard, şablon, kurallar)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from mlkit.analysis import drill_detail
from mlkit.dashboard import breakdown, breakdown_grouped, is_additive, kpi, pareto, yoy_table
from mlkit.export import to_dashboard_html, to_excel_bytes
from mlkit.insights import auto_insights
from mlkit.standardize import StandardRules
from mlkit.template import template_to_json

from .helpers import fmt, fmt_int


def section_insights(state: dict | None) -> None:
    st.header("4. İçgörüler")
    if state is None:
        st.info("İçgörü için bir ölçü seçin.")
        return
    first = state["dims"][0] if state["dims"] else None
    st.markdown(f"**Özet:** {state['summary']}")
    for line in auto_insights(state["data"], state["measure"], dim=first, date_col=state["date"], agg=state["agg"]):
        st.markdown(f"- {line}")


def _tables(clean: pd.DataFrame, state: dict, log: list[str], rules: StandardRules) -> dict[str, pd.DataFrame]:
    data, measure, agg, dims, dcol = state["data"], state["measure"], state["agg"], state["dims"], state["date"]
    tables: dict[str, pd.DataFrame] = {"Temiz veri": clean}
    for d in dims:
        tables[f"Kırılım-{d}"[:31]] = breakdown(data, d, measure, agg=agg, top=1000)
        if is_additive(agg):
            tables[f"Pareto-{d}"[:31]] = pareto(data, d, measure, agg=agg)[0]
    if dcol:
        yoy_df = yoy_table(data, dcol, measure, agg=agg)
        if len(yoy_df):
            tables["Yıllık karşılaştırma"] = yoy_df
    if state["compare"] is not None:
        tables["Dönem karşılaştırma"] = state["compare"]["table"]
    if state["targets_df"] is not None:
        tables["Hedef"] = state["targets_df"]
    tables["Özet"] = pd.DataFrame({"gösterge": ["Toplam", "Ortalama", "Dolu kayıt", "Medyan"],
                                   "değer": [kpi(data, measure, a) for a in ("toplam", "ortalama", "adet", "medyan")]})
    if state["kpi_results"]:
        tables["KPI formülleri"] = pd.DataFrame({"ad": list(state["kpi_results"]),
                                                 "değer": [v for v, _ in state["kpi_results"].values()]})
    if rules.descriptions:
        tables["Veri sözlüğü"] = pd.DataFrame({"kolon": list(rules.descriptions),
                                               "açıklama": list(rules.descriptions.values())})
    tables["Uyarılar"] = pd.DataFrame({"uyarı": state["notes"] or ["Uyarı yok."]})
    tables["Standartlaştırma günlüğü"] = pd.DataFrame({"işlem": log or ["Değişiklik yapılmadı."]})
    return tables


def _histogram(data: pd.DataFrame, measure: str) -> pd.DataFrame | None:
    vals = pd.to_numeric(data[measure], errors="coerce").dropna()
    if not len(vals):
        return None
    counts, edges = np.histogram(vals, bins=min(30, max(5, len(vals) // 20)))
    return pd.DataFrame({"aralık": [f"{fmt(a)}–{fmt(b)}" for a, b in zip(edges[:-1], edges[1:], strict=False)],
                         "adet": counts})


def section_export(clean: pd.DataFrame, state: dict | None, log: list[str], rules: StandardRules, stats: dict) -> None:
    st.header("5. Dışa aktarma")
    if state is None:
        st.info("Dışa aktarmak için dashboard'da bir ölçü seçin.")
        return
    data, measure, agg, dims, dcol = state["data"], state["measure"], state["agg"], state["dims"], state["date"]
    insights = auto_insights(data, measure, dim=dims[0] if dims else None, date_col=dcol, agg=agg)
    drill = drill_detail(data, dims, measure, agg=agg) if len(dims) > 1 else {}
    sections = []
    for d in dims:
        pt = pareto(data, d, measure, agg=agg)[0] if is_additive(agg) else None
        sections.append({"dim": d, "breakdown": breakdown_grouped(data, d, measure, agg=agg, top=10),
                         "pareto": pt, "drill": drill.get(d)})
    yoy_df = yoy_table(data, dcol, measure, agg=agg) if dcol else None
    compare = state["compare"]
    targets = ({"dim": dims[0], "table": state["targets_df"]}
               if dims and state["targets_df"] is not None else None)
    embed = st.checkbox("Plotly'yi rapora göm (çevrimdışı, ~5 MB)", value=True, key="embed_plotly",
                        help="Kapalıysa rapor küçük olur ama açılırken internet gerekir.")
    report = to_dashboard_html(
        f"{measure} dashboard", measure=measure, agg=agg, insights=insights,
        summary=state["summary"], notes=state["notes"],
        kpis={"Toplam": fmt(kpi(data, measure, "toplam")), "Ortalama": fmt(kpi(data, measure, "ortalama")),
              "Dolu kayıt": fmt_int(kpi(data, measure, "adet")), "Medyan": fmt(kpi(data, measure, "medyan")),
              **{k: fmt(v) for k, (v, _) in state["kpi_results"].items() if v is not None}},
        trend=state["trend"], partial_last=state["partial"], yoy=yoy_df, histogram=_histogram(data, measure),
        sections=sections,
        compare=({"dim": compare["dim"], "prev_label": compare["prev_label"], "cur_label": compare["cur_label"],
                  "table": compare["table"]} if compare is not None else None),
        targets=targets, embed_plotly=embed)

    tables = _tables(clean, state, log, rules)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Excel indir (.xlsx)", to_excel_bytes(tables), file_name="analiz.xlsx", key="dl_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("Dashboard (HTML)", report.encode("utf-8"), file_name="dashboard.html", key="dl_html",
                       mime="text/html", help="Grafikli, tek dosya. Ham veri içermez; yazdırılabilir.")
    c3.download_button("Şablon indir (kurallar + dashboard)", template_to_json(rules, state["config"]).encode("utf-8"),
                       file_name="sablon.json", key="dl_tpl", mime="application/json",
                       help="Sonraki aylık veriye tek adımda uygulanır.")
    c4.download_button("Standart kuralları indir", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       key="dl_rules", mime="application/json")
    if len(dims) < 2:
        st.caption("Çubuğa tıklayınca alt kırılım açılması için dashboard'da iki kırılım seçin.")
