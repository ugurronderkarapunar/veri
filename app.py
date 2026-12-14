"""mlkit — veri analistliği paneli. Çalıştırma (proje kökünden):  streamlit run app.py

Sekmeler: 1 Veri ve standartlaştırma → 2 Kalite → 3 Dashboard → 4 İçgörü ve dışa aktarma.
Veri yalnızca kendi oturumunda tutulur."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlkit.dashboard import (
    AGGS,
    PERIODS,
    apply_filters,
    breakdown,
    breakdown_grouped,
    change_last,
    dashboard_config_from_json,
    dashboard_config_to_json,
    distribution_stats,
    filter_dates,
    kpi,
    kpi_formulas,
    pareto,
    pivot,
    trend,
    with_count_measure,
    yoy_table,
)
from mlkit.export import to_dashboard_html, to_excel_bytes
from mlkit.guide import GLOSSARY
from mlkit.insights import auto_insights
from mlkit.loading import TableLoadError, is_excel, list_sheets, read_table
from mlkit.privacy import pii_findings
from mlkit.profile import profile
from mlkit.quality import quality_score
from mlkit.sample import make_sales_sample
from mlkit.standardize import StandardRules, normalize_name, propose_rules, standardize_full

APP_CSS = """
<style>
:root { --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --brand:#2563eb; --brand2:#7c3aed; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.015em; color: var(--ink); }
h2, h3 { margin-top: 1.4rem; }
.hero { background: linear-gradient(135deg, #eef2ff 0%, #f5f3ff 45%, #ecfeff 100%);
        border: 1px solid #e0e7ff; border-radius: 24px; padding: 1.8rem 2rem; margin-bottom: 1.2rem; }
.hero .kicker { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: var(--brand); font-weight: 600; }
.hero .title { font-size: 2.3rem; font-weight: 750; color: var(--ink); line-height: 1.15; margin: .25rem 0 .4rem 0; }
.hero .lead { color: var(--muted); font-size: 1.02rem; max-width: 640px; }
.hero .chips { margin-top: .9rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.hero .chip { background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: .25rem .75rem;
              font-size: .82rem; color: var(--ink); }
.pct-card { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 1.2rem 1.4rem;
            box-shadow: 0 1px 2px rgba(15,23,42,.04); text-align: center; }
.pct-card .num { font-size: 2.8rem; font-weight: 750; background: linear-gradient(90deg,var(--brand),var(--brand2));
                 -webkit-background-clip: text; background-clip: text; color: transparent; }
.pct-card .cap { color: var(--muted); font-size: .9rem; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 18px;
                              padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
div[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .85rem; }
div[data-testid="stMetricValue"] { color: var(--ink); }
div[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 16px !important; background: #fff; }
div[data-testid="stAlert"] { border-radius: 14px; }
div[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.2rem; background: #fcfdff; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 999px; padding: .45rem 1.3rem; font-weight: 600; border: 1px solid var(--line); }
.stFormSubmitButton > button[kind="primary"], .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, var(--brand), var(--brand2)); border: none; color: #fff; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #f8fafc 0%, #f1f5ff 100%); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] h2 { font-size: 1.05rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--line); }
hr { border-color: var(--line); }
</style>
"""
APP_CSS += """
<style>
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; font-size: 0.95rem; }
div[data-testid="stTabs"] div[role="tablist"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
.score { font-size: 2.6rem; font-weight: 750; line-height: 1; }
.score-good { color: #059669; } .score-mid { color: #d97706; } .score-bad { color: #dc2626; }
</style>
"""

UPLOAD_TYPES = ["csv", "xlsx", "xlsm", "xls"]
NONE = "(yok)"
PALETTE = ["#2563eb", "#7c3aed", "#0891b2", "#db2777", "#d97706", "#059669", "#64748b"]
MEASURE_HINTS = ("tutar", "ciro", "satis", "satış", "gelir", "toplam", "miktar", "fiyat")


def fmt(v: float) -> str:
    """Türkçe biçim: 1.234,50"""
    if v != v:  # NaN
        return "—"
    return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_int(v: float) -> str:
    return f"{int(v):,}".replace(",", ".")


def parse_computed(text: str) -> dict:
    """Her satır 'ad = ifade' biçiminde. Boş satırlar atlanır."""
    out = {}
    for line in text.splitlines():
        if "=" in line:
            name, expr = line.split("=", 1)
            if name.strip() and expr.strip():
                out[name.strip()] = expr.strip()
    return out


def style_fig(fig, height: int, title: str | None = None):
    """Tüm grafiklerde aynı, sade ve açık tema."""
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=20, t=50 if title else 20, b=30),
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color="#0f172a"),
                      title=dict(text=title, font=dict(size=15)) if title else None,
                      hoverlabel=dict(bgcolor="#ffffff", font_size=13), legend=dict(orientation="h", y=1.12))
    return fig


def _select(label: str, options: list, key: str, default_index: int = 0, **kw):
    """Seçim kutusu. Oturumda değer varsa (kayıtlı ayar yüklendiyse) onu kullanır; index verilmez (uyarı olmasın)."""
    if key in st.session_state and st.session_state[key] in options:
        return st.selectbox(label, options, key=key, **kw)
    return st.selectbox(label, options, index=min(default_index, len(options) - 1), key=key, **kw)


@st.cache_data(show_spinner=False)
def cached_read(name: str, data: bytes, sheet: str | None) -> pd.DataFrame:
    return read_table(name, data, sheet)


@st.cache_data(show_spinner=False)
def cached_standardize(raw: pd.DataFrame, rules_json: str):
    return standardize_full(raw, StandardRules.from_json(rules_json))


def section_standardize(raw: pd.DataFrame, key: str):
    st.header("1. Standartlaştırma")
    st.caption("Sistem önerileri uyguladı. Değiştirmek istediğiniz yeri düzenleyin. Kurallar JSON olarak "
               "indirilebilir ve başka bir veriye aynen uygulanabilir.")
    proposal = propose_rules(raw)
    rules_file = st.file_uploader("Kayıtlı kural dosyası (.json, isteğe bağlı)", type=["json"], key=f"rf_{key}")
    base = proposal
    if rules_file is not None:
        try:
            base = StandardRules.from_json(rules_file.getvalue().decode("utf-8"))
            st.success("Kayıtlı kurallar yüklendi.")
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Kural dosyası okunamadı: {exc}")
    cols = list(raw.columns)
    with st.expander("Kuralları düzenle", expanded=False):
        st.markdown("**Kolon adları** (boş bırakırsanız otomatik düzeltilir)")
        rename = {}
        for i, c in enumerate(cols):
            value = st.text_input(f"'{c}' →", value=base.rename.get(c, ""), key=f"rn_{key}_{i}", placeholder=str(c))
            if value.strip():
                rename[c] = value.strip()
        numeric = st.multiselect("Metin olarak gelen SAYI kolonları", cols,
                                 default=[c for c in base.numeric if c in cols], key=f"num_{key}")
        dates = st.multiselect("Metin olarak gelen TARİH kolonları", cols,
                               default=[c for c in base.dates if c in cols], key=f"dat_{key}")
        mask = st.multiselect("KVKK maskesi (değerler takma adla değişir)", cols,
                              default=[c for c in base.mask if c in cols], key=f"msk_{key}")
        c1, c2 = st.columns(2)
        drop_empty = c1.checkbox("Tamamen boş satırları sil", value=base.drop_empty_rows, key=f"de_{key}")
        drop_dup = c2.checkbox("Tekrar eden satırları sil", value=base.drop_duplicates, key=f"dd_{key}")
        computed_text = st.text_area("Hesaplanan kolonlar (her satır: ad = ifade)",
                                     value="\n".join(f"{k} = {v}" for k, v in base.computed.items()),
                                     placeholder="net_tutar = tutar_tl * 0.8", key=f"cmp_{key}",
                                     help="İfadelerde standartlaştırılmış kolon adlarını kullanın.")
        st.markdown("**Veri sözlüğü** (her kolonun iş anlamı; rapor ve Excel'e eklenir)")
        descriptions = {}
        for i, c in enumerate(cols):
            new = rename.get(c, normalize_name(c))
            text = st.text_input(f"{new}", value=base.descriptions.get(new, base.descriptions.get(c, "")),
                                 key=f"ds_{key}_{i}", placeholder="örn. fatura tutarı, KDV dahil")
            if text.strip():
                descriptions[new] = text.strip()
    rules = StandardRules(rename=rename, numeric=tuple(numeric), dates=tuple(dates),
                          drop_empty_rows=drop_empty, drop_duplicates=drop_dup,
                          computed=parse_computed(computed_text), mask=tuple(mask), descriptions=descriptions)
    clean, log, stats = cached_standardize(raw, rules.to_json())
    with st.expander(f"İşlem günlüğü ({len(log)} madde)", expanded=True):
        for line in log or ["Değişiklik yapılmadı."]:
            st.markdown(f"- {line}")
    st.download_button("Kuralları indir (JSON)", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       mime="application/json", key=f"rules_dl_{key}")
    return clean, log, stats, rules


def section_quality(clean: pd.DataFrame, stats: dict, rules: StandardRules):
    st.header("2. Veri kalitesi")
    score, reasons = quality_score(clean, stats["total"], stats["dropped"], stats["unparsed"])
    tone = "score-good" if score >= 85 else "score-mid" if score >= 60 else "score-bad"
    prof = profile(clean)
    prof["açıklama"] = prof["kolon"].map(lambda c: rules.descriptions.get(c, ""))
    worst = prof.sort_values("boş %", ascending=False).head(1)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='card'><div class='kpi'><small>Veri kalite puanı</small>"
                f"<div class='score {tone}'>{score}<span style='font-size:1rem'>/100</span></div></div></div>",
                unsafe_allow_html=True)
    c2.metric("Satır", f"{len(clean):,}".replace(",", "."))
    c3.metric("Kolon", len(clean.columns))
    c4.metric("En çok boş kolon", f"{worst['kolon'].iloc[0]} (%{worst['boş %'].iloc[0]:.0f})" if len(worst) else "—")
    if reasons:
        st.markdown("**Puandan düşen nedenler:**")
        for r in reasons:
            st.markdown(f"- {r}")
    else:
        st.success("Puanı düşüren bir neden bulunmadı.")
    st.subheader("Kolon profili")
    st.dataframe(prof, hide_index=True, use_container_width=True)
    pii = pii_findings(clean)
    if pii:
        masked = set(rules.mask)
        pending = [c for c, _ in pii]
        st.warning("Kişisel veri (KVKK) olabilecek kolonlar bulundu: "
                   + "; ".join(f"**{c}** ({why})" for c, why in pii))
        if not any(c in masked for c in pending):
            st.caption("Bu kolonları takma adla maskelemek için 1. sekmedeki 'KVKK maskesi' seçimini kullanın.")


def _multi(label: str, options: list, key: str, default=()):
    """Çoklu seçim. Oturumda değer varsa (kayıtlı ayar yüklendiyse) onu kullanır; seçenek dışı değerleri atar."""
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
        return st.multiselect(label, options, key=key)
    return st.multiselect(label, options, default=[v for v in default if v in options], key=key)


def section_dashboard(clean: pd.DataFrame, key: str) -> dict | None:
    st.header("3. Dashboard")
    clean, counted = with_count_measure(clean)
    if counted:
        st.info("Veride sayısal bir kolon yok; her satır bir kayıt sayılarak 'kayit_sayisi' ölçüsü kullanılıyor.")
    numeric = list(clean.select_dtypes("number").columns)
    dates = [c for c in clean.columns if pd.api.types.is_datetime64_any_dtype(clean[c])]
    cats = [c for c in clean.columns if not pd.api.types.is_numeric_dtype(clean[c])
            and not pd.api.types.is_datetime64_any_dtype(clean[c]) and 2 <= clean[c].nunique(dropna=True) <= 50]

    with st.expander("Kayıtlı dashboard ayarı (yükle / kaydet)"):
        up = st.file_uploader("Dashboard ayarı (.json)", type=["json"], key=f"dcfg_{key}")
        if up is not None and st.session_state.get("_cfg_applied") != (up.name, up.size):
            try:
                cfg = dashboard_config_from_json(up.getvalue().decode("utf-8"))
                for field, widget_key in (("measure", "dash_measure"), ("agg", "dash_agg"),
                                          ("date_col", "dash_date"), ("period", "dash_period"),
                                          ("top_n", "dash_topn")):
                    if cfg.get(field) is not None:
                        st.session_state[widget_key] = cfg[field]
                if cfg.get("dims") is not None:
                    st.session_state["dash_dims"] = [c for c in cfg["dims"] if c in cats]
                if cfg.get("filter_cols") is not None:
                    st.session_state["dash_filter_cols"] = [c for c in cfg["filter_cols"] if c in cats]
                if cfg.get("formulas") is not None:
                    st.session_state[f"kpif_{key}"] = "\n".join(f"{k_} = {v}" for k_, v in cfg["formulas"].items())
                st.session_state["_cfg_applied"] = (up.name, up.size)
                st.success("Ayar yüklendi.")
            except (ValueError, UnicodeDecodeError) as exc:
                st.error(f"Ayar dosyası okunamadı: {exc}")

    measure_default = next((i for i, c in enumerate(numeric) if any(h in c.lower() for h in MEASURE_HINTS)), 0)
    c1, c2, c3, c4 = st.columns(4)
    measure = _select("Ölçü (sayı)", numeric, "dash_measure", measure_default)
    agg = _select("Toplama", list(AGGS), "dash_agg", 0)
    date_col = _select("Tarih kolonu", [NONE, *dates], "dash_date", 1 if dates else 0)
    period = _select("Dönem", list(PERIODS), "dash_period", 2)
    dims = _multi("Kırılımlar (birden fazla seçebilirsiniz)", cats, "dash_dims", default=cats[:1])
    filter_cols = _multi("Filtre kolonları", [c for c in cats if c not in dims], "dash_filter_cols")

    data = clean
    dcol = None if date_col == NONE else date_col
    if dcol:
        d_all = pd.to_datetime(clean[dcol], errors="coerce").dropna()
        if len(d_all):
            lo, hi = d_all.min().date(), d_all.max().date()
            rng = st.date_input("Tarih aralığı", value=(lo, hi), min_value=lo, max_value=hi, key="dash_range")
            if isinstance(rng, tuple) and len(rng) == 2:
                data = filter_dates(data, dcol, rng[0], rng[1])
    filters = {}
    if filter_cols:
        for slot, col in zip(st.columns(len(filter_cols)), filter_cols, strict=False):
            values = sorted(clean[col].dropna().astype(str).unique())
            chosen = slot.multiselect(col, values, key=f"flt_{col}")
            if chosen:
                filters[col] = chosen
    data = apply_filters(data, filters)

    t = trend(data, dcol, measure, agg=agg, period=period) if dcol else None
    change = change_last(t) if t is not None else None
    k = st.columns(4)
    delta = f"{change[2]:+.1f}% önceki döneme göre" if change else None
    k[0].metric(f"Toplam {measure}", fmt(kpi(data, measure, "toplam")), delta=delta)
    k[1].metric("Ortalama", fmt(kpi(data, measure, "ortalama")))
    k[2].metric("Dolu kayıt", fmt_int(kpi(data, measure, "adet")))
    k[3].metric("Medyan", fmt(kpi(data, measure, "medyan")))

    with st.expander("Kendi KPI'larınız (formül)"):
        st.caption("Her sayısal kolonun toplamı bir değişkendir. Örn. 'sepet = tutar_tl / adet' ağırlıklı ortalama verir.")
        formulas_text = st.text_area("Formüller (her satır: ad = ifade)", key=f"kpif_{key}",
                                     placeholder="sepet = tutar_tl / adet")
        formulas = parse_computed(formulas_text)
        results = kpi_formulas(data, formulas) if formulas else {}
        if results:
            cols_ = st.columns(min(4, len(results)))
            for i, (name, (value, err)) in enumerate(results.items()):
                cols_[i % len(cols_)].metric(name, fmt(value) if value is not None else "—", help=err or None)

    tab_trend, tab_break, tab_pivot, tab_dist, tab_data = st.tabs(
        ["Trend", "Kırılım ve Pareto", "Pivot", "Dağılım", "Veri"])
    with tab_trend:
        if t is None:
            st.info("Trend için bir tarih kolonu seçin.")
        elif t.empty:
            st.info("Seçilen aralıkta tarihli veri yok.")
        else:
            fig = go.Figure(go.Scatter(x=t["dönem"], y=t["değer"], mode="lines+markers", name="Bu dönem",
                                       line=dict(color=PALETTE[0], width=3, shape="spline"),
                                       marker=dict(size=7), fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
                                       hovertemplate="%{x|%d.%m.%Y}<br>%{y:,.2f}<extra></extra>"))
            st.plotly_chart(style_fig(fig, 340, f"{measure} · {agg} ({period} bazında)"), use_container_width=True)
            yoy = yoy_table(data, dcol, measure, agg=agg)
            if len(yoy) and yoy["geçen yıl"].notna().any():
                st.markdown("**Yıllık karşılaştırma (aynı ay, geçen yıl)**")
                yy = yoy[yoy["geçen yıl"].notna()]
                fig2 = go.Figure([go.Bar(x=yy["ay"], y=yy["geçen yıl"], name="Geçen yıl", marker_color="#cbd5e1"),
                                  go.Bar(x=yy["ay"], y=yy["bu yıl"], name="Bu yıl", marker_color=PALETTE[1])])
                fig2.update_layout(barmode="group")
                st.plotly_chart(style_fig(fig2, 320), use_container_width=True)
                st.dataframe(yoy, hide_index=True, use_container_width=True)
            else:
                st.caption("Yıllık karşılaştırma için en az 13 ay veri gerekir.")
    with tab_break:
        if not dims:
            st.info("Kırılım için en az bir kategori seçin.")
        else:
            top_n = st.slider("Gösterilecek kategori sayısı (kalanı 'Diğer')", 3, 30, 10, key="dash_topn")
            for dim_col in dims:
                st.subheader(dim_col)
                b = breakdown_grouped(data, dim_col, measure, agg=agg, top=top_n)
                left, right = st.columns([3, 2])
                colors = [PALETTE[i % len(PALETTE)] if not str(v).startswith("Diğer") else "#cbd5e1"
                          for i, v in enumerate(b[dim_col])]
                fig = go.Figure(go.Bar(x=b["değer"], y=b[dim_col], orientation="h", marker_color=colors,
                                       text=[f"%{p:.0f}" for p in b["pay %"]], textposition="outside",
                                       hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
                left.plotly_chart(style_fig(fig, max(280, 30 * len(b) + 60), f"{dim_col} kırılımı")
                                  .update_yaxes(autorange="reversed", automargin=True), use_container_width=True)
                right.dataframe(b, hide_index=True, use_container_width=True)
                pt, needed = pareto(data, dim_col, measure, agg=agg)
                if len(pt):
                    st.caption(f"{dim_col}: toplamın %80'i {needed} kategoriden oluşuyor (toplam {len(pt)} kategori).")
                    fig3 = go.Figure()
                    fig3.add_bar(x=pt[dim_col], y=pt["değer"], name="Değer", marker_color=PALETTE[0])
                    fig3.add_scatter(x=pt[dim_col], y=pt["kümülatif %"], name="Kümülatif %", yaxis="y2",
                                     mode="lines+markers", line=dict(color=PALETTE[3], width=3))
                    fig3.add_hline(y=80, yref="y2", line_dash="dot", line_color="#94a3b8")
                    fig3.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="%"))
                    st.plotly_chart(style_fig(fig3, 340), use_container_width=True)
    with tab_pivot:
        if not cats:
            st.info("Pivot için kategori kolonu gerekir.")
        else:
            p1, p2 = st.columns(2)
            row_col = p1.selectbox("Satırlar", cats, key="pv_rows")
            col_options = [NONE, *[c for c in cats if c != row_col]]
            col_col = p2.selectbox("Sütunlar", col_options, key="pv_cols")
            table = pivot(data, row_col, None if col_col == NONE else col_col, measure, agg=agg)
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button("Pivot tabloyu CSV indir", table.to_csv(index=False).encode("utf-8-sig"),
                               file_name="pivot.csv", mime="text/csv", key="dl_pivot")
    with tab_dist:
        ds = distribution_stats(data[measure])
        if not ds.get("n"):
            st.info("Dağılım için dolu değer yok.")
        else:
            fig = go.Figure(go.Histogram(x=pd.to_numeric(data[measure], errors="coerce").dropna(), nbinsx=30,
                                         marker_color=PALETTE[1]))
            st.plotly_chart(style_fig(fig, 320, f"{measure} dağılımı"), use_container_width=True)
            st.dataframe(pd.DataFrame([dict(ds)]).T.rename(columns={0: "değer"}), use_container_width=True)
    with tab_data:
        st.caption(f"{len(data):,} satır (filtreli)".replace(",", "."))
        st.dataframe(data.head(500), use_container_width=True)
        st.download_button("Filtreli veriyi CSV indir", data.to_csv(index=False).encode("utf-8-sig"),
                           file_name="filtreli_veri.csv", mime="text/csv", key="dl_csv")

    cfg_out = {"measure": measure, "agg": agg, "date_col": date_col, "period": period, "dims": list(dims),
               "filter_cols": list(filter_cols), "top_n": st.session_state.get("dash_topn", 10),
               "formulas": formulas}
    st.download_button("Dashboard ayarını kaydet (.json)", dashboard_config_to_json(cfg_out).encode("utf-8"),
                       file_name="dashboard_ayari.json", mime="application/json", key=f"dcfg_dl_{key}")
    return {"data": data, "measure": measure, "agg": agg, "date": dcol, "dims": list(dims), "period": period,
            "formulas": formulas, "kpi_results": results}


def section_insights(state: dict | None):
    st.header("4. İçgörüler")
    if state is None:
        st.info("İçgörü için bir ölçü seçin.")
        return
    first = state["dims"][0] if state["dims"] else None
    for line in auto_insights(state["data"], state["measure"], dim=first, date_col=state["date"],
                              agg=state["agg"]):
        st.markdown(f"- {line}")


def section_export(clean: pd.DataFrame, state: dict | None, log: list[str], rules: StandardRules, stats: dict):
    st.header("5. Dışa aktarma")
    if state is None:
        st.info("Dışa aktarmak için dashboard'da bir ölçü seçin.")
        return
    data, measure, dims, dcol = state["data"], state["measure"], state["dims"], state["date"]
    first = dims[0] if dims else None
    insights = auto_insights(data, measure, dim=first, date_col=dcol, agg=state["agg"])
    tables = {"Temiz veri": clean}
    sections = []
    for d in dims:
        bd = breakdown(data, d, measure, agg=state["agg"], top=1000)
        pt, _ = pareto(data, d, measure, agg=state["agg"])
        tables[f"Kırılım-{d}"[:31]] = bd
        tables[f"Pareto-{d}"[:31]] = pt
        sections.append({"dim": d, "breakdown": breakdown_grouped(data, d, measure, agg=state["agg"], top=10),
                         "pareto": pt})
    if dcol:
        tables["Yıllık karşılaştırma"] = yoy_table(data, dcol, measure, agg=state["agg"])
    tables["Özet"] = pd.DataFrame({"gösterge": ["Toplam", "Ortalama", "Dolu kayıt", "Medyan"],
                                   "değer": [kpi(data, measure, a) for a in ("toplam", "ortalama", "adet", "medyan")]})
    if state["kpi_results"]:
        tables["KPI formülleri"] = pd.DataFrame({"ad": list(state["kpi_results"]),
                                                 "değer": [v for v, _ in state["kpi_results"].values()]})
    if rules.descriptions:
        tables["Veri sözlüğü"] = pd.DataFrame({"kolon": list(rules.descriptions),
                                               "açıklama": list(rules.descriptions.values())})
    tables["Standartlaştırma günlüğü"] = pd.DataFrame({"işlem": log or ["Değişiklik yapılmadı."]})

    numeric_vals = pd.to_numeric(data[measure], errors="coerce").dropna()
    hist = None
    if len(numeric_vals):
        counts, edges = np.histogram(numeric_vals, bins=min(30, max(5, len(numeric_vals) // 20)))
        hist = pd.DataFrame({"aralık": [f"{fmt(a)}–{fmt(b)}" for a, b in zip(edges[:-1], edges[1:], strict=False)],
                             "adet": counts})
    trend_df = trend(data, dcol, measure, agg=state["agg"], period=state["period"]) if dcol else None
    yoy_df = yoy_table(data, dcol, measure, agg=state["agg"]) if dcol else None
    embed = st.checkbox("Plotly'yi rapora göm (çevrimdışı, ~5 MB)", value=True, key="embed_plotly",
                        help="Kapalıysa rapor küçük olur ama açılırken internet gerekir.")
    report = to_dashboard_html(
        f"{measure} dashboard", measure=measure, agg=state["agg"], insights=insights,
        kpis={"Toplam": fmt(kpi(data, measure, "toplam")), "Ortalama": fmt(kpi(data, measure, "ortalama")),
              "Dolu kayıt": fmt_int(kpi(data, measure, "adet")), "Medyan": fmt(kpi(data, measure, "medyan")),
              **{k_: fmt(v) for k_, (v, _) in state["kpi_results"].items() if v is not None}},
        trend=trend_df, yoy=yoy_df, histogram=hist, sections=sections, embed_plotly=embed)

    c1, c2, c3 = st.columns(3)
    c1.download_button("Excel indir (.xlsx)", to_excel_bytes(tables), file_name="analiz.xlsx", key="dl_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("Dashboard (HTML)", report.encode("utf-8"), file_name="dashboard.html",
                       key="dl_html", mime="text/html",
                       help="Grafikli, tek dosya. Ham veri içermez, yalnızca özet tablolar.")
    c3.download_button("Standart kuralları indir", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       key="dl_rules", mime="application/json")


def load_source(use_sample: bool, upload, sheet) -> pd.DataFrame | None:
    if use_sample:
        return make_sales_sample()
    if upload is None:
        return None
    try:
        return cached_read(upload.name, upload.getvalue(), sheet)
    except TableLoadError as exc:
        st.error(str(exc))
        return None


def main():
    st.set_page_config(page_title="mlkit · Veri analistliği", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='hero'>"
        "<div class='kicker'>Veri analistliği paneli</div>"
        "<div class='title'>Veriyi yükleyin, dashboard'a dönüşsün</div>"
        "<div class='lead'>Dosya standartlaştırılır, kalitesi puanlanır, dashboard ve Pareto, yıllık karşılaştırma, "
        "pivot gibi analizler hazırlanır; içgörüler yazılır ve Excel ya da etkileşimli HTML rapor olarak indirilir.</div>"
        "<div class='chips'><span class='chip'>1 · Standartlaştırma</span><span class='chip'>2 · Kalite</span>"
        "<span class='chip'>3 · Dashboard</span><span class='chip'>4 · İçgörü</span><span class='chip'>5 · Dışa aktarma</span></div></div>",
        unsafe_allow_html=True)
    with st.expander("Terimler sözlüğü"):
        for term, desc in GLOSSARY.items():
            st.markdown(f"**{term}:** {desc}")

    with st.sidebar:
        st.header("Veri")
        use_sample = st.checkbox("Örnek satış verisi kullan")
        upload = st.file_uploader("CSV veya Excel", type=UPLOAD_TYPES)
        sheet = None
        if upload is not None and is_excel(upload.name):
            try:
                sheets = list_sheets(upload.name, upload.getvalue())
            except TableLoadError:
                sheets = []
            if len(sheets) > 1:
                sheet = st.selectbox("Sayfa", sheets)
            elif sheets:
                sheet = sheets[0]

    if use_sample:
        source = "sample"
    elif upload is not None:
        source = f"{upload.name}:{upload.size}:{sheet}"
    else:
        st.info("Soldan bir dosya yükleyin ya da örnek veriyi açın.")
        return
    if st.session_state.get("source") != source:
        st.session_state["source"] = source
        for k_ in ("_cfg_applied", "_cfg_formulas"):
            st.session_state.pop(k_, None)
    key = hashlib.md5(source.encode("utf-8")).hexdigest()[:8]

    raw = load_source(use_sample, upload, sheet)
    if raw is None:
        return
    tab1, tab2, tab3, tab4 = st.tabs(["1 · Veri ve standartlaştırma", "2 · Kalite", "3 · Dashboard",
                                       "4 · İçgörü ve dışa aktarma"])
    with tab1:
        st.header("Ham veri")
        with st.expander(f"Önizleme ({raw.shape[0]} satır × {raw.shape[1]} kolon)", expanded=False):
            st.dataframe(raw.head(30), use_container_width=True)
        clean, log, stats, rules = section_standardize(raw, key)
    with tab2:
        section_quality(clean, stats, rules)
    with tab3:
        state = section_dashboard(clean, key)
    with tab4:
        section_insights(state)
        section_export(clean, state, log, rules, stats)


main()
