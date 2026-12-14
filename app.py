"""mlkit — veri analistliği paneli. Çalıştırma (proje kökünden):  streamlit run app.py

Akış: veri yükle → standartlaştır (kurallar kaydedilir) → kalite → dashboard → içgörü → dışa aktar.
Veri yalnızca kendi oturumunda tutulur."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlkit.dashboard import AGGS, PERIODS, apply_filters, breakdown, kpi, trend
from mlkit.export import to_excel_bytes, to_html_report
from mlkit.guide import GLOSSARY
from mlkit.insights import auto_insights
from mlkit.loading import TableLoadError, is_excel, list_sheets, read_table
from mlkit.privacy import pii_findings
from mlkit.profile import profile
from mlkit.sample import make_sales_sample
from mlkit.standardize import StandardRules, propose_rules, standardize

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

UPLOAD_TYPES = ["csv", "xlsx", "xlsm", "xls"]
NONE = "(yok)"


def fmt(v: float) -> str:
    """Türkçe biçim: 1.234,50"""
    if v != v:  # NaN
        return "—"
    return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def parse_computed(text: str) -> dict:
    """Her satır 'ad = ifade' biçiminde. Boş satırlar atlanır."""
    out = {}
    for line in text.splitlines():
        if "=" in line:
            name, expr = line.split("=", 1)
            if name.strip() and expr.strip():
                out[name.strip()] = expr.strip()
    return out


def section_standardize(raw: pd.DataFrame, key: str) -> tuple[pd.DataFrame, list[str], StandardRules]:
    st.header("2. Standartlaştırma")
    st.caption("Sistem önerileri uyguladı. Değiştirmek istediğiniz yeri düzenleyip 'Kuralları uygula' deyin. "
               "Kurallar JSON olarak indirilebilir ve bir sonraki veriye aynen uygulanabilir.")
    proposal = propose_rules(raw)
    rules_file = st.file_uploader("Kayıtlı kural dosyası (.json, isteğe bağlı)", type=["json"], key=f"rf_{key}")
    base = proposal
    if rules_file is not None:
        try:
            base = StandardRules.from_json(rules_file.getvalue().decode("utf-8"))
            st.success("Kayıtlı kurallar yüklendi.")
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Kural dosyası okunamadı: {exc}")
    with st.expander("Kuralları düzenle", expanded=False):
        cols = list(raw.columns)
        st.markdown("**Kolon adları** (boş bırakırsanız otomatik düzeltilir)")
        rename = {}
        for i, c in enumerate(cols):
            default = base.rename.get(c, "")
            value = st.text_input(f"'{c}' →", value=default, key=f"rn_{key}_{i}", placeholder=str(c))
            if value.strip():
                rename[c] = value.strip()
        numeric = st.multiselect("Metin olarak gelen SAYI kolonları", cols,
                                 default=[c for c in base.numeric if c in cols], key=f"num_{key}")
        dates = st.multiselect("Metin olarak gelen TARİH kolonları", cols,
                               default=[c for c in base.dates if c in cols], key=f"dat_{key}")
        c1, c2 = st.columns(2)
        drop_empty = c1.checkbox("Tamamen boş satırları sil", value=base.drop_empty_rows, key=f"de_{key}")
        drop_dup = c2.checkbox("Tekrar eden satırları sil", value=base.drop_duplicates, key=f"dd_{key}")
        computed_text = st.text_area("Hesaplanan kolonlar (her satır: ad = ifade)",
                                     value="\n".join(f"{k} = {v}" for k, v in base.computed.items()),
                                     placeholder="net_tutar = tutar_tl * 0.8", key=f"cmp_{key}")
    rules = StandardRules(rename=rename, numeric=tuple(numeric), dates=tuple(dates),
                          drop_empty_rows=drop_empty, drop_duplicates=drop_dup,
                          computed=parse_computed(computed_text))
    clean, log = standardize(raw, rules)
    with st.expander(f"İşlem günlüğü ({len(log)} madde)", expanded=True):
        for line in log or ["Değişiklik yapılmadı."]:
            st.markdown(f"- {line}")
    st.download_button("Kuralları indir (JSON)", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       mime="application/json", key=f"rules_dl_{key}")
    return clean, log, rules


def section_quality(clean: pd.DataFrame):
    st.header("3. Veri kalitesi")
    prof = profile(clean)
    worst = prof.sort_values("boş %", ascending=False).head(1)
    c1, c2, c3 = st.columns(3)
    c1.metric("Satır", f"{len(clean):,}".replace(",", "."))
    c2.metric("Kolon", len(clean.columns))
    c3.metric("En çok boş kolon", f"{worst['kolon'].iloc[0]} (%{worst['boş %'].iloc[0]:.0f})" if len(worst) else "—")
    with st.expander("Kolon profili (boş ve aykırı değerler)"):
        st.dataframe(prof, hide_index=True, use_container_width=True)
    pii = pii_findings(clean)
    if pii:
        st.warning("Kişisel veri (KVKK) olabilecek kolonlar bulundu. Paylaşmadan önce kaldırmanız önerilir: "
                   + "; ".join(f"**{c}** ({why})" for c, why in pii))


def section_dashboard(clean: pd.DataFrame) -> dict | None:
    st.header("4. Dashboard")
    numeric = [c for c in clean.select_dtypes("number").columns]
    dates = [c for c in clean.columns if pd.api.types.is_datetime64_any_dtype(clean[c])]
    cats = [c for c in clean.columns if not pd.api.types.is_numeric_dtype(clean[c])
            and not pd.api.types.is_datetime64_any_dtype(clean[c]) and 2 <= clean[c].nunique(dropna=True) <= 50]
    if not numeric:
        st.info("Ölçülebilir (sayısal) bir kolon yok. Standartlaştırma bölümünde metin sayı kolonlarını seçin.")
        return None
    c1, c2, c3, c4 = st.columns(4)
    measure = c1.selectbox("Ölçü (sayı)", numeric, key="dash_measure")
    agg = c2.selectbox("Toplama", list(AGGS), key="dash_agg")
    date_col = c3.selectbox("Tarih kolonu", [NONE, *dates], key="dash_date")
    period = c4.selectbox("Dönem", list(PERIODS), index=2, key="dash_period")
    d1, d2 = st.columns(2)
    dim = d1.selectbox("Kırılım (kategori)", [NONE, *cats], key="dash_dim")
    filter_cols = d2.multiselect("Filtre kolonları", [c for c in cats if c != dim], key="dash_filter_cols")
    filters = {}
    fcols = st.columns(max(1, len(filter_cols)))
    for slot, col in zip(fcols, filter_cols, strict=False):
        values = sorted(clean[col].dropna().astype(str).unique())
        filters[col] = slot.multiselect(col, values, key=f"flt_{col}")
    data = apply_filters(clean, {k: [v for v in vals] for k, vals in filters.items() if vals})
    dcol = None if date_col == NONE else date_col
    dim_col = None if dim == NONE else dim
    k = st.columns(4)
    k[0].metric(f"Toplam {measure}", fmt(kpi(data, measure, "toplam")))
    k[1].metric("Ortalama", fmt(kpi(data, measure, "ortalama")))
    k[2].metric("Dolu satır", f"{int(kpi(data, measure, 'adet')):,}".replace(",", "."))
    k[3].metric("Medyan", fmt(kpi(data, measure, "medyan")))
    if dcol:
        t = trend(data, dcol, measure, agg=agg, period=period)
        fig = go.Figure(go.Scatter(x=t["dönem"], y=t["değer"], mode="lines+markers",
                                   line=dict(color="#2563eb", width=3), marker=dict(size=7)))
        fig.update_layout(height=340, template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
                          title=f"{measure} ({agg}), {period} bazında")
        st.plotly_chart(fig, use_container_width=True)
    if dim_col:
        b = breakdown(data, dim_col, measure, agg=agg)
        left, right = st.columns([3, 2])
        fig = go.Figure(go.Bar(x=b["değer"], y=b[dim_col], orientation="h", marker_color="#7c3aed",
                               text=[f"%{p:.0f}" for p in b["pay %"]], textposition="outside"))
        fig.update_layout(height=max(260, 28 * len(b)), template="plotly_white", margin=dict(l=10, r=40, t=30, b=10),
                          yaxis=dict(autorange="reversed"), title=f"{dim_col} kırılımı")
        left.plotly_chart(fig, use_container_width=True)
        right.dataframe(b, hide_index=True, use_container_width=True)
    with st.expander("Filtrelenmiş veri"):
        st.caption(f"{len(data):,} satır".replace(",", "."))
        st.dataframe(data.head(500), use_container_width=True)
    return {"data": data, "measure": measure, "agg": agg, "date": dcol, "dim": dim_col, "period": period}


def section_insights(state: dict | None):
    st.header("5. İçgörüler")
    if state is None:
        st.info("İçgörü için bir ölçü seçin.")
        return
    for line in auto_insights(state["data"], state["measure"], dim=state["dim"], date_col=state["date"],
                              agg=state["agg"]):
        st.markdown(f"- {line}")


def section_export(clean: pd.DataFrame, state: dict | None, log: list[str], rules: StandardRules):
    st.header("6. Dışa aktarma")
    if state is None:
        st.info("Dışa aktarmak için dashboard'da bir ölçü seçin.")
        return
    data = state["data"]
    tables = {"Temiz veri": clean}
    if state["dim"]:
        tables["Kırılım"] = breakdown(data, state["dim"], state["measure"], agg=state["agg"], top=1000)
    summary = pd.DataFrame({"gösterge": ["Toplam", "Ortalama", "Adet (dolu)", "Medyan"],
                            "değer": [kpi(data, state["measure"], a) for a in ("toplam", "ortalama", "adet", "medyan")]})
    tables["Özet"] = summary
    tables["Standartlaştırma günlüğü"] = pd.DataFrame({"işlem": log or ["Değişiklik yapılmadı."]})
    excel = to_excel_bytes(tables)
    kpis = {"Toplam": fmt(kpi(data, state["measure"], "toplam")), "Ortalama": fmt(kpi(data, state["measure"], "ortalama")),
            "Satır": f"{len(data):,}".replace(",", ".")}
    html_report = to_html_report(f"{state['measure']} raporu", kpis, auto_insights(
        data, state["measure"], dim=state["dim"], date_col=state["date"], agg=state["agg"]), tables)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Excel indir (.xlsx)", excel, file_name="analiz.xlsx", key="dl_xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("HTML rapor indir", html_report.encode("utf-8"), file_name="rapor.html", key="dl_html",
                       mime="text/html")
    c3.download_button("Standart kuralları indir", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       key="dl_rules", mime="application/json")


def load_source(use_sample: bool, upload, sheet) -> pd.DataFrame | None:
    if use_sample:
        return make_sales_sample()
    if upload is None:
        return None
    try:
        return read_table(upload.name, upload.getvalue(), sheet)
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
        "<div class='lead'>Dosya standartlaştırılır, kalitesi raporlanır, ölçüler dashboard olarak gösterilir, "
        "içgörüler yazılır ve Excel ya da HTML rapor olarak indirilir.</div>"
        "<div class='chips'><span class='chip'>1 · Veri</span><span class='chip'>2 · Standartlaştırma</span>"
        "<span class='chip'>3 · Kalite</span><span class='chip'>4 · Dashboard</span>"
        "<span class='chip'>5 · İçgörü</span><span class='chip'>6 · Dışa aktarma</span></div></div>",
        unsafe_allow_html=True)
    with st.expander("Terimler sözlüğü"):
        for term, desc in GLOSSARY.items():
            st.markdown(f"**{term}:** {desc}")

    with st.sidebar:
        st.header("1. Veri")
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
    key = hashlib.md5(source.encode("utf-8")).hexdigest()[:8]

    raw = load_source(use_sample, upload, sheet)
    if raw is None:
        return
    st.header("1. Ham veri")
    with st.expander(f"Önizleme ({raw.shape[0]} satır × {raw.shape[1]} kolon)", expanded=True):
        st.dataframe(raw.head(30), use_container_width=True)
    clean, log, rules = section_standardize(raw, key)
    section_quality(clean)
    state = section_dashboard(clean)
    section_insights(state)
    section_export(clean, state, log, rules)


main()
