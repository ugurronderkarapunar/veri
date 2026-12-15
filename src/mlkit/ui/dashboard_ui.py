"""3. sekme: dashboard. Her grafik ve tablo aynı filtrelenmiş veriden hesaplanır.

Sayfanın üstündeki 'Neler uygulandı' kutusu, sekmeler çizildikten sonra doldurulur; böylece hedef, karşılaştırma
ve uyarılar gerçekte kullanılanlara göre yazılır."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlkit.analysis import (
    applied_notes,
    compare_periods,
    drop_partial_last,
    executive_summary,
    last_period_partial,
    target_table,
    thin_categories,
)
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
    is_additive,
    kpi,
    kpi_formulas,
    pareto,
    pivot,
    trend,
    with_count_measure,
    yoy_table,
)

from . import state
from .helpers import MEASURE_HINTS, NONE, PALETTE, chart_layout, fmt, fmt_int, parse_computed, parse_targets


def _dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:  # eski Streamlit sürümleri ya da tema bilgisi yok
        return False


def _style(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    return chart_layout(fig, height, title, dark=_dark())


def _columns(clean: pd.DataFrame):
    numeric = list(clean.select_dtypes("number").columns)
    dates = [c for c in clean.columns if pd.api.types.is_datetime64_any_dtype(clean[c])]
    cats = [c for c in clean.columns if not pd.api.types.is_numeric_dtype(clean[c])
            and not pd.api.types.is_datetime64_any_dtype(clean[c]) and 2 <= clean[c].nunique(dropna=True) <= 50]
    return numeric, dates, cats


def _config_box(cats: list[str], ns: str) -> None:
    with st.expander("Kayıtlı dashboard ayarı (yükle / kaydet)"):
        up = st.file_uploader("Dashboard ayarı (.json)", type=["json"], key=f"dcfg_{ns}")
        if up is None or st.session_state.get("_cfg_applied") == (up.name, up.size):
            return
        try:
            state.apply_dash_config(dashboard_config_from_json(up.getvalue().decode("utf-8")), cats, ns)
            st.session_state["_cfg_applied"] = (up.name, up.size)
            st.success("Ayar yüklendi.")
        except (ValueError, UnicodeDecodeError) as exc:
            st.error(f"Ayar dosyası okunamadı: {exc}")


def _controls(numeric: list[str], dates: list[str], cats: list[str]) -> dict:
    measure_default = next((i for i, c in enumerate(numeric) if any(h in c.lower() for h in MEASURE_HINTS)), 0)
    measure = state.select("Ölçü (sayı)", numeric, "dash_measure", measure_default)
    agg = state.select("Toplama", list(AGGS), "dash_agg", 0)
    date_col = state.select("Tarih kolonu", [NONE, *dates], "dash_date", 1 if dates else 0)
    period = state.select("Dönem", list(PERIODS), "dash_period", 2)
    dims = state.multi("Kırılımlar (birden fazla seçebilirsiniz)", cats, "dash_dims", default=cats[:1])
    filter_cols = state.multi("Filtre kolonları", [c for c in cats if c not in dims], "dash_filter_cols")
    return {"measure": measure, "agg": agg, "date_col": date_col, "period": period, "dims": list(dims),
            "filter_cols": list(filter_cols)}


def _filter_data(clean: pd.DataFrame, dcol: str | None, filter_cols: list[str]):
    data = clean
    if dcol:
        d_all = pd.to_datetime(clean[dcol], errors="coerce").dropna()
        if len(d_all):
            lo, hi = d_all.min().date(), d_all.max().date()
            rng = st.date_input("Tarih aralığı", value=(lo, hi), min_value=lo, max_value=hi, key="dash_range")
            if isinstance(rng, tuple) and len(rng) == 2:
                data = filter_dates(data, dcol, rng[0], rng[1])
    filters: dict = {}
    if filter_cols:
        for slot, col in zip(st.columns(len(filter_cols)), filter_cols, strict=False):
            values = sorted(clean[col].dropna().astype(str).unique())
            chosen = slot.multiselect(col, values, key=f"flt_{col}")
            if chosen:
                filters[col] = chosen
    return apply_filters(data, filters), filters


def _kpi_row(data: pd.DataFrame, measure: str, agg: str, change) -> None:
    k = st.columns(4)
    delta = f"{change[2]:+.1f}% önceki tam döneme göre" if change and change[2] == change[2] else None
    k[0].metric(f"Toplam {measure}" if agg == "toplam" else f"{agg.capitalize()} {measure}",
                fmt(kpi(data, measure, agg)), delta=delta)
    k[1].metric("Ortalama", fmt(kpi(data, measure, "ortalama")))
    k[2].metric("Dolu kayıt", fmt_int(kpi(data, measure, "adet")))
    k[3].metric("Medyan", fmt(kpi(data, measure, "medyan")))


def _formulas(data: pd.DataFrame, ns: str) -> tuple[dict, dict]:
    with st.expander("Kendi KPI'larınız (formül)"):
        st.caption("Her sayısal kolonun toplamı bir değişkendir. Örn. 'sepet = tutar_tl / adet' ağırlıklı ortalama verir.")
        text = st.text_area("Formüller (her satır: ad = ifade)", key=f"kpif_{ns}", placeholder="sepet = tutar_tl / adet")
        formulas = parse_computed(text)
        results = kpi_formulas(data, formulas) if formulas else {}
        if results:
            cols_ = st.columns(min(4, len(results)))
            for i, (name, (value, err)) in enumerate(results.items()):
                cols_[i % len(cols_)].metric(name, fmt(value) if value is not None else "—", help=err or None)
    return formulas, results


def _tab_trend(data, t, dcol, measure, agg, period, partial) -> None:
    if t is None:
        st.info("Trend için bir tarih kolonu seçin.")
        return
    if t.empty:
        st.info("Seçilen aralıkta tarihli veri yok.")
        return
    fills = ["#ffffff"] * len(t)
    edges = ["#2563eb"] * len(t)
    if partial:  # eksik son dönem: soluk, içi boş nokta
        fills[-1], edges[-1] = "#f1f5f9", "#94a3b8"
    fig = go.Figure(go.Scatter(
        x=t["dönem"], y=t["değer"], mode="lines+markers", name="Dönem",
        line=dict(color="#2563eb", width=3, shape="spline"),
        marker=dict(size=9, color=fills, line=dict(color=edges, width=2.5)),
        fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
        hovertemplate="%{x|%d.%m.%Y}<br><b>%{y:,.2f}</b><extra></extra>"))
    st.plotly_chart(_style(fig, 340, f"{measure} · {agg} ({period} bazında)"), use_container_width=True)
    if partial:
        st.caption("İçi boş nokta eksik son dönemdir; değişim hesabına dahil edilmedi.")
    yoy = yoy_table(data, dcol, measure, agg=agg)
    if len(yoy) and yoy["geçen yıl"].notna().any():
        st.markdown("**Yıllık karşılaştırma (aynı ay, geçen yıl)**")
        yy = yoy[yoy["geçen yıl"].notna()]
        fig2 = go.Figure([go.Bar(x=yy["ay"], y=yy["geçen yıl"], name="Geçen yıl", marker_color="#cbd5e1"),
                          go.Bar(x=yy["ay"], y=yy["bu yıl"], name="Bu yıl", marker_color=PALETTE[1])])
        fig2.update_layout(barmode="group")
        st.plotly_chart(_style(fig2, 320), use_container_width=True)
        st.dataframe(yoy, hide_index=True, use_container_width=True)
    else:
        st.caption("Yıllık karşılaştırma için en az 13 ay veri gerekir.")


def _tab_breakdown(data, dims, measure, agg, additive) -> None:
    if not dims:
        st.info("Kırılım için en az bir kategori seçin. Tıklayarak alt kırılım için iki kırılım seçin.")
        return
    if not additive:
        st.info(f"'{agg}' toplanamaz bir ölçü. Kategori payı ve Pareto yerine kategori değerleri gösterilir.")
    top_n = st.slider("Gösterilecek kategori sayısı (kalanı 'Diğer')", 3, 30, 10, key="dash_topn")
    for dim_col in dims:
        st.subheader(dim_col)
        b = breakdown_grouped(data, dim_col, measure, agg=agg, top=top_n)
        thin = set(thin_categories(data, dim_col))
        names = b[dim_col].astype(str)
        if thin:
            st.warning(f"Şu kategorilerde kayıt sayısı azdır; yüzde ve ortalama güvenilir olmayabilir: "
                       f"{', '.join(sorted(n for n in names if n in thin))}")
        left, right = st.columns([3, 2])
        colors = [PALETTE[i % len(PALETTE)] if not n.startswith("Diğer") else "#94a3b8" for i, n in enumerate(names)]
        opacity = [0.35 if n in thin else 1.0 for n in names]
        texts = [fmt(v) + (f"  (%{p:.0f})" if p == p else "") for v, p in zip(b["değer"], b["pay %"], strict=False)]
        fig = go.Figure(go.Bar(x=b["değer"], y=names, orientation="h", marker=dict(color=colors, opacity=opacity),
                               text=texts, textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>%{x:,.2f}<extra></extra>"))
        left.plotly_chart(_style(fig, max(280, 34 * len(b) + 80), f"{dim_col} kırılımı")
                          .update_yaxes(autorange="reversed", automargin=True), use_container_width=True)
        right.dataframe(b, hide_index=True, use_container_width=True)
        if additive:
            pt, needed = pareto(data, dim_col, measure, agg=agg)
            if len(pt):
                st.caption(f"{dim_col}: toplamın %80'i {needed} kategoriden oluşuyor (toplam {len(pt)} kategori).")
                fig3 = go.Figure()
                fig3.add_bar(x=pt[dim_col].astype(str), y=pt["değer"], name="Değer", marker_color=PALETTE[0])
                fig3.add_scatter(x=pt[dim_col].astype(str), y=pt["kümülatif %"], name="Kümülatif %", yaxis="y2",
                                 mode="lines+markers", line=dict(color=PALETTE[3], width=3))
                fig3.add_hline(y=80, yref="y2", line_dash="dot", line_color="#94a3b8")
                fig3.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="%"))
                st.plotly_chart(_style(fig3, 340), use_container_width=True)


def _tab_target(data, dims, measure, agg, ns: str) -> tuple[pd.DataFrame | None, dict]:
    if not dims:
        st.info("Hedef için bir kırılım seçin.")
        return None, {}
    st.caption(f"{dims[0]} için hedef girin: her satır 'kategori = hedef'. Hedefi olmayan kategoriler "
               "'hedef yok' olarak görünür.")
    text = st.text_area("Hedefler", key=f"tgt_{ns}", placeholder="Kadıköy = 150000")
    targets = parse_targets(text)
    if not targets:
        st.info("Hedef girildiğinde gerçekleşme yüzdeleri burada görünür.")
        return None, targets
    rows = target_table(data, dims[0], measure, agg, targets)
    fig = go.Figure()
    fig.add_bar(x=rows["gerçekleşen"], y=rows[dims[0]].astype(str), orientation="h", name="Gerçekleşen",
                marker_color=PALETTE[0])
    hit = rows[rows["hedef"].notna()]
    fig.add_scatter(x=hit["hedef"], y=hit[dims[0]].astype(str), mode="markers", name="Hedef",
                    marker=dict(symbol="line-ew", size=26, color="#dc2626", line=dict(width=3, color="#dc2626")))
    fig.update_layout(barmode="overlay")
    st.plotly_chart(_style(fig, max(260, 34 * len(rows) + 100), "Gerçekleşen ve hedef")
                    .update_yaxes(autorange="reversed", automargin=True), use_container_width=True)
    st.dataframe(rows, hide_index=True, use_container_width=True)
    return rows, targets


def _tab_compare(compare_df, data, dims, measure, agg, filters, prev_name, cur_name) -> dict | None:
    cmp_dim = dims[0] if dims else None
    if not cmp_dim or cmp_dim not in compare_df.columns or measure not in compare_df.columns:
        st.info("Karşılaştırma için her iki dosyada da seçili kırılım ve ölçü kolonu bulunmalı.")
        return None
    prev = apply_filters(compare_df, {k: v for k, v in filters.items() if k in compare_df.columns})
    st.caption(f"{prev_name} (önceki) ile {cur_name} (şimdiki) kategori bazında karşılaştırılıyor. "
               "Filtreler iki dosyaya da uygulanır; tarih aralığı yalnızca şimdiki dosyaya uygulanır.")
    table = compare_periods(prev, data, cmp_dim, measure, agg=agg)
    fig = go.Figure(go.Bar(
        x=table["fark"].fillna(0), y=table[cmp_dim].astype(str), orientation="h",
        marker_color=["#059669" if (v or 0) >= 0 else "#dc2626" for v in table["fark"]],
        text=[("yeni" if d == "yeni" else "kayboldu" if d == "kayboldu" else (f"{p:+.1f}%" if p == p else "—"))
              for d, p in zip(table["durum"], table["değişim %"], strict=False)],
        textposition="outside", cliponaxis=False))
    st.plotly_chart(_style(fig, max(260, 34 * len(table) + 100), f"Fark: {cur_name} − {prev_name}")
                    .update_yaxes(autorange="reversed", automargin=True), use_container_width=True)
    st.dataframe(table, hide_index=True, use_container_width=True)
    return {"dim": cmp_dim, "prev_label": prev_name, "cur_label": cur_name, "table": table}


def _tab_pivot(data, cats, measure, agg) -> None:
    if not cats:
        st.info("Pivot için kategori kolonu gerekir.")
        return
    p1, p2 = st.columns(2)
    row_col = p1.selectbox("Satırlar", cats, key="pv_rows")
    col_col = p2.selectbox("Sütunlar", [NONE, *[c for c in cats if c != row_col]], key="pv_cols")
    table = pivot(data, row_col, None if col_col == NONE else col_col, measure, agg=agg)
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("Pivot tabloyu CSV indir", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name="pivot.csv", mime="text/csv", key="dl_pivot")


def _tab_distribution(data, measure) -> None:
    ds = distribution_stats(data[measure])
    if not ds.get("n"):
        st.info("Dağılım için dolu değer yok.")
        return
    fig = go.Figure(go.Histogram(x=pd.to_numeric(data[measure], errors="coerce").dropna(), nbinsx=30,
                                 marker_color=PALETTE[1]))
    st.plotly_chart(_style(fig, 320, f"{measure} dağılımı"), use_container_width=True)
    st.dataframe(pd.DataFrame([dict(ds)]).T.rename(columns={0: "değer"}), use_container_width=True)


def _tab_data(data) -> None:
    st.caption(f"{len(data):,} satır (filtreli)".replace(",", "."))
    st.dataframe(data.head(500), use_container_width=True)
    st.download_button("Filtreli veriyi CSV indir", data.to_csv(index=False).encode("utf-8-sig"),
                       file_name="filtreli_veri.csv", mime="text/csv", key="dl_csv")


def _summary_top(data, dims, measure, agg):
    """Özet için en büyük kategori; yalnızca toplanabilir ölçülerde (pay anlamlıdır)."""
    if not (dims and is_additive(agg) and len(data)):
        return None
    bd1 = breakdown(data, dims[0], measure, agg=agg, top=1)
    if not len(bd1):
        return None
    return str(bd1[dims[0]].iloc[0]), float(bd1["pay %"].iloc[0])


def section_dashboard(clean: pd.DataFrame, ns: str, stats: dict, ctx: dict) -> dict:
    st.header("3. Dashboard")
    clean, counted = with_count_measure(clean)
    if counted:
        st.info("Veride sayısal bir kolon yok; her satır bir kayıt sayılarak 'kayit_sayisi' ölçüsü kullanılıyor.")
    numeric, dates, cats = _columns(clean)
    pending = state.take_pending_config()
    if pending is not None:
        state.apply_dash_config(pending, cats, ns)
        st.success("Şablonun dashboard ayarı uygulandı.")
    _config_box(cats, ns)
    ctl = _controls(numeric, dates, cats)
    measure, agg, dims = ctl["measure"], ctl["agg"], ctl["dims"]
    dcol = None if ctl["date_col"] == NONE else ctl["date_col"]

    data, filters = _filter_data(clean, dcol, ctl["filter_cols"])
    additive = is_additive(agg)
    t = trend(data, dcol, measure, agg=agg, period=ctl["period"]) if dcol else None
    partial = bool(dcol) and last_period_partial(data, dcol, ctl["period"])
    t_full = drop_partial_last(t, data, dcol, ctl["period"]) if t is not None else None
    change = change_last(t_full) if t_full is not None else None

    _kpi_row(data, measure, agg, change)
    notes_box = st.container()
    formulas, results = _formulas(data, ns)

    compare_df = ctx.get("compare_df")
    labels = ["Trend", "Kırılım ve Pareto", "Hedef"]
    if compare_df is not None:
        labels.append("Karşılaştırma")
    labels += ["Pivot", "Dağılım", "Veri"]
    tabs = dict(zip(labels, st.tabs(labels), strict=True))
    with tabs["Trend"]:
        _tab_trend(data, t, dcol, measure, agg, ctl["period"], partial)
    with tabs["Kırılım ve Pareto"]:
        _tab_breakdown(data, dims, measure, agg, additive)
    with tabs["Hedef"]:
        targets_df, targets = _tab_target(data, dims, measure, agg, ns)
    compare_state = None
    if compare_df is not None:
        with tabs["Karşılaştırma"]:
            compare_state = _tab_compare(compare_df, data, dims, measure, agg, filters,
                                         ctx.get("prev_name", "Önceki"), ctx.get("cur_name", "Şimdiki"))
    with tabs["Pivot"]:
        _tab_pivot(data, cats, measure, agg)
    with tabs["Dağılım"]:
        _tab_distribution(data, measure)
    with tabs["Veri"]:
        _tab_data(data)

    first = dims[0] if dims else None
    notes = applied_notes(
        excluded=stats.get("excluded", 0), filters=filters, partial=partial, additive=additive, agg=agg,
        compare_name=ctx.get("prev_name") if compare_state else None, targets=len(targets),
        thin=thin_categories(data, first) if first else None)
    with notes_box.container(border=True):
        st.markdown("**Neler uygulandı**")
        for line in notes:
            st.markdown(f"- {line}")
        if not notes:
            st.caption("Hariç tutma, filtre, eksik dönem ya da uyarı yok; veri olduğu gibi kullanıldı.")

    summary = executive_summary(measure, agg, kpi(data, measure, agg), fmt, change,
                                _summary_top(data, dims, measure, agg), partial, first)
    cfg_out = {"measure": measure, "agg": agg, "date_col": ctl["date_col"], "period": ctl["period"], "dims": dims,
               "filter_cols": ctl["filter_cols"], "top_n": st.session_state.get("dash_topn", 10),
               "formulas": formulas, "targets": targets}
    st.download_button("Dashboard ayarını kaydet (.json)", dashboard_config_to_json(cfg_out).encode("utf-8"),
                       file_name="dashboard_ayari.json", mime="application/json", key=f"dcfg_dl_{ns}")
    return {"data": data, "measure": measure, "agg": agg, "date": dcol, "dims": dims, "period": ctl["period"],
            "formulas": formulas, "kpi_results": results, "trend": t, "summary": summary, "notes": notes,
            "partial": partial, "targets_df": targets_df, "compare": compare_state, "config": cfg_out}
