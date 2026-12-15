"""mlkit · Veri analistliği paneli. Çalıştırma (proje kökünden):  streamlit run app.py

Sekmeler: 1 Veri ve standartlaştırma → 2 Kalite → 3 Dashboard → 4 İçgörü ve dışa aktarma.
Bölümler src/mlkit/ui/ paketinde. Veri yalnızca kendi oturumunda tutulur."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

from mlkit.guide import GLOSSARY  # noqa: E402
from mlkit.loading import TableLoadError  # noqa: E402
from mlkit.quality import quality_score  # noqa: E402
from mlkit.ui import state  # noqa: E402
from mlkit.ui.dashboard_ui import section_dashboard  # noqa: E402
from mlkit.ui.export_ui import section_export, section_insights  # noqa: E402
from mlkit.ui.helpers import fmt_int  # noqa: E402
from mlkit.ui.quality_ui import section_quality  # noqa: E402
from mlkit.ui.sidebar import cached_read, cached_standardize, load_source, render_sidebar  # noqa: E402
from mlkit.ui.standardize_ui import section_standardize  # noqa: E402
from mlkit.ui.theme import THEME_CSS  # noqa: E402

HERO = (
    "<div class='hero'>"
    "<div class='kicker'>Veri analistliği paneli</div>"
    "<div class='title'>Veriyi yükleyin, dashboard'a dönüşsün</div>"
    "<div class='lead'>Dosya standartlaştırılır, kalitesi puanlanır; dashboard, Pareto, yıllık ve dönem "
    "karşılaştırması, hedef gerçekleşme hazırlanır. Özet ve uyarılar yanıltıcı yorumları önler.</div>"
    "<div class='chips'><span class='chip'>1 · Standartlaştırma</span><span class='chip'>2 · Kalite</span>"
    "<span class='chip'>3 · Dashboard</span><span class='chip'>4 · İçgörü</span>"
    "<span class='chip'>5 · Dışa aktarma</span></div></div>")


def _strip(name: str, rows: int, cols: int, score: int) -> str:
    tone = "score-good" if score >= 85 else "score-mid" if score >= 60 else "score-bad"
    return (f"<div class='strip'><span class='name'>{name}</span>"
            f"<span class='meta'>{fmt_int(rows)} satır · {cols} kolon</span>"
            f"<span class='badge {tone}'>Kalite {score}/100</span></div>")


def _glossary() -> None:
    with st.expander("Terimler sözlüğü"):
        for term, desc in GLOSSARY.items():
            st.markdown(f"**{term}:** {desc}")


def _compare_frame(choice, rules_json: str):
    """İkinci dönem dosyası, ilk dosyayla aynı kurallarla standartlaştırılır."""
    if choice.upload2 is None:
        return None
    try:
        raw2 = cached_read(choice.upload2.name, choice.upload2.getvalue(), None)
    except TableLoadError as exc:
        st.error(f"Karşılaştırma dosyası okunamadı: {exc}")
        return None
    compare_df, _, _ = cached_standardize(raw2, rules_json)
    return compare_df


def main() -> None:
    st.set_page_config(page_title="mlkit · Veri analistliği", layout="wide")
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    top = st.empty()
    choice = render_sidebar()
    if choice.source is None:
        top.markdown(HERO, unsafe_allow_html=True)
        _glossary()
        st.info("Soldan bir dosya yükleyin ya da örnek veriyi açın.")
        return

    ns = state.begin_source(choice.source)
    raw = load_source(choice)
    if raw is None:
        top.markdown(HERO, unsafe_allow_html=True)
        return
    name = "Örnek veri" if choice.use_sample else choice.upload.name
    tab1, tab2, tab3, tab4 = st.tabs(["1 · Veri ve standartlaştırma", "2 · Kalite", "3 · Dashboard",
                                       "4 · İçgörü ve dışa aktarma"])
    with tab1:
        st.subheader("Ham veri")
        with st.expander(f"Önizleme ({raw.shape[0]} satır × {raw.shape[1]} kolon)", expanded=False):
            st.dataframe(raw.head(30), use_container_width=True)
        clean, log, stats, rules = section_standardize(raw, ns)
    score, _ = quality_score(clean, stats["total"], stats["dropped"], stats["unparsed"])
    top.markdown(_strip(name, len(clean), len(clean.columns), score), unsafe_allow_html=True)
    with tab2:
        section_quality(clean, stats, rules)
    with tab3:
        compare_df = _compare_frame(choice, rules.to_json())
        ctx = {"compare_df": compare_df, "prev_name": choice.upload2.name if choice.upload2 else "Önceki",
               "cur_name": name}
        dash = section_dashboard(clean, ns, stats, ctx)
    with tab4:
        section_insights(dash)
        section_export(clean, dash, log, rules, stats)


main()
