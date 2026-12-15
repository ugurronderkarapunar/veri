"""2. sekme: veri kalitesi puanı, doğrulama bulguları ve kolon profili."""
from __future__ import annotations

import streamlit as st

from mlkit.analysis import validation_findings
from mlkit.privacy import pii_findings
from mlkit.profile import profile
from mlkit.quality import quality_score


def section_quality(clean, stats: dict, rules) -> None:
    st.header("2. Veri kalitesi")
    score, reasons = quality_score(clean, stats["total"], stats["dropped"], stats["unparsed"])
    tone = "score-good" if score >= 85 else "score-mid" if score >= 60 else "score-bad"
    prof = profile(clean)
    prof["açıklama"] = prof["kolon"].map(lambda c: rules.descriptions.get(c, ""))
    worst = prof.sort_values("boş %", ascending=False).head(1)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='pct-card'><div class='cap'>Veri kalite puanı</div>"
                f"<div class='score {tone}'>{score}<span style='font-size:1rem'>/100</span></div></div>",
                unsafe_allow_html=True)
    c2.metric("Satır", f"{len(clean):,}".replace(",", "."))
    c3.metric("Kolon", len(clean.columns))
    c4.metric("En çok boş kolon", f"{worst['kolon'].iloc[0]} (%{worst['boş %'].iloc[0]:.0f})" if len(worst) else "—")
    if stats.get("excluded"):
        st.info(f"{stats['excluded']} satır hariç tutma kuralıyla çıkarıldı. Kalite puanı bu satırları saymaz.")
    if reasons:
        st.markdown("**Puandan düşen nedenler:**")
        for r in reasons:
            st.markdown(f"- {r}")
    else:
        st.success("Puanı düşüren bir neden bulunmadı.")
    findings = validation_findings(clean, list(clean.select_dtypes("number").columns))
    if findings:
        st.subheader("Doğrulama bulguları")
        for level, msg in findings:
            (st.warning if level == "uyarı" else st.info)(msg)
    st.subheader("Kolon profili")
    st.dataframe(prof, hide_index=True, use_container_width=True)
    pii = pii_findings(clean)
    if pii:
        st.warning("Kişisel veri (KVKK) olabilecek kolonlar bulundu: "
                   + "; ".join(f"**{c}** ({why})" for c, why in pii))
        st.caption("Bu kolonları takma adla maskelemek için 1. sekmedeki 'KVKK maskesi' seçimini kullanın.")
