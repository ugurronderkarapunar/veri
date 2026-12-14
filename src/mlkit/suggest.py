"""Eğitimden önce veri hazırlık önerileri ve eğitimden sonra düz dille karar özeti.

Her fonksiyon saf Python'dır (Streamlit bağımlılığı yok), bu yüzden doğrudan test edilebilir.
"""
from __future__ import annotations

import pandas as pd

MISSING_WARN = 0.4
HIGH_CARD = 50
SMALL_DATA = 500


def prep_suggestions(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(seviye, metin) listesi. Seviye: 'dikkat' ya da 'öneri'. Hedefe bağlı olmayan kontroller."""
    out: list[tuple[str, str]] = []
    n = len(df)
    if n < SMALL_DATA:
        out.append(("dikkat", f"Veri {n} satır. {SMALL_DATA} satırın altında sonuçlar kararsız olabilir."))
    for col in df.columns:
        s = df[col]
        nunique = s.nunique(dropna=True)
        missing = s.isna().mean()
        if missing >= MISSING_WARN:
            out.append(("dikkat", f"**{col}** değerlerinin %{missing * 100:.0f}'i boş. Doldurma mı, çıkarma mı, karar verin."))
        if nunique <= 1:
            out.append(("dikkat", f"**{col}** sabit (tek değer). Modele katkısı yok; çıkarın."))
            continue
        if n >= 20 and nunique == n and not pd.api.types.is_float_dtype(s):
            out.append(("öneri", f"**{col}** her satırda farklı (kimlik gibi). Modele girerse ezberlemeye yol açar; "
                                 "'Modele girmeyecek kolonlar'a ekleyin."))
        if not pd.api.types.is_numeric_dtype(s) and nunique > HIGH_CARD:
            out.append(("öneri", f"**{col}** {nunique} farklı kategori içeriyor. One-hot yerine hedef kodlama deneyin."))
    return out


def decision_summary(res) -> list[str]:
    """İkili sınıflandırma sonuçlarını iş diliyle özetler. Sayılar test verisinden gelir."""
    if res.problem_type != "binary":
        return []
    m = res.test_metrics
    lines = [
        f"Test verisinde gerçek pozitiflerin **%{m['recall'] * 100:.0f}**'i yakalandı.",
        f"Model 'pozitif' dediğinde bunun **%{m['precision'] * 100:.0f}**'i gerçekti.",
        f"Eşik **{res.threshold.threshold:.2f}** olarak, kaçırma maliyeti {res.config.fn_cost:g} ve "
        f"yanlış alarm maliyeti {res.config.fp_cost:g} girilerek seçildi.",
    ]
    if res.capacity is not None and len(res.capacity):
        sel = res.capacity[res.capacity["kapasite"] == "%10"]
        row = sel.iloc[0] if len(sel) else res.capacity.iloc[-1]
        lines.append(
            f"En riskli **{row['kapasite']}** satır incelenirse pozitiflerin **%{row['recall'] * 100:.0f}**'i "
            f"yakalanır (taban orana göre {row['lift']} kat). Kapasiteniz sınırlıysa bu rakam eşikten daha önemlidir.")
    return lines
