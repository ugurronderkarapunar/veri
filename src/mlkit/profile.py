"""Veri profili: her kolon için boş değer oranı ve aykırı değer oranı (IQR kuralı).

Aykırı değer: Q1 - 1.5·IQR altında ya da Q3 + 1.5·IQR üstünde kalan sayısal değer.
Kararlar (kırpma, doldurma) bu profile göre planlayıcıda verilir; profil yalnızca bilgi verir."""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTLIER_CAUTION = 0.05      # aykırı oranı bu değerin üstündeyse kırpma önerilir
MISSING_CAUTION = 0.30      # boş oranı bu değerin üstündeyse kolon dikkat ister


def outlier_share(s: pd.Series) -> float:
    """Sayısal bir kolonda IQR kuralına göre aykırı değerlerin oranı (boşlar hariç)."""
    v = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
    if len(v) < 4:
        return 0.0
    q1, q3 = np.percentile(v, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return float(np.mean((v < lo) | (v > hi)))


def profile(df: pd.DataFrame, target: str | None = None) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        numeric = pd.api.types.is_numeric_dtype(s)
        out = outlier_share(s) if numeric else np.nan
        miss = float(s.isna().mean())
        note = []
        if miss > MISSING_CAUTION:
            note.append("çok boş")
        if numeric and out >= OUTLIER_CAUTION:
            note.append("aykırı değer yoğun")
        if col == target:
            note.append("hedef")
        rows.append({"kolon": col, "tür": "sayısal" if numeric else "metin/kategori",
                     "boş %": round(miss * 100, 1),
                     "aykırı %": round(out * 100, 1) if numeric else None,
                     "not": ", ".join(note)})
    return pd.DataFrame(rows)


def outlier_features(df: pd.DataFrame, target: str, exclude: set[str] | None = None) -> list[str]:
    """Aykırı değer oranı eşiği aşan sayısal özellik kolonları."""
    skip = (exclude or set()) | {target}
    return [c for c in df.select_dtypes("number").columns
            if c not in skip and outlier_share(df[c]) >= OUTLIER_CAUTION]


def missing_features(df: pd.DataFrame, target: str, exclude: set[str] | None = None) -> list[tuple[str, float]]:
    """Boş değeri olan özellik kolonları, en boştan."""
    skip = (exclude or set()) | {target}
    out = [(c, float(df[c].isna().mean())) for c in df.columns if c not in skip and df[c].isna().any()]
    return sorted(out, key=lambda t: -t[1])
