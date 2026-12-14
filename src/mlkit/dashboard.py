"""Dashboard hesapları: filtreler, KPI'lar, zaman trendi, kategori kırılımı. Saf fonksiyonlar (grafik çizmez)."""
from __future__ import annotations

import pandas as pd

AGGS = {"toplam": "sum", "ortalama": "mean", "adet": "count", "medyan": "median", "en yüksek": "max"}
PERIODS = {"gün": "D", "hafta": "W-MON", "ay": "MS", "çeyrek": "QS", "yıl": "YS"}


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """filters: kolon -> seçilen değerler (liste) ya da (alt, üst) aralığı (sayı ya da tarih)."""
    out = df
    for col, value in filters.items():
        if col not in out.columns or value is None:
            continue
        if isinstance(value, tuple) and len(value) == 2:
            lo, hi = value
            out = out[(out[col] >= lo) & (out[col] <= hi)]
        elif isinstance(value, (list, tuple, set)):
            if len(value) == 0:
                continue
            out = out[out[col].isin(list(value))]
    return out


def kpi(df: pd.DataFrame, measure: str, agg: str = "toplam") -> float:
    s = pd.to_numeric(df[measure], errors="coerce")
    if agg == "adet":
        return float(s.count())
    if agg not in AGGS:
        raise ValueError(f"Bilinmeyen toplama: {agg}. Seçenekler: {list(AGGS)}")
    value = getattr(s, AGGS[agg])() if s.count() else float("nan")
    return float(value)


def trend(df: pd.DataFrame, date_col: str, measure: str, agg: str = "toplam", period: str = "ay") -> pd.DataFrame:
    """Zaman trendi. Dönem başına toplam/ortalama. Tarih okunamayan satırlar atlanır."""
    if period not in PERIODS:
        raise ValueError(f"Dönem seçenekleri: {list(PERIODS)}")
    d = df[[date_col, measure]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[measure] = pd.to_numeric(d[measure], errors="coerce")
    d = d.dropna(subset=[date_col])
    if d.empty:
        return pd.DataFrame(columns=["dönem", "değer"])
    grouped = d.set_index(date_col)[measure].resample(PERIODS[period])
    func = "count" if agg == "adet" else AGGS[agg]
    s = getattr(grouped, func)()
    return pd.DataFrame({"dönem": s.index, "değer": s.values})


def breakdown(df: pd.DataFrame, dim: str, measure: str, agg: str = "toplam", top: int = 15) -> pd.DataFrame:
    """Kategoriye göre kırılım. 'pay %' toplam içindeki payı (toplam tabanlı değerlerde anlamlı)."""
    d = df[[dim, measure]].copy()
    d[measure] = pd.to_numeric(d[measure], errors="coerce")
    d[dim] = d[dim].astype(object).where(d[dim].notna(), "(boş)").astype(str)
    if agg == "adet":
        g = d.groupby(dim)[measure].count()
    else:
        g = d.groupby(dim)[measure].agg(AGGS[agg])
    g = g.sort_values(ascending=False)
    total = g.sum()
    out = pd.DataFrame({dim: g.index, "değer": g.values})
    out["pay %"] = (out["değer"] / total * 100).round(1) if total else 0.0
    return out.head(top).reset_index(drop=True)
