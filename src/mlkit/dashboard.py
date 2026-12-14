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


def filter_dates(df: pd.DataFrame, date_col: str, start, end) -> pd.DataFrame:
    """Tarih aralığı filtresi (her iki uç dahil). Tarih okunamayan satırlar bu filtrede elenir."""
    d = pd.to_datetime(df[date_col], errors="coerce")
    mask = d.notna()
    if start is not None:
        mask &= d >= pd.Timestamp(start)
    if end is not None:
        mask &= d <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    return df[mask]


def change_last(t: pd.DataFrame) -> tuple[float, float, float] | None:
    """Trend tablosunun son iki değeri: (son, önceki, yüzde değişim). Yetersizse None."""
    v = t["değer"].dropna().to_numpy(dtype=float) if len(t) else []
    if len(v) < 2 or v[-2] == 0:
        return None
    return float(v[-1]), float(v[-2]), float((v[-1] - v[-2]) / abs(v[-2]) * 100)


def breakdown_grouped(df: pd.DataFrame, dim: str, measure: str, agg: str = "toplam", top: int = 10) -> pd.DataFrame:
    """İlk 'top' kategori ayrı, kalanı 'Diğer' olarak toplanır. Böylece toplam her zaman doğru kalır."""
    full = breakdown(df, dim, measure, agg=agg, top=10**9)
    if len(full) <= top:
        return full
    head = full.iloc[:top].copy()
    rest = full.iloc[top:]
    other = {dim: f"Diğer ({len(rest)})", "değer": rest["değer"].sum(), "pay %": round(rest["pay %"].sum(), 1)}
    return pd.concat([head, pd.DataFrame([other])], ignore_index=True)


def monthly_table(df: pd.DataFrame, date_col: str, measure: str, dim: str | None = None) -> pd.DataFrame:
    """Etkileşimli rapor için: ay × kategori toplamları (toplam ve adet). Kategori yoksa 'Tümü'."""
    d = df[[date_col, measure] + ([dim] if dim else [])].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[measure] = pd.to_numeric(d[measure], errors="coerce")
    d = d.dropna(subset=[date_col])
    d["kategori"] = d[dim].astype(str) if dim else "Tümü"
    g = d.groupby([pd.Grouper(key=date_col, freq="MS"), "kategori"])[measure]
    out = pd.DataFrame({"toplam": g.sum(min_count=1), "adet": g.count()}).reset_index()
    out["dönem"] = out[date_col].dt.strftime("%Y-%m")
    return out[["dönem", "kategori", "toplam", "adet"]].fillna({"toplam": 0.0})
