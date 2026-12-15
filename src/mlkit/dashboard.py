"""Dashboard hesapları: filtreler, KPI'lar, zaman trendi, kategori kırılımı. Saf fonksiyonlar (grafik çizmez)."""
from __future__ import annotations

import pandas as pd

ADDITIVE_AGGS = ("toplam", "adet")


def is_additive(agg: str) -> bool:
    """Toplam ve adet, kategoriler arasında toplanabilir; ortalama ve medyan toplanamaz."""
    return agg in ADDITIVE_AGGS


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
    # Pay yalnızca toplanabilir ölçülerde anlamlı (toplam, adet). Ortalama/medyan için pay hesaplanmaz.
    out["pay %"] = (out["değer"] / total * 100).round(1) if (total and is_additive(agg)) else float("nan")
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
    rest_cats = full.iloc[top:][dim].tolist()
    # "Diğer" değeri, kalan kategorilerin satırlarından aynı toplama ile hesaplanır.
    # Ortalama/medyan için değerlerin toplamı yanlış olurdu.
    keys = df[dim].astype(object).where(df[dim].notna(), "(boş)").astype(str)
    rest_rows = pd.to_numeric(df.loc[keys.isin(rest_cats), measure], errors="coerce")
    if agg == "adet":
        value = float(rest_rows.count())
    else:
        value = float(rest_rows.agg(AGGS[agg])) if rest_rows.notna().any() else float("nan")
    share = round(full.iloc[top:]["pay %"].sum(), 1) if is_additive(agg) else float("nan")
    other = {dim: f"Diğer ({len(rest_cats)})", "değer": value, "pay %": share}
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


def yoy_table(df: pd.DataFrame, date_col: str, measure: str, agg: str = "toplam") -> pd.DataFrame:
    """Yıllık karşılaştırma: her ay için bu yıl ve geçen yıl aynı ayın değeri, yüzde fark."""
    t = trend(df, date_col, measure, agg=agg, period="ay").dropna()
    if t.empty:
        return pd.DataFrame(columns=["ay", "bu yıl", "geçen yıl", "fark %"])
    values = {pd.Timestamp(d): float(v) for d, v in zip(t["dönem"], t["değer"], strict=True)}
    rows = []
    for d, v in values.items():
        prev = values.get(d - pd.DateOffset(years=1))
        pct = (v - prev) / abs(prev) * 100 if prev not in (None, 0) else None
        rows.append({"ay": d.strftime("%Y-%m"), "bu yıl": v, "geçen yıl": prev, "fark %": None if pct is None else round(pct, 1)})
    return pd.DataFrame(rows)


def pareto(df: pd.DataFrame, dim: str, measure: str, agg: str = "toplam") -> tuple[pd.DataFrame, int]:
    """Kategorilerin kümülatif payı. Döner: (tablo, toplamın %80'ine ulaşmak için gereken kategori sayısı)."""
    full = breakdown(df, dim, measure, agg=agg, top=10**9)
    if full.empty or not is_additive(agg):
        # Ortalama/medyanın kümülatif toplamı anlamsız: Pareto yalnızca toplam ve adet için hesaplanır.
        return full.assign(**{"kümülatif %": float("nan")}), 0
    full = full.copy()
    full["kümülatif %"] = full["pay %"].cumsum().round(1)
    needed = int((full["kümülatif %"].shift(fill_value=0) < 80).sum())
    return full, needed


def pivot(df: pd.DataFrame, rows: str, cols: str | None, measure: str, agg: str = "toplam") -> pd.DataFrame:
    """Çapraz tablo. Satır ve sütun toplamları (genel toplam) dahil edilir."""
    func = {"toplam": "sum", "ortalama": "mean", "adet": "count", "medyan": "median", "en yüksek": "max"}[agg]
    d = df.copy()
    d[measure] = pd.to_numeric(d[measure], errors="coerce")
    d[rows] = d[rows].astype(object).where(d[rows].notna(), "(boş)").astype(str)
    if cols:
        d[cols] = d[cols].astype(object).where(d[cols].notna(), "(boş)").astype(str)
        table = pd.pivot_table(d, index=rows, columns=cols, values=measure, aggfunc=func, margins=True,
                               margins_name="Genel toplam", fill_value=0)
        table.columns = [str(c) for c in table.columns]
    else:
        table = pd.pivot_table(d, index=rows, values=measure, aggfunc=func, margins=True,
                               margins_name="Genel toplam", fill_value=0)
    return table.reset_index()


def distribution_stats(series: pd.Series) -> dict:
    """Bir sayısal kolonun özet istatistikleri (boşlar hariç)."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {"n": 0}
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75]).to_list()
    return {"n": int(s.size), "min": float(s.min()), "q1": float(q1), "medyan": float(med), "q3": float(q3),
            "maks": float(s.max()), "ortalama": float(s.mean()), "std": float(s.std(ddof=1)) if s.size > 1 else 0.0}


def kpi_formulas(df: pd.DataFrame, formulas: dict[str, str]) -> dict[str, tuple[float | None, str]]:
    """Kullanıcı tanımlı KPI'lar. Her sayısal kolonun TOPLAMI bir değişkendir: 'tutar_tl / adet' toplam tutarın
    toplam adede oranıdır (ağırlıklı ortalama). Döner: ad -> (değer, hata metni ya da '')."""
    from .safe_expr import eval_expression

    agg = pd.DataFrame([{c: pd.to_numeric(df[c], errors="coerce").sum()
                         for c in df.select_dtypes("number").columns}])
    out: dict[str, tuple[float | None, str]] = {}
    for name, expr in formulas.items():
        try:
            value = float(eval_expression(expr, agg).iloc[0])
            out[name] = (None, "sonuç hesaplanamadı (bölen 0 ya da boş)") if value != value else (value, "")
        except Exception as exc:  # kullanıcı ifadesi; hata metni gösterilir
            out[name] = (None, str(exc))
    return out


DASH_FIELDS = ("measure", "agg", "date_col", "period", "dims", "filter_cols", "top_n", "formulas")


def dashboard_config_to_json(cfg: dict) -> str:
    import json

    return json.dumps({k: cfg.get(k) for k in DASH_FIELDS}, ensure_ascii=False, indent=2)


def dashboard_config_from_json(text: str) -> dict:
    """Kayıtlı dashboard ayarı. Bilinmeyen alan ya da yanlış tür varsa ValueError verir."""
    import json

    try:
        d = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dashboard ayarı geçerli JSON değil: {exc.msg}") from exc
    if not isinstance(d, dict):
        raise ValueError("Dashboard ayarı bir nesne (sözlük) olmalı.")
    unknown = sorted(set(d) - set(DASH_FIELDS))
    if unknown:
        raise ValueError(f"Bilinmeyen dashboard alanları: {', '.join(unknown)}")
    types = {"measure": str, "agg": str, "date_col": str, "period": str, "dims": list, "top_n": int,
             "filter_cols": list, "formulas": dict}
    for key, typ in types.items():
        if key in d and d[key] is not None and not isinstance(d[key], typ):
            raise ValueError(f"'{key}' alanı {typ.__name__} türünde olmalı.")
    return d


COUNT_MEASURE = "kayit_sayisi"


def with_count_measure(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Sayısal kolon yoksa (ör. her satır bir izin kaydı) her satırı 1 sayan bir ölçü ekler.
    Dönüş: (veri, eklendi_mi). Sayısal kolon varsa veri değişmeden döner."""
    numeric = [c for c in df.select_dtypes("number").columns if df[c].notna().any()]
    if numeric:
        return df, False
    out = df.copy()
    out[COUNT_MEASURE] = 1
    return out, True
