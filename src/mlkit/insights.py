"""Otomatik içgörü: dashboard'a bakıp Türkçe cümleler üretir. Yalnızca ölçülebilen şeyleri söyler."""
from __future__ import annotations

import pandas as pd

from .dashboard import breakdown, trend
from .profile import outlier_share

DOMINANT_SHARE = 0.5     # tek kategori toplamın yarısından fazlaysa dikkat
SPIKE_RATIO = 1.5        # bir dönem medyanın bu katını aşarsa "sıra dışı" say
OUTLIER_CAUTION = 0.05


def auto_insights(df: pd.DataFrame, measure: str, dim: str | None = None, date_col: str | None = None,
                  agg: str = "toplam") -> list[str]:
    out: list[str] = []
    values = pd.to_numeric(df[measure], errors="coerce")
    missing = float(values.isna().mean()) if len(values) else 0.0
    if missing > 0:
        out.append(f"'{measure}' değerlerinin %{missing * 100:.0f}'i boş. Toplamlar yalnızca dolu satırlara göre hesaplandı.")
    share_out = outlier_share(values)
    if share_out >= OUTLIER_CAUTION:
        out.append(f"'{measure}' değerlerinin %{share_out * 100:.0f}'i aşırı uç değer. Ortalama bunlardan etkilenmiş olabilir; medyana da bakın.")
    if dim and df[dim].nunique(dropna=True) > 1:
        table = breakdown(df, dim, measure, agg=agg, top=len(df))
        if len(table):
            top = table.iloc[0]
            out.append(f"En büyük pay '{top[dim]}': toplamın %{top['pay %']:.0f}'i.")
            if top["pay %"] / 100 >= DOMINANT_SHARE:
                out.append(f"'{top[dim]}' tek başına toplamın yarısından fazlası. Bu kategoriye bağımlılık riski var.")
            if len(table) > 1:
                low = table.iloc[-1]
                out.append(f"En küçük pay '{low[dim]}': %{low['pay %']:.1f}.")
    if date_col:
        t = trend(df, date_col, measure, agg=agg, period="ay").dropna()
        dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
        partial = False
        if len(t) >= 1 and len(dates):
            last_start = t.iloc[-1]["dönem"]
            period_end = last_start + pd.offsets.MonthBegin(1)
            # Son ay veriye tam yetişmiyorsa (veri ayın ortasında biter) o ay karşılaştırmaya girmez.
            partial = dates.max() < period_end - pd.Timedelta(days=1)
            if partial:
                t = t.iloc[:-1]
                out.append(f"Son ay ({last_start:%Y-%m}) eksik görünüyor; karşılaştırma bu ay dışında yapıldı.")
        if len(t) >= 3:
            last, prev = t.iloc[-1]["değer"], t.iloc[-2]["değer"]
            if prev:
                change = (last - prev) / abs(prev) * 100
                direction = "arttı" if change >= 0 else "azaldı"
                out.append(f"Son tam dönem ({t.iloc[-1]['dönem']:%Y-%m}) öncekine göre %{abs(change):.1f} {direction}.")
            med = t["değer"].median()
            spikes = t[(t["değer"] > med * SPIKE_RATIO) & (med > 0)] if med > 0 else t.iloc[0:0]
            if len(spikes):
                out.append(f"{len(spikes)} dönem medyanın {SPIKE_RATIO:g} katından yüksek. En yüksek: "
                           f"{spikes.loc[spikes['değer'].idxmax(), 'dönem']:%Y-%m}.")
    if not out:
        out.append("Belirgin bir olağan dışılık bulunamadı.")
    return out
