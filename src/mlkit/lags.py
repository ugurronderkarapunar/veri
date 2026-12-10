"""Gecikme (lag) ve kayan ortalama özellikleri. Müşteri/ürün gibi bir kimlik bazında, GEÇMİŞE bakar.

Kural: her satır için yalnızca O SATIRDAN ÖNCEKİ değerler kullanılır (shift(1) ile).
Bu yüzden gelecek bilgisi sızmaz. Kullanım: veriyi bölmeden ÖNCE uygulayın; üretimde ise
yalnızca o anda bilinen geçmiş verilerle hesaplayın."""
from __future__ import annotations

import pandas as pd

from .parsing import parse_dates


def add_lags(df: pd.DataFrame, entity_col: str, time_col: str, value_cols: list[str],
             lags: tuple[int, ...] = (1,), windows: tuple[int, ...] = ()) -> pd.DataFrame:
    for c in [entity_col, time_col, *value_cols]:
        if c not in df.columns:
            raise ValueError(f"Kolon yok: {c}")
    if df.index.has_duplicates:
        raise ValueError("Satır indeksi benzersiz olmalı (df.reset_index() deneyin)")
    tmp = df.assign(__t=parse_dates(df[time_col]).to_numpy())
    ordered = tmp.sort_values([entity_col, "__t"], kind="stable")
    grouped = ordered.groupby(entity_col, sort=False)
    for c in value_cols:
        for k in lags:
            ordered[f"{c}_gecikme{k}"] = grouped[c].shift(k)
        for w in windows:
            ordered[f"{c}_ort{w}"] = grouped[c].transform(
                lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
    return ordered.drop(columns="__t").sort_index()
