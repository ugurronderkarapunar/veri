"""Metin sayı, tarih ayrıştırma. Ayırıcı tercihi (locale) açıkça verilir."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_NOISE = re.compile(r"TL|TRY|USD|EUR|[\s\u00a0%₺$€£]")
_NUMBER = re.compile(r"[+-]?\d[\d.,]*")
_DATE = re.compile(r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?\s*$")
VALID_LOCALES = ("tr", "en")


def parse_number(value, locale: str = "tr") -> float:
    """'1.234,56' (tr) → 1234.56 ; '1.234' (tr) → 1234 ; '1,234.5' (en) → 1234.5 ; '%15' → 15 ; '₺1.200' (tr) → 1200.
    Olmazsa NaN. tr: nokta binlik, virgül ondalıktır. en: virgül binlik, nokta ondalıktır."""
    if locale not in VALID_LOCALES:
        raise ValueError(f"Geçersiz locale: {locale}")
    if isinstance(value, (bool, np.bool_)):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return np.nan
    s = _NOISE.sub("", str(value).strip())
    if not _NUMBER.fullmatch(s):
        return np.nan
    if locale == "tr":
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def looks_numeric_text(series: pd.Series, locale: str = "tr", min_share: float = 0.9) -> bool:
    """Metin kolonunun değerlerinin en az min_share'i sayıya çevrilebiliyorsa True."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return False
    nn = series.dropna().astype(str)
    if nn.nunique() <= 2 or nn.empty:
        return False
    return nn.map(lambda v: parse_number(v, locale)).notna().mean() >= min_share


def looks_date(series: pd.Series, min_share: float = 0.9) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series):
        return False
    nn = series.dropna().astype(str)
    return len(nn) > 0 and nn.str.match(_DATE).mean() >= min_share


def parse_dates(series: pd.Series) -> pd.Series:
    """ISO (2025-01-31) dışında gün önce varsayılır (31.01.2025)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    nn = series.dropna().astype(str)
    iso = len(nn) == 0 or nn.str.match(r"^\s*\d{4}").mean() >= 0.5
    return pd.to_datetime(series, errors="coerce", dayfirst=not iso)


def to_number_series(series: pd.Series) -> pd.Series:
    """Sayısal kolon: sayı tipiyse olduğu gibi; metinse ve çoğu değer virgül içeriyorsa Türkçe biçim
    ('1.234,5'); aksi halde standart sayı çevirimi. Nokta ondalık metinleri yanlışlıkla binliğe çevrilmez."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    non_null = series.dropna().astype(str)
    if len(non_null) and non_null.str.contains(",").mean() >= 0.5:
        return series.map(parse_number).astype(float)
    return pd.to_numeric(series, errors="coerce")
