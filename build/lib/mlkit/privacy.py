"""Kişisel veri (KVKK) ön taraması. Yalnızca uyarı verir, veriyi değiştirmez veya silmez."""
from __future__ import annotations

import re

import pandas as pd

_NAME_HINTS = ("tckn", "tc_kimlik", "kimlik", "telefon", "phone", "tel", "email", "eposta", "e_posta",
               "mail", "ad_soyad", "adsoyad", "iban", "kart", "card")
_PATTERNS = {
    "TC kimlik no (11 hane)": re.compile(r"^\d{11}$"),
    "e-posta adresi": re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$"),
    "telefon numarası": re.compile(r"^(\+?90|0)?\s?5\d{2}[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}$"),
    "IBAN": re.compile(r"^TR\d{24}$", re.IGNORECASE),
}


def pii_findings(df: pd.DataFrame, sample: int = 2000, min_share: float = 0.5) -> list[tuple[str, str]]:
    """(kolon, neden) listesi. Kolon adı ipucu veya değerlerin en az %50'si kalıba uyuyorsa işaretlenir."""
    out: list[tuple[str, str]] = []
    for col in df.columns:
        name = str(col).lower().replace("-", "_").replace(" ", "_")
        if any(h in name for h in _NAME_HINTS):
            out.append((str(col), "kolon adı kişisel veri olabileceğini gösteriyor"))
            continue
        values = df[col].dropna().astype(str).head(sample)
        if values.empty:
            continue
        for label, pat in _PATTERNS.items():
            share = values.str.strip().str.match(pat).mean()
            if share >= min_share:
                out.append((str(col), f"değerlerin %{share * 100:.0f}'i {label} biçiminde"))
                break
    return out
