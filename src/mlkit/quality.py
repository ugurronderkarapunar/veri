"""Veri kalite puanı (0–100). Her ceza, nedeniyle birlikte döner; böylece puan şeffaftır."""
from __future__ import annotations

import pandas as pd

from .profile import outlier_share


def quality_score(clean: pd.DataFrame, total_raw: int, dropped: int, unparsed: int) -> tuple[int, list[str]]:
    reasons: list[str] = []
    score = 100.0
    if len(clean.columns):
        miss = float(clean.isna().mean().mean())
        pen = min(40.0, miss * 200)
        if pen >= 1:
            score -= pen
            reasons.append(f"Boş değerler ortalama %{miss * 100:.1f} (−{pen:.0f})")
    nums = list(clean.select_dtypes("number").columns)
    if nums:
        out = sum(outlier_share(clean[c]) for c in nums) / len(nums)
        pen = min(20.0, out * 200)
        if pen >= 1:
            score -= pen
            reasons.append(f"Aykırı değerler ortalama %{out * 100:.1f} (−{pen:.0f})")
    if total_raw > 0:
        dup = min(20.0, dropped / total_raw * 200)
        if dup >= 1:
            score -= dup
            reasons.append(f"{dropped} satır silindi (boş ya da tekrar) (−{dup:.0f})")
        bad = min(20.0, unparsed / total_raw * 200)
        if bad >= 1:
            score -= bad
            reasons.append(f"{unparsed} değer okunamadı (−{bad:.0f})")
    return max(0, round(score)), reasons
