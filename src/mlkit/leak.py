"""Sızıntı adayları: tek başına hedefi neredeyse kusursuz ayıran sayısal kolonlar (yalnızca ikili hedef)."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

LEAK_AUC = 0.99


def _positive_mask(y: pd.Series) -> pd.Series:
    classes = sorted(pd.unique(y), key=str)
    return (y == classes[-1]).astype(int)


def single_column_auc(x: pd.Series, y: pd.Series) -> float:
    """Tek kolonun hedefi ayırma gücü, 0.5-1.0 arasında (yön önemsiz)."""
    pair = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": y}).dropna()
    if len(pair) < 30 or pair["y"].nunique() < 2:
        return 0.5
    auc = roc_auc_score(_positive_mask(pair["y"]), pair["x"])
    return float(max(auc, 1 - auc))


def leak_candidates(df: pd.DataFrame, target: str, exclude: set[str] | None = None,
                    threshold: float = LEAK_AUC) -> list[tuple[str, float]]:
    """(kolon, AUC) listesi, en güçlüden zayıfa. Yalnızca ikili hedefte ve sayısal kolonlarda."""
    y = df[target].dropna()
    if y.nunique() != 2:
        return []
    skip = (exclude or set()) | {target}
    out = []
    for col in df.select_dtypes("number").columns:
        if col in skip:
            continue
        a = single_column_auc(df[col], df[target])
        if a >= threshold:
            out.append((col, a))
    return sorted(out, key=lambda t: -t[1])
