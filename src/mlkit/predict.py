"""Toplu tahmin: yeni veri için tahmin ve olasılık kolonları ekler. Eğitimdeki kolon sırasını kullanır."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .runner import RunResult


def predict_table(result: RunResult, X: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in result.feature_columns
               if c not in X.columns and c not in result.config.drop_cols]
    if missing:
        raise ValueError(f"Yüklenen veride eksik kolonlar: {missing}")
    feats = X[[c for c in result.feature_columns if c in X.columns]]
    proba = result.pipeline.predict_proba(feats)
    out = X.copy()
    if result.problem_type == "binary":
        p = proba[:, 1]
        pos = result.display_name(result.positive_label)
        neg = result.display_name(result.classes[0])
        out["tahmin"] = np.where(p >= result.threshold.threshold, pos, neg)
        out["olasilik_pozitif"] = np.round(p, 4)
    else:
        idx = proba.argmax(axis=1)
        out["tahmin"] = [result.display_name(result.classes[i]) for i in idx]
        out["guven"] = np.round(proba.max(axis=1), 4)
    return out
