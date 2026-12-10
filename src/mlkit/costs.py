"""Maliyet tabanlı eşik. Eşik, iş maliyetine göre seçilir: keyfi 'recall ≥ 0.8' kuralı yok.

Toplam maliyet(t) = fn_cost * FN(t) + fp_cost * FP(t). Eşik t* = argmin maliyet(t).
Eşik yalnızca eğitim verisinin çapraz doğrulama tahminleriyle (OOF) seçilir; test'e dokunmaz.
Eşitlikte en düşük eşik seçilir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GRID = np.round(np.linspace(0.01, 0.99, 99), 4)


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    expected_cost: float
    false_negatives: int
    false_positives: int
    recall: float
    precision: float


def cost_curve(y_true, proba, fn_cost: float, fp_cost: float, grid=GRID) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    rows = []
    for t in grid:
        pred = p >= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        rows.append({
            "threshold": float(t), "tp": tp, "fp": fp, "fn": fn,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost": fn_cost * fn + fp_cost * fp,
        })
    return pd.DataFrame(rows)


def choose_threshold(y_true, proba, fn_cost: float, fp_cost: float) -> ThresholdChoice:
    y = np.asarray(y_true).astype(int)
    if y.min() == y.max():
        raise ValueError("Eşik seçimi için iki sınıf da gerekli")
    table = cost_curve(y, proba, fn_cost, fp_cost)
    row = table.loc[table["cost"].idxmin()]
    return ThresholdChoice(
        threshold=float(row["threshold"]), expected_cost=float(row["cost"]),
        false_negatives=int(row["fn"]), false_positives=int(row["fp"]),
        recall=float(row["recall"]), precision=float(row["precision"]))
