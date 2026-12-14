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


def asymmetric_cost(y, pred, under_cost: float, over_cost: float) -> float:
    """Regresyon/zaman serisi için karar maliyeti (satır başına ortalama).
    Eksik tahmin (gerçek > tahmin): under_cost. Fazla tahmin (tahmin > gerçek): over_cost.
    Örnek: stok — eksik stok satış kaybettirir (yüksek under_cost), fazla stok depo maliyeti (düşük over_cost)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    under = np.maximum(y - p, 0)
    over = np.maximum(p - y, 0)
    return float(np.mean(under_cost * under + over_cost * over))


def decision_offset(residuals, under_cost: float, over_cost: float) -> float:
    """Sınıflandırmadaki eşiğin sayısal karşılığı: tahminlere eklenecek 'karar payı'.
    Artıklar = gerçek - tahmin. Beklenen maliyeti en aza indiren kayma, artıkların
    q = under/(under+over) yüzdeliğidir (haber satıcı / newsvendor kritik oranı).
    Eşit maliyette q = 0.5 ve kayma medyan artıktır."""
    if under_cost < 0 or over_cost < 0 or (under_cost + over_cost) == 0:
        raise ValueError("Maliyetler negatif olamaz ve toplamları sıfır olamaz")
    r = np.asarray(residuals, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return 0.0
    q = under_cost / (under_cost + over_cost)
    return float(np.quantile(r, q))


def capacity_threshold(y_true, proba, capacity: float, fn_cost: float, fp_cost: float) -> ThresholdChoice:
    """Kapasite kuralı: incelenebilecek satır oranı (ör. 0.1 = en riskli %10) sabittir.

    Eşik, bu oranın sınırındaki olasılıktır. Maliyetler yalnızca raporlama için hesaplanır.
    """
    if not 0 < capacity < 1:
        raise ValueError("Kapasite (0,1) aralığında olmalı, ör. 0.1 = en riskli %10")
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    k = max(1, int(np.ceil(len(p) * capacity)))
    thr = float(np.sort(p)[::-1][k - 1])
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    return ThresholdChoice(
        threshold=thr, expected_cost=float(fn_cost * fn + fp_cost * fp),
        false_negatives=fn, false_positives=fp,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        precision=tp / (tp + fp) if tp + fp else 0.0)
