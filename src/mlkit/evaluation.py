"""Güvenilirlik ölçümleri: belirsizlik aralığı, basit referanslar, kalibrasyon, değişken önemi.
Bu ölçümler model SEÇMEK için kullanılmaz; sonucun ne kadar güvenilir olduğunu göstermek içindir."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from scipy.stats import rankdata


def _fast_metrics(yb: np.ndarray, pb: np.ndarray, threshold: float):
    """F1, recall, precision ve ROC AUC'yi numpy ile hesaplar (bootstrap'te hızlı olsun diye)."""
    pred = pb >= threshold
    tp = np.sum(pred & (yb == 1))
    fp = np.sum(pred & (yb == 0))
    fn = np.sum(~pred & (yb == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # ROC AUC = Mann-Whitney U: pozitiflerin sıralama toplamından hesaplanır (bağlar ortalama sıra alır)
    ranks = rankdata(pb)
    n_pos = int(yb.sum())
    n_neg = len(yb) - n_pos
    auc = (ranks[yb == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"F1": f1, "Recall": recall, "Precision": precision, "ROC AUC": auc}


def bootstrap_ci_table(y, proba, threshold, n_boot: int = 500, seed: int = 42,
                       alpha: float = 0.05) -> pd.DataFrame:
    """Test verisini rastgele kez yeniden örnekleyip metriklerin %95 aralığını verir.
    Aralık dar ise sonuç kararlı, geniş ise sonuç şanstan etkilenmiş olabilir."""
    y = np.asarray(y).astype(int)
    p = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y)
    draws: dict[str, list] = {"F1": [], "Recall": [], "Precision": [], "ROC AUC": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for k, v in _fast_metrics(yb, p[idx], threshold).items():
            draws[k].append(v)
    point = _fast_metrics(y, p, threshold)
    rows = []
    for name, vals in draws.items():
        if vals:
            lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
            rows.append({"metrik": name, "değer": round(float(point[name]), 4),
                         "alt sınır (%95)": round(float(lo), 4),
                         "üst sınır (%95)": round(float(hi), 4)})
    return pd.DataFrame(rows)


def baseline_table(y, fn_cost: float, fp_cost: float, pred=None) -> pd.DataFrame:
    """Basit referanslar: hiç uyarı vermemek, herkese uyarı vermek ve modelimiz.
    Toplam maliyet ne kadar düşükse o yöntem o kadar iyi."""
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    rows = [
        {"yöntem": "Hiç uyarı verme", "kaçırılan": n_pos, "yanlış alarm": 0,
         "toplam maliyet": fn_cost * n_pos},
        {"yöntem": "Herkese uyarı ver", "kaçırılan": 0, "yanlış alarm": n_neg,
         "toplam maliyet": fp_cost * n_neg},
    ]
    if pred is not None:
        pred = np.asarray(pred).astype(int)
        fn = int(np.sum((pred == 0) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        rows.append({"yöntem": "Bizim model", "kaçırılan": fn, "yanlış alarm": fp,
                     "toplam maliyet": fn_cost * fn + fp_cost * fp})
    return pd.DataFrame(rows)


def calibration_table(y, proba, bins: int = 10) -> pd.DataFrame:
    """Model '%70' dediğinde gerçekte o oranda mı pozitif çıkıyor? Eşit kalmalı."""
    frac, mean = calibration_curve(np.asarray(y).astype(int), np.asarray(proba, dtype=float),
                                   n_bins=bins, strategy="quantile")
    return pd.DataFrame({"tahmin ortalaması": np.round(mean, 3),
                         "gerçek oran": np.round(frac, 3)})


def permutation_table(pipe, X: pd.DataFrame, y, scoring: str, n_repeats: int = 5,
                      seed: int = 42) -> pd.DataFrame:
    """Bir kolonun değerleri karıştırılınca skor ne kadar düşüyor? Düşüş büyükse kolon önemli."""
    r = permutation_importance(pipe, X, np.asarray(y), scoring=scoring,
                               n_repeats=n_repeats, random_state=seed)
    df = pd.DataFrame({"kolon": list(X.columns), "önem": r.importances_mean,
                       "değişkenlik": r.importances_std})
    return df.sort_values("önem", ascending=False).reset_index(drop=True)
