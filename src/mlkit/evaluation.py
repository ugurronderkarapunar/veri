"""Güvenilirlik ve açıklama ölçümleri. Bunların hiçbiri model SEÇMEK için kullanılmaz; sonucu anlamak içindir."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.inspection import partial_dependence, permutation_importance


def _fast_metrics(yb: np.ndarray, pb: np.ndarray, threshold: float):
    pred = pb >= threshold
    tp = np.sum(pred & (yb == 1))
    fp = np.sum(pred & (yb == 0))
    fn = np.sum(~pred & (yb == 1))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    ranks = rankdata(pb)
    n_pos = int(yb.sum())
    n_neg = len(yb) - n_pos
    auc = (ranks[yb == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"F1": f1, "Recall": recall, "Precision": precision, "ROC AUC": auc}


def bootstrap_ci_table(y, proba, threshold, n_boot: int = 500, seed: int = 42,
                       alpha: float = 0.05) -> pd.DataFrame:
    """Test verisini rastgele yeniden örnekleyip metriklerin %95 aralığını verir."""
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
    frac, mean = calibration_curve(np.asarray(y).astype(int), np.asarray(proba, dtype=float),
                                   n_bins=bins, strategy="quantile")
    return pd.DataFrame({"tahmin ortalaması": np.round(mean, 3),
                         "gerçek oran": np.round(frac, 3)})


def permutation_table(pipe, X: pd.DataFrame, y, scoring: str, n_repeats: int = 5,
                      seed: int = 42) -> pd.DataFrame:
    r = permutation_importance(pipe, X, np.asarray(y), scoring=scoring,
                               n_repeats=n_repeats, random_state=seed)
    df = pd.DataFrame({"kolon": list(X.columns), "önem": r.importances_mean,
                       "değişkenlik": r.importances_std})
    return df.sort_values("önem", ascending=False).reset_index(drop=True)


def local_effects(pipe, row: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Tek kayıt için yerel etki: her kolonu 'tipik' bir değerle (medyan / en sık) değiştirince
    olasılık ne kadar değişiyor? Pozitif = o değer riski yukarı itiyor.
    Not: Bu bir yaklaşımdır; SHAP gibi tam bir oyun-teorisi açıklaması değildir."""
    base = float(pipe.predict_proba(row)[0, 1])
    out = []
    for col in row.columns:
        ref = reference[col].dropna()
        if ref.empty:
            continue
        typical = float(ref.median()) if pd.api.types.is_numeric_dtype(ref) else ref.mode().iloc[0]
        r = row.copy()
        r[col] = typical
        p = float(pipe.predict_proba(r)[0, 1])
        out.append({"kolon": col, "kayıt değeri": row[col].iloc[0],
                    "tipik değer": typical, "etki (olasılık puanı)": round(base - p, 4)})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    return df.reindex(df["etki (olasılık puanı)"].abs().sort_values(ascending=False).index)


def partial_dependence_table(pipe, X: pd.DataFrame, column: str, grid: int = 20) -> pd.DataFrame:
    """Bir sayısal değişken değiştikçe ortalama olasılığın nasıl değiştiği."""
    if not pd.api.types.is_numeric_dtype(X[column]):
        raise ValueError("Kısmi bağımlılık yalnızca sayısal kolonlar için")
    data = X.dropna(subset=[column]).head(1000).copy()
    # sklearn tam sayı kolonlarda kısmi bağımlılığı reddeder (yuvarlama hatası); tüm tam sayıları ondalığa çevir
    int_cols = list(data.select_dtypes(include=["integer"]).columns)
    if int_cols:
        data[int_cols] = data[int_cols].astype(float)
    res = partial_dependence(pipe, data, [column], kind="average",
                             grid_resolution=grid, response_method="predict_proba")
    values = np.asarray(res["grid_values"][0])
    avg = np.asarray(res["average"]).reshape(-1, len(values))[-1]
    return pd.DataFrame({column: np.round(values, 4), "ortalama olasılık": np.round(avg, 4)})


def subgroup_table(X: pd.DataFrame, y, proba, threshold: float, column: str,
                   min_n: int = 30) -> pd.DataFrame:
    """Her kategori için ayrı başarı: genel başarı iyi görünse de bir grupta çökebilir."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(proba) >= threshold
    groups = X[column].astype(object).where(X[column].notna(), "(boş)").astype(str).to_numpy()
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yg, pg = y[m], pred[m]
        tp = int(np.sum(pg & (yg == 1)))
        fp = int(np.sum(pg & (yg == 0)))
        fn = int(np.sum(~pg & (yg == 1)))
        recall = tp / (tp + fn) if tp + fn else np.nan
        precision = tp / (tp + fp) if tp + fp else np.nan
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall and not np.isnan(precision + recall) else np.nan)
        rows.append({"grup": g, "satır": int(m.sum()), "gerçek pozitif": int(yg.sum()),
                     "yakalama": round(recall, 3), "isabet": round(precision, 3),
                     "F1": round(f1, 3),
                     "uyarı": "az örnek, güvenilmez" if m.sum() < min_n else ""})
    return pd.DataFrame(rows).sort_values("satır", ascending=False).reset_index(drop=True)


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index: eğitim dağılımı ile yeni veri dağılımı ne kadar farklı?
    <0.1 stabil, 0.1-0.25 dikkat, >0.25 ciddi kayma."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) < 2 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-6, None), np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def _cat_psi(expected: pd.Series, actual: pd.Series) -> float:
    e = expected.astype(object).where(expected.notna(), "(boş)").astype(str).value_counts(normalize=True)
    a = actual.astype(object).where(actual.notna(), "(boş)").astype(str).value_counts(normalize=True)
    cats = e.index.union(a.index)
    pe = np.clip(e.reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    pa = np.clip(a.reindex(cats, fill_value=0).to_numpy(), 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_table(reference: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        if col not in new.columns:
            continue
        numeric = pd.api.types.is_numeric_dtype(reference[col])
        value = psi(reference[col], new[col]) if numeric else _cat_psi(reference[col], new[col])
        if np.isnan(value):
            status = "hesaplanamadı"
        elif value < 0.1:
            status = "stabil"
        elif value < 0.25:
            status = "dikkat"
        else:
            status = "ciddi kayma"
        rows.append({"kolon": col, "tür": "sayısal" if numeric else "kategorik",
                     "PSI": round(value, 4) if not np.isnan(value) else None, "durum": status})
    return pd.DataFrame(rows)


def suspect_labels(y, p_pos, idx, top: int = 50, margin: float = 0.9) -> pd.DataFrame:
    """Modelin çapraz doğrulamada güçlü biçimde karşı çıktığı etiketler. Etiket yanlış olabilir;
    otomatik düzeltme yapılmaz, insan incelemesi için listelenir."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p_pos, dtype=float)
    p_label = np.where(y == 1, p, 1 - p)
    sel = np.where(p_label < 1 - margin)[0]
    order = sel[np.argsort(p_label[sel])][:top]
    return pd.DataFrame({"eğitim satırı": np.asarray(idx)[order], "etiket (0/1)": y[order],
                         "modelin etiket olasılığı": np.round(p_label[order], 3)})


def capacity_table(y, proba, fractions=(0.01, 0.05, 0.10, 0.20)) -> pd.DataFrame:
    """Kapasite bazlı performans: en riskli X% satır incelenirse kaç pozitif yakalanır?

    precision = yakalanan / incelenen, recall = yakalanan / tüm pozitifler, lift = precision / taban oran.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(proba, dtype=float)
    n = len(y)
    total_pos = int(y.sum())
    order = np.argsort(-p, kind="stable")
    rows = []
    for f in fractions:
        k = max(1, int(round(n * f)))
        hits = int(y[order[:k]].sum())
        precision = hits / k
        rows.append({
            "kapasite": f"%{f * 100:.0f}",
            "incelenen_satir": k,
            "yakalanan_pozitif": hits,
            "precision": round(precision, 4),
            "recall": round(hits / total_pos, 4) if total_pos else float("nan"),
            "lift": round(precision / (total_pos / n), 2) if total_pos else float("nan"),
        })
    return pd.DataFrame(rows)
