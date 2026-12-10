"""Zaman serisi tahmini: tek bir değer serisinde (ör. günlük satış) gelecekteki değeri geçmişten tahmin eder.

Yöntem (doğrudan çok adımlı):
- Her t anı için özellikler YALNIZCA t ve öncesinden gelir (gecikmeler, kayan ortalama, takvim).
- Hedef, t+h anındaki değerdir. Bu yüzden gelecek bilgisi modele sızmaz.
- Test: zaman sıralı son kısım (karıştırma yok). Eğitim: önceki kısım.
- Referanslar: naif (son değeri tekrarla) ve mevsimsel naif (geçen dönemin aynı anı).
  Model bu referansları geçmiyorsa kullanılmamalıdır.
Sınır: Tek seri. Birden çok müşteri/ürün için her biri ayrı tahmin edilmeli."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .costs import asymmetric_cost, decision_offset
from .models import grid_size
from .parsing import parse_dates
from .regression import REG_MODELS, _estimator, _GRIDS


@dataclass(frozen=True)
class ForecastConfig:
    time_col: str
    value_col: str
    horizon: int = 1
    lags: tuple = (1, 2, 3, 7)
    windows: tuple = (7,)
    seasonal_period: int | None = None
    calendar: bool = True
    models: tuple = REG_MODELS
    test_size: float = 0.2
    cv_folds: int = 3
    search_iter: int = 8
    seed: int = 42
    under_cost: float = 1.0      # eksik tahminin birim maliyeti (ör. stok tükenmesi)
    over_cost: float = 1.0       # fazla tahminin birim maliyeti (ör. fazla stok)

    def __post_init__(self):
        if self.under_cost < 0 or self.over_cost < 0 or self.under_cost + self.over_cost == 0:
            raise ValueError("Karar maliyetleri negatif olamaz, toplamları sıfır olamaz")
        if self.horizon < 1:
            raise ValueError("horizon en az 1 olmalı")
        if any(k < 1 for k in self.lags):
            raise ValueError("Gecikmeler en az 1 olmalı (0 = gelecekteki bilgi sızdırır)")
        if self.seasonal_period is not None and self.seasonal_period < self.horizon:
            raise ValueError("Mevsim uzunluğu, tahmin ufkundan (horizon) küçük olamaz")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size (0,1) aralığında olmalı")
        if not self.models or not set(self.models) <= set(REG_MODELS):
            raise ValueError(f"Geçersiz model. Seçenekler: {REG_MODELS}")


@dataclass
class ForecastResult:
    config: ForecastConfig
    best_model: str
    cv_table: pd.DataFrame
    metrics: dict
    naive_mae: float
    seasonal_mae: float | None
    improvement_vs_naive: float
    predictions: pd.DataFrame
    next_time: object
    next_value: float
    n_train: int
    n_test: int
    offset: float = 0.0
    cost_plain: float = float("nan")
    cost_adjusted: float = float("nan")


def make_features(cfg: ForecastConfig, df: pd.DataFrame):
    """Sıralı seri ve özellik tablosu. Her satırın özellikleri o satır zamanı ve öncesinden gelir."""
    d = df[[cfg.time_col, cfg.value_col]].copy()
    d["__t"] = parse_dates(d[cfg.time_col])
    d = d.sort_values("__t", kind="stable").reset_index(drop=True)
    y = pd.to_numeric(d[cfg.value_col], errors="coerce")
    X = pd.DataFrame(index=d.index)
    for k in cfg.lags:
        X[f"gecikme{k}"] = y.shift(k)
    for w in cfg.windows:
        X[f"ort{w}"] = y.shift(1).rolling(w, min_periods=1).mean()
    if cfg.calendar:
        t = d["__t"]
        X["haftanin_gunu"] = t.dt.dayofweek.astype(float)
        X["ay"] = t.dt.month.astype(float)
        X["haftanin_gunu_sin"] = np.sin(2 * np.pi * X["haftanin_gunu"] / 7)
        X["haftanin_gunu_cos"] = np.cos(2 * np.pi * X["haftanin_gunu"] / 7)
        X["ay_sin"] = np.sin(2 * np.pi * X["ay"] / 12)
        X["ay_cos"] = np.cos(2 * np.pi * X["ay"] / 12)
    target = y.shift(-cfg.horizon)
    return X, target, d["__t"], y


def _pipe(name: str, seed: int) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", _estimator(name, seed))])


def _step(times: pd.Series) -> pd.Timedelta:
    diffs = times.diff().dropna()
    return diffs.median() if len(diffs) else pd.Timedelta(days=1)


def _oof_forecast(est, X: pd.DataFrame, y: np.ndarray, cv):
    out = np.full(len(y), np.nan)
    for tr, va in cv.split(X):
        out[va] = clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return out, ~np.isnan(out)


def run_forecast(cfg: ForecastConfig, df: pd.DataFrame, progress=None) -> ForecastResult:
    X, target, times, y = make_features(cfg, df)
    valid = target.notna() & X.notna().all(axis=1)
    idx = np.where(valid.to_numpy())[0]
    cut = int(len(idx) * (1 - cfg.test_size))
    tr, te = idx[:cut], idx[cut:]
    if len(tr) < 30 or len(te) < 10:
        raise ValueError("Zaman serisi için yeterli gözlem yok (en az ~40 nokta gerekli)")
    Xtr, ytr = X.iloc[tr], target.iloc[tr].to_numpy(float)
    Xte, yte = X.iloc[te], target.iloc[te].to_numpy(float)

    cv = TimeSeriesSplit(n_splits=cfg.cv_folds)
    rows, best = [], None
    for i, name in enumerate(cfg.models, 1):
        if progress:
            progress(f"{name} eğitiliyor ({i}/{len(cfg.models)})")
        grid = _GRIDS[name]
        search = RandomizedSearchCV(_pipe(name, cfg.seed), grid,
                                    n_iter=min(cfg.search_iter, grid_size(grid)),
                                    scoring="neg_mean_absolute_error", cv=cv,
                                    random_state=cfg.seed, refit=True, n_jobs=1)
        search.fit(Xtr, ytr)
        rows.append({"model": name, "CV MAE": round(-search.best_score_, 4),
                     "en iyi ayarlar": str(search.best_params_)})
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)
    name, search = best
    pred = search.best_estimator_.predict(Xte)
    # Karar payı: eğitim bölümündeki zaman sıralı tahmin artıklarından (geleceği görmeden) hesaplanır.
    oof, mask = _oof_forecast(search.best_estimator_, Xtr, ytr, cv)
    offset = decision_offset((ytr - oof)[mask], cfg.under_cost, cfg.over_cost)
    cost_plain = asymmetric_cost(yte, pred, cfg.under_cost, cfg.over_cost)
    pred = pred + offset
    cost_adjusted = asymmetric_cost(yte, pred, cfg.under_cost, cfg.over_cost)

    naive = y.iloc[te].to_numpy(float)
    naive_mae = float(mean_absolute_error(yte, naive))
    seasonal = None
    seasonal_mae = None
    if cfg.seasonal_period:
        seasonal = y.shift(cfg.seasonal_period - cfg.horizon).iloc[te].to_numpy(float)
        ok = ~np.isnan(seasonal)
        seasonal_mae = float(mean_absolute_error(yte[ok], seasonal[ok])) if ok.any() else None
    mae = float(mean_absolute_error(yte, pred))
    metrics = {"MAE": mae, "RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
               "R²": float(r2_score(yte, pred))}

    # Son noktadan ileri tahmin: tüm geçmişle yeniden eğitilmiş model.
    final = clone(search.best_estimator_).fit(X.iloc[idx], target.iloc[idx].to_numpy(float))
    last = X.iloc[[len(X) - 1]]
    next_value = float(final.predict(last)[0]) + offset
    next_time = times.iloc[-1] + _step(times)

    preds = pd.DataFrame({"zaman": times.iloc[te].to_numpy(), "gerçek": yte,
                          "tahmin": np.round(pred, 4), "naif tahmin": np.round(naive, 4)})
    if seasonal is not None:
        preds["mevsimsel naif"] = np.round(seasonal, 4)
    return ForecastResult(
        config=cfg, best_model=name,
        cv_table=pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True),
        metrics=metrics, naive_mae=naive_mae, seasonal_mae=seasonal_mae,
        improvement_vs_naive=1 - mae / naive_mae if naive_mae > 0 else float("nan"),
        predictions=preds, next_time=next_time, next_value=next_value,
        n_train=len(tr), n_test=len(te), offset=offset,
        cost_plain=cost_plain, cost_adjusted=cost_adjusted)


def walk_forward(cfg: ForecastConfig, df: pd.DataFrame, folds: int = 3) -> pd.DataFrame:
    """Zamanla kayan sınama: her katta, o güne kadarki veriyle eğit, sonraki blokta sına.
    Tek bir test dönemine bağlı kalmadan performansın kararlılığını gösterir."""
    X, target, times, y = make_features(cfg, df)
    valid = (target.notna() & X.notna().all(axis=1)).to_numpy()
    idx = np.where(valid)[0]
    block = max(int(len(idx) * cfg.test_size), 5)
    rows = []
    for k in range(folds, 0, -1):
        end = len(idx) - (k - 1) * block
        start_test = end - block
        if start_test < 30:
            continue
        tr, te = idx[:start_test], idx[start_test:end]
        model = _pipe(cfg.models[0], cfg.seed).fit(X.iloc[tr], target.iloc[tr].to_numpy(float))
        yt = target.iloc[te].to_numpy(float)
        mae = float(mean_absolute_error(yt, model.predict(X.iloc[te])))
        naive_mae = float(mean_absolute_error(yt, y.iloc[te].to_numpy(float)))
        rows.append({"blok": len(rows) + 1, "test başı": str(times.iloc[te[0]]),
                     "test sonu": str(times.iloc[te[-1]]), "MAE": round(mae, 4),
                     "naif MAE": round(naive_mae, 4),
                     "naife göre iyileşme %": round((1 - mae / naive_mae) * 100, 1) if naive_mae else None})
    return pd.DataFrame(rows)
