"""Regresyon (sayısal hedef). Ölçümler: MAE, RMSE, R². Karşılaştırma: 'hep medyan tahmin et' referansı.
Ek olarak: alt grup analizi ve hedef dönüşümü (ham / log) deneyi. Sınıf ağırlığı regresyonda yoktur;
onun karşılığı, çarpık hedef değerlerin nasıl ele alındığıdır (log dönüşümü)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from .config import PipelineConfig
from .costs import asymmetric_cost, decision_offset
from .evaluation import permutation_table
from .models import grid_size
from .parsing import to_number_series
from .transformers import build_preprocessor

REG_MODELS = ("ridge", "random_forest", "hist_gb")
_GRIDS = {
    "ridge": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    "random_forest": {"model__n_estimators": [100, 300], "model__max_depth": [None, 5, 10],
                      "model__min_samples_leaf": [1, 2, 5]},
    "hist_gb": {"model__learning_rate": [0.03, 0.1], "model__max_iter": [100, 300]},
}


@dataclass(frozen=True)
class RegressionConfig:
    target: str
    drop_cols: tuple = ()
    models: tuple = REG_MODELS
    test_size: float = 0.2
    cv_folds: int = 5
    search_iter: int = 10
    seed: int = 42
    log_target: bool = False      # çarpık hedefte log1p ile eğit, tahmini geri dönüştür
    outlier: str = "none"         # "winsorize": özellik aykırı değerleri eğitim sınırlarına kırpılır
    under_cost: float = 1.0       # eksik tahminin (gerçek > tahmin) birim maliyeti
    over_cost: float = 1.0        # fazla tahminin (tahmin > gerçek) birim maliyeti

    def __post_init__(self):
        if not self.models or not set(self.models) <= set(REG_MODELS):
            raise ValueError(f"Geçersiz regresyon modeli. Seçenekler: {REG_MODELS}")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size (0,1) aralığında olmalı")
        if self.cv_folds < 2:
            raise ValueError("cv_folds en az 2 olmalı")
        if self.under_cost < 0 or self.over_cost < 0 or self.under_cost + self.over_cost == 0:
            raise ValueError("Karar maliyetleri negatif olamaz, toplamları sıfır olamaz")


@dataclass
class RegressionResult:
    config: RegressionConfig
    best_model: str
    cv_table: pd.DataFrame
    test_metrics: dict
    baseline_mae: float
    improvement: float
    test_pred: pd.DataFrame
    importance: pd.DataFrame
    pipeline: object
    n_train: int
    n_test: int
    feature_columns: list = field(default_factory=list)
    test_X: pd.DataFrame | None = None
    offset: float = 0.0               # karar payı (eşiğin regresyondaki karşılığı)
    cost_plain: float | None = None   # karar payı öncesi asimetrik maliyet (test)
    cost_adjusted: float | None = None


def _estimator(name: str, seed: int):
    if name == "ridge":
        return Ridge()
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=1)
    if name == "hist_gb":
        return HistGradientBoostingRegressor(random_state=seed, early_stopping=True,
                                             n_iter_no_change=20, validation_fraction=0.1)
    raise ValueError(f"Bilinmeyen model: {name}")


def run_regression(cfg: RegressionConfig, df: pd.DataFrame, progress=None) -> RegressionResult:
    if cfg.target not in df.columns:
        raise ValueError(f"Hedef kolon yok: {cfg.target}")
    y_all = to_number_series(df[cfg.target])
    if y_all.notna().sum() < 30:
        raise ValueError("Regresyon için en az 30 sayısal hedef değeri gerekli")
    if y_all.nunique() < 5:
        raise ValueError("Hedef çok az farklı değer içeriyor; bu bir sınıflandırma problemi olabilir")
    data = df.assign(**{cfg.target: y_all})
    data = data[data[cfg.target].notna()].reset_index(drop=True)
    train, test = train_test_split(data, test_size=cfg.test_size, random_state=cfg.seed)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    pc = PipelineConfig(target=cfg.target, drop_cols=tuple(cfg.drop_cols), seed=cfg.seed, outlier=cfg.outlier)
    X_tr = train.drop(columns=[cfg.target])
    y_tr = train[cfg.target].to_numpy(dtype=float)
    X_te = test.drop(columns=[cfg.target])
    y_te = test[cfg.target].to_numpy(dtype=float)
    if cfg.log_target:
        if (y_tr < 0).any():
            raise ValueError("Log dönüşümü için hedef negatif olamaz")
        y_fit = np.log1p(y_tr)
    else:
        y_fit = y_tr

    cv = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    rows, best = [], None
    for i, name in enumerate(cfg.models, 1):
        if progress:
            progress(f"{name} eğitiliyor ({i}/{len(cfg.models)})")
        pipe = Pipeline([("prep", build_preprocessor(pc)), ("model", _estimator(name, cfg.seed))])
        grid = _GRIDS[name]
        search = RandomizedSearchCV(pipe, grid, n_iter=min(cfg.search_iter, grid_size(grid)),
                                    scoring="neg_mean_absolute_error", cv=cv,
                                    random_state=cfg.seed, refit=True, n_jobs=1)
        search.fit(X_tr, y_fit)
        rows.append({"model": name, "CV MAE": round(-search.best_score_, 4),
                     "en iyi ayarlar": str(search.best_params_)})
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)
    name, search = best
    model = search.best_estimator_
    pred = model.predict(X_te)
    if cfg.log_target:
        pred = np.expm1(pred)
    # Karar katmanı: eğitim artıklarının (out-of-fold) uygun yüzdeliği kadar kaydır.
    oof = cross_val_predict(clone(model), X_tr, y_fit, cv=cv)
    if cfg.log_target:
        oof = np.expm1(oof)
    offset = decision_offset(y_tr - oof, cfg.under_cost, cfg.over_cost)
    cost_plain = asymmetric_cost(y_te, pred, cfg.under_cost, cfg.over_cost)
    pred = pred + offset
    cost_adjusted = asymmetric_cost(y_te, pred, cfg.under_cost, cfg.over_cost)
    mae = float(mean_absolute_error(y_te, pred))
    base_mae = float(mean_absolute_error(y_te, np.full(len(y_te), np.median(y_tr))))
    metrics = {"MAE": mae, "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
               "R²": float(r2_score(y_te, pred))}
    return RegressionResult(
        config=cfg, best_model=name,
        cv_table=pd.DataFrame(rows).sort_values("CV MAE").reset_index(drop=True),
        test_metrics=metrics, baseline_mae=base_mae,
        improvement=1 - mae / base_mae if base_mae > 0 else float("nan"),
        test_pred=pd.DataFrame({"gerçek": y_te, "tahmin": np.round(pred, 4),
                                "hata": np.round(y_te - pred, 4)}),
        importance=permutation_table(model, X_te, y_te, "neg_mean_absolute_error", seed=cfg.seed)
        if not cfg.log_target else permutation_table(model, X_te, np.log1p(y_te),
                                                     "neg_mean_absolute_error", seed=cfg.seed),
        pipeline=model, n_train=len(train), n_test=len(test),
        feature_columns=list(X_tr.columns), test_X=X_te,
        offset=offset, cost_plain=cost_plain, cost_adjusted=cost_adjusted)


def regression_subgroup_table(X: pd.DataFrame, y, pred, column: str, min_n: int = 30) -> pd.DataFrame:
    """Her grupta ortalama mutlak hata (MAE) ve yönlü sapma (bias: + ise model çok yüksek tahmin ediyor)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(pred, dtype=float)
    groups = X[column].astype(object).where(X[column].notna(), "(boş)").astype(str).to_numpy()
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        rows.append({"grup": g, "satır": int(m.sum()),
                     "MAE": round(float(np.mean(np.abs(y[m] - p[m]))), 3),
                     "sapma (bias)": round(float(np.mean(p[m] - y[m])), 3),
                     "uyarı": "az örnek, güvenilmez" if m.sum() < min_n else ""})
    return pd.DataFrame(rows).sort_values("satır", ascending=False).reset_index(drop=True)


def target_transform_experiment(cfg: RegressionConfig, df: pd.DataFrame) -> pd.DataFrame:
    """Ham hedef ile log dönüşümlü hedefi aynı veride karşılaştırır. Çarpık (uzun kuyruklu) hedeflerde
    log çoğu zaman büyük değerlerdeki hataları azaltır; değilse ham hedef daha iyidir."""
    import dataclasses
    rows = []
    for log in (False, True):
        res = run_regression(dataclasses.replace(cfg, log_target=log), df)
        m = res.test_metrics
        rows.append({"hedef": "log1p dönüşümlü" if log else "ham",
                     "MAE": round(m["MAE"], 4), "RMSE": round(m["RMSE"], 4),
                     "R²": round(m["R²"], 4), "referansa göre iyileşme %": round(res.improvement * 100, 1),
                     "en iyi model": res.best_model})
    return pd.DataFrame(rows)
