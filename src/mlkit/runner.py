"""Uçtan uca çalıştırma. Girdi: config + df. Çıktı: RunResult (dosya yazmaz, global değişken kullanmaz).

Akış: hazırlık → bölme (rastgele stratified, zamana göre ya da gruba göre)
→ model arama (yalnızca train CV) → OOF ile maliyet eşiği (yalnızca train)
→ test'te TEK SEFER değerlendirme ve güvenilirlik ölçümleri.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from .config import PipelineConfig
from .costs import ThresholdChoice, capacity_threshold, choose_threshold
from .evaluation import baseline_table, bootstrap_ci_table, calibration_table, capacity_table, permutation_table
from .health import Finding, check_health
from .models import build_estimator, grid_size, param_grid
from .parsing import parse_dates
from .transformers import build_preprocessor

_BINARY_SCORING = {"f1": "f1", "roc_auc": "roc_auc", "pr_auc": "average_precision",
                   "accuracy": "accuracy"}
_MULTI_SCORING = {"f1": "f1_macro", "roc_auc": "roc_auc_ovr", "accuracy": "accuracy"}


@dataclass
class RunResult:
    config: PipelineConfig
    problem_type: str                       # "binary" | "multiclass"
    classes: list                           # sıra: binary'de son eleman = pozitif sınıf
    positive_label: Any
    labels: dict                            # değer -> görünen ad
    findings: list[Finding]
    cv_table: pd.DataFrame                  # model başına en iyi CV skoru
    best_model: str
    best_params: dict
    threshold: ThresholdChoice | None
    test_metrics: dict
    confusion: np.ndarray
    pipeline: Pipeline                      # eğitilmiş, tek parça (ön işleme + model)
    n_train: int
    n_test: int
    split_info: dict = field(default_factory=dict)
    oof_proba: np.ndarray | None = None     # eşik simülatörü için (yalnızca ikili)
    oof_y: np.ndarray | None = None
    feature_columns: list = field(default_factory=list)   # toplu tahmin için beklenen kolonlar
    # --- güvenilirlik (test üzerinde raporlama; seçim için KULLANILMAZ) ---
    ci_table: pd.DataFrame | None = None    # metrik belirsizlik aralıkları
    baseline: pd.DataFrame | None = None    # basit referanslarla maliyet karşılaştırması
    brier: float | None = None              # olasılık kalitesi (düşük = iyi)
    calibration: pd.DataFrame | None = None # kalibrasyon tablosu
    importance: pd.DataFrame | None = None  # permütasyon önemi
    test_X: pd.DataFrame | None = None      # test girdileri (alt grup, kısmi bağımlılık için)
    test_y: np.ndarray | None = None        # test etiketleri (kodlanmış)
    test_proba: np.ndarray | None = None    # test olasılıkları (kalibrasyon sonrası)
    reference: pd.DataFrame | None = None   # eğitim girdileri (kayma ve tek kayıt karşılaştırması)
    brier_raw: float | None = None          # kalibrasyon öncesi Brier (yalnızca kalibrasyon seçiliyse)
    capacity: pd.DataFrame | None = None    # kapasite bazlı precision / recall / lift (test)
    suspects: pd.DataFrame | None = None    # şüpheli etiketler (insan incelemesi için, otomatik değiştirilmez)

    def display_name(self, value) -> str:
        return self.labels.get(value, str(value))


def run(config: PipelineConfig, df: pd.DataFrame, progress=None) -> RunResult:
    if not isinstance(config, PipelineConfig):
        raise TypeError("config bir PipelineConfig olmalı")
    findings = check_health(df, config.target, locale=config.locale, time_col=config.time_col)
    data = _prepare(config, df)
    train, test, cv, split_info = _split(config, data)

    classes, binary = _classes(config, train[config.target])
    y_train = _encode(train[config.target], classes)
    y_test = _encode(test[config.target], classes)
    drop = [config.target] + ([config.group_col] if config.group_col else [])
    X_train = train.drop(columns=drop)
    X_test = test.drop(columns=drop)
    groups = train[config.group_col].to_numpy() if config.group_col else None

    scoring = _scoring(config, binary)
    best_name, best_params, search, cv_table = _search(
        config, X_train, y_train, cv, scoring, groups, progress)
    best_pipe = search.best_estimator_

    brier_raw = None
    if binary and config.calibration != "none":
        # Kalibrasyon: ham modelin test Brier'ı raporlanır, sonra olasılıklar düzeltilir (iç CV ile).
        brier_raw = float(brier_score_loss(y_test, best_pipe.predict_proba(X_test)[:, 1]))
        best_pipe = CalibratedClassifierCV(best_pipe, method=config.calibration, cv=3).fit(X_train, y_train)

    oof = y_oof = suspects = None
    threshold = None
    if binary:
        oof, y_oof, oof_rows = _oof_proba(best_pipe, X_train, y_train, cv, groups)
        if config.capacity is not None:
            threshold = capacity_threshold(y_oof, oof, config.capacity, config.fn_cost, config.fp_cost)
        else:
            threshold = choose_threshold(y_oof, oof, config.fn_cost, config.fp_cost)
        suspects = _suspect_labels(train, config.target, oof, y_oof, oof_rows)

    metrics, cm = _evaluate(best_pipe, X_test, y_test, threshold, binary, config)
    extras = _reliability(best_pipe, X_test, y_test, threshold, binary, config)
    labels = {v: name for v, name in config.target_labels}
    return RunResult(
        config=config, problem_type="binary" if binary else "multiclass",
        classes=classes, positive_label=classes[-1] if binary else None, labels=labels,
        findings=findings, cv_table=cv_table, best_model=best_name, best_params=best_params,
        threshold=threshold, test_metrics=metrics, confusion=cm, pipeline=best_pipe,
        n_train=len(train), n_test=len(test), split_info=split_info,
        oof_proba=oof, oof_y=y_oof, feature_columns=list(X_train.columns),
        suspects=suspects, test_X=X_test, test_y=y_test,
        test_proba=best_pipe.predict_proba(X_test), reference=X_train, brier_raw=brier_raw,
        **extras)


def _prepare(cfg: PipelineConfig, df: pd.DataFrame) -> pd.DataFrame:
    if cfg.target not in df.columns:
        raise ValueError(f"Hedef kolon yok: {cfg.target}")
    data = df[df[cfg.target].notna()].reset_index(drop=True)
    if cfg.time_col:
        if cfg.time_col not in data.columns:
            raise ValueError(f"Zaman kolonu yok: {cfg.time_col}")
        order = parse_dates(data[cfg.time_col]).to_numpy()
        data = data.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)
        if len(data) > cfg.max_rows:
            data = data.tail(cfg.max_rows).reset_index(drop=True)
    elif len(data) > cfg.max_rows:
        data, _ = train_test_split(data, train_size=cfg.max_rows,
                                   stratify=data[cfg.target], random_state=cfg.seed)
        data = data.reset_index(drop=True)
    return data


def _split(cfg: PipelineConfig, data: pd.DataFrame):
    if cfg.time_col:
        cut = int(len(data) * (1 - cfg.test_size))
        train, test = data.iloc[:cut], data.iloc[cut:]
        cv = TimeSeriesSplit(n_splits=cfg.cv_folds)
        info = {"method": "zaman", "train_end": str(parse_dates(train[cfg.time_col]).max()),
                "test_start": str(parse_dates(test[cfg.time_col]).min())}
    elif cfg.group_col:
        if cfg.group_col not in data.columns:
            raise ValueError(f"Grup kolonu yok: {cfg.group_col}")
        splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=cfg.seed)
        tr_idx, te_idx = next(splitter.split(data, groups=data[cfg.group_col]))
        train, test = data.iloc[tr_idx], data.iloc[te_idx]
        cv = GroupKFold(n_splits=cfg.cv_folds)
        info = {"method": "grup", "group_col": cfg.group_col}
    else:
        counts = data[cfg.target].value_counts()
        if counts.min() < 2:
            raise ValueError("Stratified bölme için her sınıfta en az 2 kayıt olmalı")
        train, test = train_test_split(data, test_size=cfg.test_size,
                                       stratify=data[cfg.target], random_state=cfg.seed)
        cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
        info = {"method": "rastgele-stratified"}
    return train.reset_index(drop=True), test.reset_index(drop=True), cv, info


def _classes(cfg: PipelineConfig, y: pd.Series):
    classes = list(pd.unique(y))
    try:
        classes = sorted(classes)
    except TypeError:
        classes = sorted(classes, key=str)
    if len(classes) < 2:
        raise ValueError("Hedefte en az 2 sınıf olmalı")
    if len(classes) == 2:
        pos = classes[-1] if cfg.positive_class is None else cfg.positive_class
        if pos not in classes:
            raise ValueError(f"positive_class={pos!r} hedefte yok. Sınıflar: {classes}")
        classes = [c for c in classes if c != pos] + [pos]
        return classes, True
    if cfg.selection_metric == "pr_auc":
        raise ValueError("pr_auc yalnızca ikili hedefte kullanılabilir")
    return classes, False


def _encode(y: pd.Series, classes: list) -> np.ndarray:
    index = {c: i for i, c in enumerate(classes)}
    codes = y.map(lambda v: index.get(v, -1)).to_numpy(dtype=int)
    if (codes < 0).any():
        raise ValueError("Test setinde eğitimde görülmeyen bir sınıf var")
    return codes


def _scoring(cfg: PipelineConfig, binary: bool) -> str:
    table = _BINARY_SCORING if binary else _MULTI_SCORING
    if cfg.selection_metric not in table:
        raise ValueError(f"{cfg.selection_metric} bu hedef tipinde kullanılamaz")
    return table[cfg.selection_metric]


def _search(cfg, X, y, cv, scoring, groups=None, progress=None):
    rows, best = [], None
    for i, name in enumerate(cfg.models, 1):
        if progress:
            progress(f"{name} eğitiliyor ({i}/{len(cfg.models)})")
        pipe = Pipeline([("prep", build_preprocessor(cfg)),
                         ("model", build_estimator(name, cfg.class_weight, cfg.seed))])
        grid = param_grid(name)
        search = RandomizedSearchCV(
            pipe, grid, n_iter=min(cfg.search_iter, grid_size(grid)), scoring=scoring,
            cv=cv, random_state=cfg.seed, refit=True, n_jobs=1, error_score="raise")
        search.fit(X, y, groups=groups)
        rows.append({"model": name, "cv_score": float(search.best_score_),
                     "best_params": str(search.best_params_)})
        if best is None or search.best_score_ > best[1].best_score_:
            best = (name, search)
    name, search = best
    cv_table = pd.DataFrame(rows).sort_values("cv_score", ascending=False).reset_index(drop=True)
    return name, search.best_params_, search, cv_table


def _oof_proba(pipe, X: pd.DataFrame, y: np.ndarray, cv, groups=None):
    """Out-of-fold olasılıklar. TimeSeriesSplit tüm satırları kapsamadığı için maskeli toplanır."""
    oof = np.full(len(y), np.nan)
    for tr, va in cv.split(X, y, groups):
        model = clone(pipe).fit(X.iloc[tr], y[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
    mask = ~np.isnan(oof)
    return oof[mask], y[mask], np.flatnonzero(mask)


SUSPECT_MAX_ROWS = 200
SUSPECT_MAX_TRUE_PROBA = 0.05


def _suspect_labels(train: pd.DataFrame, target: str, oof: np.ndarray, y: np.ndarray,
                    rows: np.ndarray) -> pd.DataFrame:
    """Çapraz doğrulamada model, verilen etiketin olasılığını çok düşük (<%5) bulduğu satırlar.

    Bunlar etiket hatası ya da alışılmadık kayıt olabilir. Etiketler otomatik değiştirilmez.
    """
    p_true = np.where(y == 1, oof, 1.0 - oof)
    keep = np.flatnonzero(p_true < SUSPECT_MAX_TRUE_PROBA)
    if keep.size == 0:
        return pd.DataFrame(columns=[target, "etiketin_olasiligi"])
    keep = keep[np.argsort(p_true[keep])][:SUSPECT_MAX_ROWS]
    out = train.iloc[rows[keep]][[target]].copy()
    out.insert(0, "satir", train.index[rows[keep]])
    out["etiketin_olasiligi"] = np.round(p_true[keep], 4)
    return out.reset_index(drop=True)


def _evaluate(model, X, y, threshold, binary, cfg):
    if binary:
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= threshold.threshold).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        fn, fp = int(cm[1, 0]), int(cm[0, 1])
        metrics = {
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, proba),
            "expected_cost": cfg.fn_cost * fn + cfg.fp_cost * fp,
            "threshold": threshold.threshold,
        }
        metrics["roc_auc"] = roc_auc_score(y, proba) if len(np.unique(y)) == 2 else float("nan")
        return metrics, cm
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    cm = confusion_matrix(y, pred)
    metrics = {"accuracy": accuracy_score(y, pred),
               "f1_macro": f1_score(y, pred, average="macro", zero_division=0)}
    try:
        metrics["roc_auc_ovr"] = roc_auc_score(y, proba, multi_class="ovr")
    except ValueError:
        metrics["roc_auc_ovr"] = float("nan")
    return metrics, cm


def _reliability(model, X, y, threshold, binary, cfg) -> dict:
    """Güvenilirlik raporu. Yalnızca test verisi üzerinde ölçülür, hiçbir seçim buna göre yapılmaz."""
    if not binary:
        return {"importance": permutation_table(model, X, y, "accuracy", seed=cfg.seed)}
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold.threshold).astype(int)
    return {
        "ci_table": bootstrap_ci_table(y, proba, threshold.threshold, seed=cfg.seed),
        "baseline": baseline_table(y, cfg.fn_cost, cfg.fp_cost, pred),
        "brier": float(brier_score_loss(y, proba)),
        "calibration": calibration_table(y, proba),
        "capacity": capacity_table(y, proba),
        "importance": permutation_table(model, X, y, "roc_auc", seed=cfg.seed),
    }
