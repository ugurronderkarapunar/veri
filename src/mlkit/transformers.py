"""Ön işleme adımları. TEK KOD YOLU: hem eğitim hem tahmin bu pipeline'dan geçer.
Her adımın öğrendiği şey (kolon listesi, dolgu değeri) yalnızca fit() ile, train üzerinde öğrenilir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from .config import PipelineConfig
from .parsing import looks_date, looks_numeric_text, parse_dates, parse_number
from .safe_expr import FeatureError, eval_expression


def _frame(X) -> pd.DataFrame:
    return X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)


class Winsorizer(BaseEstimator, TransformerMixin):
    """Sayısal kolonları eğitim verisinin %1-%99 sınırına kırpar. Boş değerler (NaN) korunur;
    sınırlar yalnızca eğitim verisinden öğrenilir (test verisi eğitimi etkilemez)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        with np.errstate(all="ignore"):
            self.lo_ = np.nanquantile(A, self.lower, axis=0) if A.size else np.array([])
            self.hi_ = np.nanquantile(A, self.upper, axis=0) if A.size else np.array([])
        return self

    def transform(self, X):
        A = np.asarray(X, dtype=float).copy()
        lo = np.where(np.isnan(self.lo_), -np.inf, self.lo_)
        hi = np.where(np.isnan(self.hi_), np.inf, self.hi_)
        return np.clip(A, lo, hi)


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Kullanıcının verdiği, modele girmeyecek kolonları siler."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = _frame(X)
        return X.drop(columns=[c for c in self.columns if c in X.columns])


class LowInfoDropper(BaseEstimator, TransformerMixin):
    """train'de sabit kalan veya eşik üstü boş olan kolonları siler."""

    def __init__(self, max_missing=0.9):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        X = _frame(X)
        ratio = X.isna().mean()
        drop = {c for c in X.columns
                if X[c].nunique(dropna=True) <= 1 or ratio[c] > self.max_missing}
        self.dropped_ = [c for c in X.columns if c in drop]
        return self

    def transform(self, X):
        X = _frame(X)
        return X.drop(columns=[c for c in self.dropped_ if c in X.columns])


class BoolToFloat(BaseEstimator, TransformerMixin):
    """bool kolonları 0/1 float yapar (ColumnTransformer'da sayısal sayılsın diye)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = _frame(X)
        for c in X.columns[X.dtypes == "bool"]:
            X[c] = X[c].astype("float64")
        return X


class DateExpander(BaseEstimator, TransformerMixin):
    """Tarih kolonlarını yıl / ay / gün / haftanın günü kolonlarına ayırır."""

    def fit(self, X, y=None):
        X = _frame(X)
        self.columns_ = [c for c in X.columns if looks_date(X[c])]
        return self

    def transform(self, X):
        X = _frame(X)
        for c in self.columns_:
            if c not in X.columns:
                continue
            d = parse_dates(X[c])
            X[f"{c}_yil"] = d.dt.year.astype("float64")
            X[f"{c}_ay"] = d.dt.month.astype("float64")
            X[f"{c}_gun"] = d.dt.day.astype("float64")
            X[f"{c}_haftanin_gunu"] = d.dt.dayofweek.astype("float64")
            X = X.drop(columns=[c])
        return X


class TextNumberFixer(BaseEstimator, TransformerMixin):
    """'12,5' gibi metin olarak okunmuş sayıları sayıya çevirir. Hangi kolonlar olduğu train'de belirlenir."""

    def __init__(self, locale="tr"):
        self.locale = locale

    def fit(self, X, y=None):
        X = _frame(X)
        self.columns_ = [c for c in X.columns
                         if looks_numeric_text(X[c], self.locale) and not looks_date(X[c])]
        return self

    def transform(self, X):
        X = _frame(X)
        for c in self.columns_:
            if c in X.columns:
                X[c] = X[c].map(lambda v: parse_number(v, self.locale)).astype("float64")
        return X


class MissingIndicator(BaseEstimator, TransformerMixin):
    """Train'de eksik oranı eşiği geçen kolonlar için '<kolon>_eksik' (0/1) ekler.
    Kolon listesi train'den gelir: test'te boşluk olsa da yeni işaret üretilmez (sızıntı yok)."""

    def __init__(self, min_ratio=0.05):
        self.min_ratio = min_ratio

    def fit(self, X, y=None):
        X = _frame(X)
        ratio = X.isna().mean()
        self.columns_ = [c for c in X.columns if ratio[c] > 0 and ratio[c] >= self.min_ratio]
        return self

    def transform(self, X):
        X = _frame(X)
        for c in self.columns_:
            if c in X.columns:
                X[f"{c}_eksik"] = X[c].isna().astype("int64")
        return X


class CustomFeatures(BaseEstimator, TransformerMixin):
    """Kullanıcı tanımlı değişkenler. Dolgu değeri (medyan) train'den öğrenilir."""

    def __init__(self, features=()):
        self.features = features

    def fit(self, X, y=None):
        X = _frame(X)
        self.fill_ = {}
        for f in self.features:
            if f.name in X.columns:
                raise FeatureError(f"'{f.name}' adında bir kolon zaten var")
            s = eval_expression(f.expression, X)
            if s.notna().sum() == 0:
                raise FeatureError(f"'{f.name}' tamamen boş üretiyor")
            self.fill_[f.name] = float(s.median())
        return self

    def transform(self, X):
        X = _frame(X)
        for f in self.features:
            X[f.name] = eval_expression(f.expression, X).fillna(self.fill_[f.name])
        return X


def _encoder(cfg: PipelineConfig) -> ColumnTransformer:
    scaler = RobustScaler() if cfg.scaler == "robust" else StandardScaler()
    if cfg.numeric_imputer == "knn":
        imputer = KNNImputer(n_neighbors=5, keep_empty_features=True)
    else:
        imputer = SimpleImputer(strategy=cfg.numeric_imputer, keep_empty_features=True)
    # Önce ölçekle (NaN'ları korur), sonra doldur: KNN ölçekli uzayda komşu bulur.
    steps = [("scale", scaler), ("impute", imputer)]
    if cfg.outlier == "winsorize":
        steps = [("clip", Winsorizer())] + steps   # kırpma ölçeklemeden önce, sınırlar eğitimden
    numeric = Pipeline(steps)
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Bilinmiyor",
                                 keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                                 max_categories=20, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, make_column_selector(dtype_include="number")),
         ("cat", categorical, make_column_selector(dtype_exclude="number"))],
        remainder="drop", verbose_feature_names_out=False)


def build_preprocessor(cfg: PipelineConfig) -> Pipeline:
    """Tek ön işleme pipeline'ı. Eğitim ve tahmin bu nesneyi kullanır."""
    steps = [("drop_user", ColumnDropper(cfg.drop_cols)),
             ("bool_to_float", BoolToFloat())]
    if cfg.expand_dates:
        steps.append(("dates", DateExpander()))
    if cfg.fix_text_numbers:
        steps.append(("text_numbers", TextNumberFixer(cfg.locale)))
    steps.append(("low_info", LowInfoDropper(cfg.drop_missing_above)))
    if cfg.add_missing_indicators:
        steps.append(("missing_ind", MissingIndicator(cfg.missing_indicator_min_ratio)))
    steps.append(("custom", CustomFeatures(cfg.custom_features)))
    steps.append(("encode", _encoder(cfg)))
    return Pipeline(steps)
