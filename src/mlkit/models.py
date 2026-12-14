"""Aday modeller ve arama uzayları. lightgbm / xgboost yüklüyse otomatik eklenir (erken durdurmalı)."""
from __future__ import annotations

import math
from importlib.util import find_spec

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

from .boost import EarlyStopWrapper

_GRIDS: dict[str, dict[str, list]] = {
    "logistic": {"model__C": [0.01, 0.1, 1.0, 10.0]},
    "random_forest": {"model__n_estimators": [100, 300],
                      "model__max_depth": [None, 5, 10, 20],
                      "model__min_samples_leaf": [1, 2, 5]},
    "extra_trees": {"model__n_estimators": [100, 300],
                    "model__max_depth": [None, 5, 10, 20],
                    "model__min_samples_leaf": [1, 2, 5]},
    "hist_gb": {"model__learning_rate": [0.03, 0.1, 0.3],
                "model__max_depth": [None, 3, 5],
                "model__max_iter": [100, 200]},
    "mlp": {"model__hidden_layer_sizes": [(32,), (64, 32)],
            "model__alpha": [1e-4, 1e-2],
            "model__learning_rate_init": [1e-3, 1e-2]},
    "knn": {"model__n_neighbors": [3, 5, 11, 21],
            "model__weights": ["uniform", "distance"]},
}
# Erken durdurmalı modellerde tur sayısını erken durdurma belirler; grid'de yalnızca öğrenme ayarları var.
_OPTIONAL_GRIDS = {
    "lightgbm": {"model__estimator__learning_rate": [0.03, 0.1],
                 "model__estimator__num_leaves": [15, 31],
                 "model__estimator__min_child_samples": [10, 30]},
    "xgboost": {"model__estimator__learning_rate": [0.03, 0.1],
                "model__estimator__max_depth": [3, 5],
                "model__estimator__subsample": [0.8, 1.0]},
}
for _name, _grid in _OPTIONAL_GRIDS.items():
    if find_spec(_name) is not None:
        _GRIDS[_name] = _grid

AVAILABLE_MODELS: tuple[str, ...] = tuple(_GRIDS)


def build_estimator(name: str, class_weight: bool, seed: int):
    cw = "balanced" if class_weight else None
    if name == "logistic":
        return LogisticRegression(max_iter=2000, class_weight=cw)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, class_weight=cw, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, class_weight=cw, n_jobs=1)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(random_state=seed, class_weight=cw,
                                              early_stopping=True, n_iter_no_change=20,
                                              validation_fraction=0.1)
    if name == "knn":
        return KNeighborsClassifier()
    if name == "mlp":
        # Sinir ağı (tablo verisi için). Erken durdurma iç doğrulama kümesiyle çalışır.
        return MLPClassifier(max_iter=500, early_stopping=True, n_iter_no_change=20,
                             random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return EarlyStopWrapper(LGBMClassifier(n_estimators=1000, random_state=seed,
                                               class_weight=cw, verbose=-1), rounds=30, seed=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return EarlyStopWrapper(XGBClassifier(n_estimators=1000, random_state=seed,
                                              eval_metric="logloss"), rounds=30, seed=seed)
    raise ValueError(f"Bilinmeyen model: {name}")


def param_grid(name: str) -> dict[str, list]:
    return {k: list(v) for k, v in _GRIDS[name].items()}


def grid_size(grid: dict[str, list]) -> int:
    return math.prod(len(v) for v in grid.values())
