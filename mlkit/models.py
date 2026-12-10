"""Aday modeller ve arama uzayları. Estimator'ı tek yerde kurar."""
from __future__ import annotations

import math

from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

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
    "knn": {"model__n_neighbors": [3, 5, 11, 21],
            "model__weights": ["uniform", "distance"]},
}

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
        return HistGradientBoostingClassifier(random_state=seed, class_weight=cw)
    if name == "knn":
        return KNeighborsClassifier()
    raise ValueError(f"Bilinmeyen model: {name}")


def param_grid(name: str) -> dict[str, list]:
    return {k: list(v) for k, v in _GRIDS[name].items()}


def grid_size(grid: dict[str, list]) -> int:
    return math.prod(len(v) for v in grid.values())
