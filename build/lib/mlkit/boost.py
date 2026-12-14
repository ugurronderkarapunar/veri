"""Erken durdurma sarmalayıcısı (LightGBM ve XGBoost).

Eğitim verisinin bir kısmı İÇ doğrulama olarak ayrılır; boosting turları bu kümede izlenir. İyileşme
durunca eğitim durur. Test verisi bu süreçte hiç kullanılmaz.

Küçük veri kuralları (gürültüyü azaltmak için):
- Doğrulama payı en az MIN_VAL_ROWS satır, en fazla %30 olur. Küçük veride %15 çok az satır demektir.
- Eğitim verisi MIN_TRAIN_FOR_ES satırdan azsa erken durdurma kapatılır; sabit FALLBACK_TREES tur kullanılır.
  Böyle bir veride doğrulama kümesi tek bir şanslı bölünmeden ibaret olur ve durma noktası güvenilmez."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import train_test_split

MIN_TRAIN_FOR_ES = 200
MIN_VAL_ROWS = 40
FALLBACK_TREES = 200


class EarlyStopWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator=None, rounds: int = 30, val_fraction: float = 0.15, seed: int = 42):
        self.estimator = estimator
        self.rounds = rounds
        self.val_fraction = val_fraction
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        n = len(y)
        est = clone(self.estimator)
        self.early_stopped_ = False
        if n < MIN_TRAIN_FOR_ES:
            est.set_params(n_estimators=FALLBACK_TREES)
            est.fit(X, y)
        else:
            n_val = min(max(int(round(self.val_fraction * n)), MIN_VAL_ROWS), int(0.3 * n))
            try:
                Xa, Xv, ya, yv = train_test_split(X, y, test_size=n_val, stratify=y,
                                                  random_state=self.seed)
            except ValueError:
                Xa, Xv, ya, yv = train_test_split(X, y, test_size=n_val, random_state=self.seed)
            if type(est).__module__.startswith("lightgbm"):
                import lightgbm as lgb
                est.fit(Xa, ya, eval_X=Xv, eval_y=yv,
                        callbacks=[lgb.early_stopping(self.rounds, verbose=False)])
            else:  # xgboost
                est.set_params(early_stopping_rounds=self.rounds)
                est.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
            self.early_stopped_ = True
        self.estimator_ = est
        self.classes_ = est.classes_
        self.best_iteration_ = getattr(est, "best_iteration_", None) or getattr(est, "best_iteration", None)
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        from sklearn.utils import ClassifierTags
        tags.classifier_tags = ClassifierTags()
        return tags

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)
