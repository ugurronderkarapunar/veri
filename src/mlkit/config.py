"""Pipeline ayarları. Frozen dataclass: bir kez kurulur, çalışma sırasında değişmez.
Global değişken yok; iki çağrı birbirinin ayarını etkilemez."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .models import AVAILABLE_MODELS

SELECTION_METRICS = ("f1", "roc_auc", "pr_auc", "accuracy")


@dataclass(frozen=True)
class CustomFeature:
    """Yeni değişken. expression yalnızca kolon adları, + - * /, sayılar ve
    log1p / sqrt / abs fonksiyonlarından oluşabilir (bkz. safe_expr.py)."""
    name: str
    expression: str


@dataclass(frozen=True)
class PipelineConfig:
    target: str
    drop_cols: tuple[str, ...] = ()
    positive_class: Any = None                 # None: ikili hedefte sıralamada son sınıf. 0 geçerli bir değerdir.
    target_labels: tuple[tuple[Any, str], ...] = ()   # ((0, "Geç kalmadı"), (1, "Geç kaldı"))
    time_col: str | None = None                # verilirse zamana göre bölme ve TimeSeriesSplit
    group_col: str | None = None               # aynı grubun satırları ya hep train ya hep test
    locale: Literal["tr", "en"] = "tr"         # metin sayı ayırıcısı: tr → '1.234' = 1234
    fix_text_numbers: bool = True
    expand_dates: bool = True
    drop_missing_above: float = 0.9            # train'de bu oranın üstü boş olan kolon silinir
    add_missing_indicators: bool = True
    missing_indicator_min_ratio: float = 0.05
    numeric_imputer: Literal["median", "mean", "knn"] = "median"
    scaler: Literal["standard", "robust"] = "standard"
    class_weight: bool = True                  # sınıf dengesizliği: destekleyen modellerde 'balanced'
    custom_features: tuple[CustomFeature, ...] = ()
    models: tuple[str, ...] = ("logistic", "random_forest", "hist_gb")
    selection_metric: Literal["f1", "roc_auc", "pr_auc", "accuracy"] = "f1"
    fn_cost: float = 1.0                       # bir kaçırılan vakanın maliyeti (iş birimi)
    fp_cost: float = 1.0                       # bir yanlış alarmın maliyeti (iş birimi)
    test_size: float = 0.2
    cv_folds: int = 5
    search_iter: int = 10                      # RandomizedSearchCV deneme sayısı (model başına)
    max_rows: int = 100_000                    # performans: daha büyük veri örneklenir
    seed: int = 42

    def __post_init__(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError("test_size (0,1) aralığında olmalı")
        if self.cv_folds < 2:
            raise ValueError("cv_folds en az 2 olmalı")
        if self.search_iter < 1:
            raise ValueError("search_iter en az 1 olmalı")
        if self.fn_cost < 0 or self.fp_cost < 0:
            raise ValueError("Maliyetler negatif olamaz")
        if not self.models:
            raise ValueError("En az bir model seçilmeli")
        unknown = set(self.models) - set(AVAILABLE_MODELS)
        if unknown:
            raise ValueError(f"Bilinmeyen model(ler): {sorted(unknown)}")
        if not 0 < self.drop_missing_above <= 1:
            raise ValueError("drop_missing_above (0,1] aralığında olmalı")
        if self.time_col and self.group_col:
            raise ValueError("time_col ve group_col birlikte kullanılamaz")
