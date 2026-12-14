"""Otomatik mod: kullanıcı veriyi ve tahmin edilecek kolonu verir; sistem geri kalan kararları verir.

Her karar `AutoPlan.decisions` içinde (konu, karar ve gerekçe) olarak açıklanır. Kullanıcı
serbest bıraktığı noktalarda (maliyet, kapasite, çıkarılacak kolonlar, model bütçesi) kararı kendisi verir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import PipelineConfig
from .models import AVAILABLE_MODELS
from .privacy import pii_findings
from .profile import MISSING_CAUTION, missing_features, outlier_features
from .regression import REG_MODELS, RegressionConfig

BUDGETS = {
    "hızlı": {"models": ("logistic", "hist_gb"), "cv_folds": 3, "search_iter": 3},
    "standart": {"models": ("logistic", "random_forest", "hist_gb", "mlp"), "cv_folds": 5, "search_iter": 8},
    "kapsamlı": {"models": tuple(AVAILABLE_MODELS), "cv_folds": 5, "search_iter": 20},
}
NEAR_PERFECT_AUC = 0.99
TIME_TOKENS = {"ay", "yil", "gun", "donem", "dönem", "ts"}
TIME_PREFIXES = ("tarih", "date", "zaman", "time")
GROUP_TOKENS = {"id", "kod", "musteri", "müşteri", "urun", "ürün", "cihaz", "hasta", "kisi", "kişi", "customer", "user", "product"}


@dataclass
class AutoPlan:
    task: str                                    # "binary" | "multiclass" | "regression"
    config: PipelineConfig | RegressionConfig
    dropped: dict[str, str] = field(default_factory=dict)       # kolon -> neden
    decisions: list[tuple[str, str]] = field(default_factory=list)


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-zçğıöşü0-9]+", str(name).lower()) if t]


def _has_time_name(name: str) -> bool:
    return any(t in TIME_TOKENS or t.startswith(TIME_PREFIXES) for t in _tokens(name))


def _has_group_name(name: str) -> bool:
    return any(t in GROUP_TOKENS for t in _tokens(name))


def detect_task(y: pd.Series) -> str:
    y = y.dropna()
    if not pd.api.types.is_numeric_dtype(y):
        return "binary" if y.nunique() == 2 else "multiclass"
    if y.nunique() == 2:
        return "binary"
    whole = np.allclose(y, np.round(y))
    if whole and y.nunique() <= 10:
        return "multiclass"
    return "regression"


def detect_time_col(df: pd.DataFrame, target: str) -> str | None:
    n = len(df)
    for col in df.columns:
        if col == target or not _has_time_name(col):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() >= 0.9 and parsed.nunique() > max(10, n * 0.05):
            return col
    return None


def detect_group_col(df: pd.DataFrame, target: str, exclude: set[str]) -> str | None:
    n = len(df)
    for col in df.columns:
        if col == target or col in exclude or not _has_group_name(col):
            continue
        nun = df[col].nunique(dropna=True)
        if 2 <= nun <= n / 3:   # ortalama grup büyüklüğü en az 3: aynı kimlik birden çok satırda geçiyor
            return col
    return None


def auto_plan(df: pd.DataFrame, target: str, *, fn_cost: float | None = None, fp_cost: float | None = None,
              capacity: float | None = None, budget: str = "standart", exclude: tuple = (),
              keep_leaks: tuple = (), seed: int = 42) -> AutoPlan:
    """keep_leaks: sızıntı şüphesi olan ama kullanıcının bilerek dahil ettiği kolonlar (otomatik çıkarılmaz)."""
    if target not in df.columns:
        raise ValueError(f"Hedef kolon yok: {target}")
    if budget not in BUDGETS:
        raise ValueError(f"Bütçe seçenekleri: {list(BUDGETS)}")
    y_raw = df[target].dropna()
    if len(y_raw) < 30:
        raise ValueError("Otomatik mod için en az 30 dolu hedef satırı gerekli")
    n = len(df)
    dropped: dict[str, str] = {}
    decisions: list[tuple[str, str]] = []

    task = detect_task(y_raw)
    task_text = {"binary": "ikili sınıflandırma (iki sınıf)", "multiclass": "çok sınıflı sınıflandırma",
                 "regression": "sayısal tahmin (regresyon)"}[task]
    decisions.append(("görev", f"'{target}' kolonu {task_text} olarak algılandı."))

    for col in exclude:
        if col in df.columns and col != target:
            dropped[col] = "kullanıcı modelden çıkardı"

    for col, why in pii_findings(df):
        if col != target and col not in dropped:
            dropped[col] = f"KVKK: {why}"
    if any(v.startswith("KVKK") for v in dropped.values()):
        decisions.append(("gizlilik", "Kişisel veri olabilecek kolonlar modele girmedi. Bunlar eğitimde kullanılmaz."))

    for col in df.columns:
        if col == target or col in dropped:
            continue
        nun = df[col].nunique(dropna=True)
        if nun <= 1:
            dropped[col] = "sabit kolon (tek değer)"
        elif n >= 20 and nun == n and not pd.api.types.is_float_dtype(df[col]):
            dropped[col] = "her satırda farklı (kimlik); modele girerse ezberlemeye yol açar"
    if any(v.startswith("sabit") or v.startswith("her satır") for v in dropped.values()):
        decisions.append(("veri temizliği", "Sabit ve kimlik gibi kolonlar modelden çıkarıldı."))

    if task != "regression":
        if task == "binary":
            leaks = []
            for col in df.select_dtypes("number").columns:
                if col == target or col in dropped or col in keep_leaks:
                    continue
                pair = pd.DataFrame({"x": df[col], "y": df[target]}).dropna()
                if len(pair) < 30 or pair["y"].nunique() < 2:
                    continue
                yb = (pair["y"].astype(str) == str(sorted(pd.unique(pair["y"]), key=str)[-1])).astype(int)
                auc = roc_auc_score(yb, pair["x"])
                a = max(auc, 1 - auc)
                if a >= NEAR_PERFECT_AUC:
                    dropped[col] = f"tek başına hedefi neredeyse kusursuz ayırıyor (AUC {a:.3f}); sızıntı olabilir"
                    leaks.append(col)
            if leaks:
                decisions.append(("sızıntı", f"Şu kolonlar hedefi tek başına neredeyse kusursuz tahmin ediyor: "
                                             f"{', '.join(leaks)}. Sızıntı olabilirler, modelden çıkarıldılar."))

    # Boş değerler: model medyanla doldurur; oranı yüksek kolonlar için "boş mu" işareti de eklenir.
    miss = missing_features(df, target, set(dropped))
    if miss:
        top = ", ".join(f"{c} (%{r * 100:.0f})" for c, r in miss[:3])
        heavy = [c for c, r in miss if r > MISSING_CAUTION]
        text = (f"Boş değer içeren kolonlar: {top}. Sayısallar medyanla, metinler 'Bilinmiyor' ile doldurulur. Boş oranı "
                "%5'i geçen kolonlarda boşluğun kendisi ayrıca bir işaret olarak modele verilir.")
        if heavy:
            text += f" Şu kolonlarda boşluk çok yüksek (%{MISSING_CAUTION * 100:.0f}'in üstü): {', '.join(heavy)}; "\
                    "bunları kullanmadan önce veri kaynağını kontrol edin."
        decisions.append(("boş değerler", text))

    # Aykırı değerler: eşiği aşan özellikler eğitim sınırlarına kırpılır (sızıntısız, yalnızca eğitimden öğrenilir).
    outliers = outlier_features(df, target, set(dropped))
    outlier_mode = "winsorize" if outliers else "none"
    if outliers:
        decisions.append(("aykırı değerler", f"Aşırı uç değerleri yoğun kolonlar: {', '.join(outliers)}. "
                                              "Eğitim verisinin %1–%99 sınırına kırpılacak; test verisi eğitimi etkilemez."))

    b = BUDGETS[budget]
    decisions.append(("model bütçesi", f"'{budget}' bütçesi: {', '.join(b['models'])} modelleri, "
                                       f"{b['cv_folds']} kat CV, {b['search_iter']} arama denemesi."))

    if task == "regression":
        skew = float(pd.to_numeric(y_raw, errors="coerce").dropna().skew())
        log_target = skew > 1.0
        decisions.append(("hedef dönüşümü", "Hedef çarpık (çarpıklık {:.1f}); log dönüşümüyle eğitilecek."
                          .format(skew) if log_target else "Hedef dengeli; dönüşüm uygulanmadı."))
        cfg = RegressionConfig(target=target, drop_cols=tuple(dropped), models=tuple(
            m for m in b["models"] if m in REG_MODELS) or REG_MODELS, cv_folds=b["cv_folds"],
            search_iter=b["search_iter"], seed=seed, log_target=log_target, outlier=outlier_mode,
            under_cost=fn_cost or 1.0, over_cost=fp_cost or 1.0)
        return AutoPlan(task=task, config=cfg, dropped=dropped, decisions=decisions)

    time_col = detect_time_col(df, target)
    group_col = None if time_col else detect_group_col(df, target, set(dropped))
    if time_col:
        decisions.append(("bölme", f"'{time_col}' zaman kolonu algılandı. Eğitim geçmişte, test gelecekte kalacak şekilde bölünecek."))
    elif group_col:
        decisions.append(("bölme", f"'{group_col}' aynı kimliğin tekrarladığı bir kolon. Aynı grubun satırları ya hep eğitimde ya hep testte olacak."))
    else:
        decisions.append(("bölme", "Zaman ya da grup kolonu bulunmadı; rastgele katmanlı bölme kullanılacak."))

    pos_rate = float((y_raw.astype(str) == str(sorted(pd.unique(y_raw), key=str)[-1])).mean()) if task == "binary" else None
    if task == "binary":
        metric = "pr_auc" if pos_rate < 0.10 else "roc_auc"
        decisions.append(("ölçüt", f"Pozitif sınıf oranı %{pos_rate * 100:.0f}. "
                                   + ("Nadir sınıf olduğu için PR AUC seçildi." if metric == "pr_auc"
                                      else "Dengeli olduğu için ROC AUC seçildi.")))
    else:
        metric = "f1"
        decisions.append(("ölçüt", "Çok sınıflı problemde F1 (makro ortalama) seçildi."))

    fn = fn_cost if fn_cost is not None else 1.0
    fp = fp_cost if fp_cost is not None else 1.0
    if capacity is not None:
        decisions.append(("karar kuralı", f"Kapasite kuralı: en riskli %{capacity * 100:.0f} satır incelenecek. "
                                          "Eşik buna göre seçilir. Maliyetler yalnızca raporlamada kullanılır."))
    elif fn_cost is None and fp_cost is None:
        decisions.append(("karar kuralı", "Maliyet ve kapasite girilmedi. Eşik eşit maliyetle seçilecek; "
                                          "gerçek iş maliyetini girerseniz sonuçlar daha anlamlı olur."))
    else:
        decisions.append(("karar kuralı", f"Eşik, kaçırma maliyeti {fn:g} ve yanlış alarm maliyeti {fp:g} ile seçilecek."))

    calib = "none"
    if task == "binary":
        n_train = int(n * 0.8)
        calib = "isotonic" if n_train >= 1000 else "sigmoid"
        decisions.append(("olasılık düzeltme", f"Eğitim satırı ~{n_train}. "
                                               + ("Yeterli veri olduğu için isotonic kalibrasyon."
                                                  if calib == "isotonic" else "Az veri olduğu için Platt (sigmoid) kalibrasyon.")))

    cfg = PipelineConfig(
        target=target, drop_cols=tuple(dropped), time_col=time_col, group_col=group_col,
        models=b["models"], cv_folds=b["cv_folds"], search_iter=b["search_iter"],
        selection_metric=metric, fn_cost=fn, fp_cost=fp, capacity=capacity,
        calibration=calib, outlier=outlier_mode, seed=seed)
    return AutoPlan(task=task, config=cfg, dropped=dropped, decisions=decisions)
