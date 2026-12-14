"""İleri doğrulama: iç içe CV ve zaman geri testi. Ağırdır, bu yüzden arayüzde ayrıca çalıştırılır."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import PipelineConfig
from .parsing import parse_dates
from .runner import _prepare, run


def nested_cv(cfg: PipelineConfig, df: pd.DataFrame, outer_folds: int = 3) -> pd.DataFrame:
    """İç içe CV: Her dış katta, dış test verisi hiç görülmeden model + eşik seçilir ve dış teste uygulanır.
    Sonuçtaki ortalama, 'bu yöntem yeni veride ortalama ne yapar' sorusunun iyimser olmayan cevabıdır."""
    if cfg.time_col or cfg.group_col:
        raise ValueError("İç içe CV şu an rastgele bölme için tanımlı (zaman/grup seçili değil olmalı)")
    data = _prepare(cfg, df)
    y = data[cfg.target]
    skf = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=cfg.seed)
    rows = []
    for k, (tr, te) in enumerate(skf.split(data, y), 1):
        res = run(cfg, data.iloc[tr])
        if res.problem_type != "binary":
            raise ValueError("İç içe CV şu an yalnızca ikili hedef için")
        test = data.iloc[te]
        X = test.drop(columns=[cfg.target])
        yt = (test[cfg.target] == res.positive_label).astype(int).to_numpy()
        p = res.pipeline.predict_proba(X[res.feature_columns])[:, 1]
        pred = (p >= res.threshold.threshold).astype(int)
        rows.append({"dış kat": k, "F1": round(f1_score(yt, pred, zero_division=0), 4),
                     "ROC AUC": round(roc_auc_score(yt, p), 4) if len(np.unique(yt)) == 2 else np.nan,
                     "seçilen eşik": round(res.threshold.threshold, 2),
                     "seçilen model": res.best_model})
    return pd.DataFrame(rows)


def backtest(cfg: PipelineConfig, df: pd.DataFrame, windows: int = 3) -> pd.DataFrame:
    """Zaman geri testi: veri zamanla genişleyen pencerelerle ayrı ayrı sınanır.
    Her pencere, o güne kadarki veriyle eğitilip ondan sonraki dönemde test edilir."""
    if not cfg.time_col:
        raise ValueError("Zaman geri testi için zaman kolonu gerekli")
    data = _prepare(cfg, df)
    n = len(data)
    cuts = np.linspace(n * 0.5, n, windows + 1)[1:].astype(int)
    times = parse_dates(data[cfg.time_col])
    rows = []
    for k, cut in enumerate(cuts, 1):
        sub = data.iloc[:cut]
        res = run(dataclasses.replace(cfg, max_rows=max(cut, cfg.max_rows)), sub)
        m = res.test_metrics
        rows.append({"pencere": k, "eğitim+test satırı": int(cut),
                     "test başı": res.split_info["test_start"],
                     "test sonu": str(times.iloc[cut - 1]),
                     "F1": round(m.get("f1", np.nan), 4),
                     "yakalama": round(m.get("recall", np.nan), 4),
                     "isabet": round(m.get("precision", np.nan), 4),
                     "maliyet": round(m.get("expected_cost", np.nan), 2),
                     "model": res.best_model})
    return pd.DataFrame(rows)


def _positive_binary(train: pd.DataFrame, target: str) -> np.ndarray:
    classes = sorted(pd.unique(train[target]))
    if len(classes) != 2:
        raise ValueError("Bu analiz şu an yalnızca ikili hedef için")
    return (train[target] == classes[-1]).astype(int).to_numpy()


def feature_stability(cfg: PipelineConfig, df: pd.DataFrame, seeds=(1, 2, 3)):
    """Özellik seçimi farklı rastgele bölmelerde aynı kolonları seçiyor mu?
    Jaccard benzerliği 1'e yakınsa seçim kararlı; düşükse seçilen kolonlara güvenmeyin."""
    from itertools import combinations

    from .runner import _prepare, _split
    from .selection import select_features

    data = _prepare(cfg, df)
    train, _, _, _ = _split(cfg, data)
    X = train.drop(columns=[cfg.target] + ([cfg.group_col] if cfg.group_col else []))
    y = _positive_binary(train, cfg.target)
    sets = {s: set(select_features(cfg, X, y, seed=s)) for s in seeds}
    candidates = sorted(set().union(*sets.values()))
    table = pd.DataFrame({f"seed {s}": [c in sets[s] for c in candidates] for s in seeds},
                         index=candidates)
    jac = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in combinations(sets.values(), 2)]
    return table, float(np.mean(jac))


def label_noise_test(cfg: PipelineConfig, df: pd.DataFrame, shares=(0.0, 0.05, 0.10, 0.20),
                     seed: int = 42) -> pd.DataFrame:
    """Eğitim etiketlerinin bir kısmı bilerek yanlış yapılınca model ne kadar bozuluyor?
    Test verisi temiz tutulur; yalnızca eğitim etiketleri bozulur."""
    from .runner import _fit_split, _prepare, _split

    data = _prepare(cfg, df)
    train, test, cv, info = _split(cfg, data)
    classes = sorted(pd.unique(train[cfg.target]))
    rng = np.random.default_rng(seed)
    rows = []
    for s in shares:
        t = train.copy()
        vals = t[cfg.target].to_numpy(copy=True)
        for i in rng.choice(len(t), int(round(s * len(t))), replace=False):
            vals[i] = rng.choice([c for c in classes if c != vals[i]])
        t[cfg.target] = vals
        res = _fit_split(cfg, t, test, cv, info, [], None)
        m = res.test_metrics
        rows.append({"bozulan etiket %": round(s * 100, 1),
                     "F1": round(m.get("f1", m.get("f1_macro", float("nan"))), 4),
                     "maliyet": round(m.get("expected_cost", float("nan")), 2),
                     "en iyi model": res.best_model})
    return pd.DataFrame(rows)


def class_weight_experiment(cfg: PipelineConfig, df: pd.DataFrame) -> pd.DataFrame:
    """Sınıf ağırlığı açık mı kapalı mı? İkisi de aynı veride ölçülür; eşik her seferinde maliyetle seçilir.
    Sonuç, dengesizlik düzeltmesinin maliyet eşiğiyle birlikte gerçekten yardımcı olup olmadığını gösterir."""
    rows = []
    for cw in (True, False):
        res = run(dataclasses.replace(cfg, class_weight=cw), df)
        m = res.test_metrics
        rows.append({"sınıf ağırlığı": "açık (balanced)" if cw else "kapalı",
                     "eşik": round(res.threshold.threshold, 2),
                     "F1": round(m["f1"], 4), "yakalama": round(m["recall"], 4),
                     "isabet": round(m["precision"], 4), "maliyet": round(m["expected_cost"], 2)})
    return pd.DataFrame(rows)
