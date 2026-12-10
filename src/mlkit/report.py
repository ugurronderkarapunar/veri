"""Rapor ve kayıt çıktıları: Markdown, Excel, model kartı, deney kaydı."""
from __future__ import annotations

import io
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from .runner import RunResult

_LABELS = {"f1": "F1", "recall": "Recall (yakalama)", "precision": "Precision (isabet)",
           "accuracy": "Doğruluk", "roc_auc": "ROC AUC", "pr_auc": "PR AUC",
           "expected_cost": "Toplam maliyet (test)", "threshold": "Eşik",
           "f1_macro": "F1 macro", "roc_auc_ovr": "ROC AUC (ovr)"}


def summary_table(res: RunResult) -> pd.DataFrame:
    rows = [("Hedef", res.config.target), ("Problem tipi", res.problem_type),
            ("En iyi model", res.best_model), ("Eğitim satırı", res.n_train),
            ("Test satırı", res.n_test), ("Bölme", res.split_info.get("method")),
            ("Kalibrasyon", res.config.calibration)]
    if res.problem_type == "binary":
        rows += [("Pozitif sınıf", res.display_name(res.positive_label)),
                 ("FN maliyeti", res.config.fn_cost), ("FP maliyeti", res.config.fp_cost)]
    for k, v in res.test_metrics.items():
        rows.append((_LABELS.get(k, k), round(v, 4) if isinstance(v, float) else v))
    return pd.DataFrame(rows, columns=["alan", "değer"])


def _md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def to_markdown(res: RunResult, notes: dict | None = None) -> str:
    parts = ["# mlkit raporu", "", "## Özet", _md_table(summary_table(res)), "",
             "## Model karşılaştırması (eğitim CV)", _md_table(res.cv_table.round(4)), ""]
    if res.ci_table is not None:
        parts += ["## Belirsizlik aralıkları (test, %95)", _md_table(res.ci_table), ""]
    if res.baseline is not None:
        parts += ["## Basit referanslarla maliyet karşılaştırması", _md_table(res.baseline.round(2)), ""]
    parts += ["## Veri sağlığı"]
    parts += [f"- **{f.level}** {f.title}: {f.detail} {f.advice}".rstrip() for f in res.findings]
    notes = {k: v for k, v in (notes or {}).items() if v}
    if notes:
        parts += ["", "## Kolon açıklamaları",
                  _md_table(pd.DataFrame(list(notes.items()), columns=["kolon", "açıklama"]))]
    parts += ["", "Not: Test sonuçları eğitimde seçilen eşikle hesaplandı. Eşik, eğitim verisinin "
              "çapraz doğrulama tahminlerinden maliyet ile seçildi."]
    return "\n".join(parts)


def to_excel_bytes(res: RunResult) -> bytes:
    buf = io.BytesIO()
    findings = pd.DataFrame([{"seviye": f.level, "başlık": f.title, "ayrıntı": f.detail,
                              "öneri": f.advice} for f in res.findings])
    names = [res.display_name(c) for c in res.classes]
    cm = pd.DataFrame(res.confusion, index=[f"Gerçek: {n}" for n in names],
                      columns=[f"Tahmin: {n}" for n in names])
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary_table(res).to_excel(w, sheet_name="Özet", index=False)
        res.cv_table.to_excel(w, sheet_name="Model karşılaştırması", index=False)
        cm.to_excel(w, sheet_name="Karışıklık matrisi")
        findings.to_excel(w, sheet_name="Veri sağlığı", index=False)
    return buf.getvalue()


def model_card(res: RunResult) -> str:
    """Modelin kimlik kartı: ne için, hangi veriyle, ne kadar iyi, nerede kullanılmamalı."""
    c = res.config
    warn = [f.title for f in res.findings if f.level in ("KRİTİK", "UYARI")]
    m = res.test_metrics
    lines = [
        "# Model kartı", "",
        "## Amaç",
        f"'{c.target}' kolonunu tahmin etmek. Pozitif sınıf: "
        f"{res.display_name(res.positive_label) if res.positive_label is not None else 'çok sınıflı'}.",
        "",
        "## Veri",
        f"Eğitim: {res.n_train} satır, test: {res.n_test} satır, bölme: {res.split_info.get('method')}.",
        f"Kullanılan özellik sayısı: {len(res.feature_columns)}.",
        "",
        "## Model ve ayarlar",
        f"En iyi model: {res.best_model}. Kalibrasyon: {c.calibration}. "
        f"Kategorik kodlama: {c.categorical_encoding}. Aykırı değer: {c.outlier}.",
        "",
        "## Başarı (test verisi, bir kez ölçüldü)",
    ]
    lines += [f"- {_LABELS.get(k, k)}: {round(v, 4) if isinstance(v, float) else v}"
              for k, v in m.items()]
    if res.brier is not None:
        lines.append(f"- Brier skoru: {res.brier:.4f}")
    lines += ["", "## Sınırlar ve uyarılar"]
    lines += [f"- {w}" for w in warn] or ["- Otomatik kontrollerde kritik uyarı çıkmadı."]
    lines += [
        "",
        "## Kullanım kısıtları",
        "- Yeni verinin dağılımı eğitim verisinden çok farklıysa sonuçlar güvenilmez (kayma kontrolü yapın).",
        "- Karar eşiği, girilen FN/FP maliyetlerine bağlıdır. Maliyet değişirse eşik değişir.",
        "- Alt grup sonuçlarına bakmadan genel başarıyla karar vermeyin.",
        "- Bu model bir insan kararının yerine değil, desteği için tasarlanmıştır.",
    ]
    return "\n".join(lines)


def experiment_record(res: RunResult, fingerprint: int) -> dict:
    """Bir çalıştırmanın tekrar üretilebilmesi için kayıt: ayarlar, sonuç, veri parmak izi, sürümler."""
    c = res.config
    m = res.test_metrics
    return {
        "zaman": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "veri_parmak_izi": int(fingerprint),
        "hedef": c.target,
        "model": res.best_model,
        "seçim_metriği": c.selection_metric,
        "F1": round(m.get("f1", float("nan")), 4),
        "maliyet": round(m.get("expected_cost", float("nan")), 2),
        "eşik": round(res.threshold.threshold, 2) if res.threshold else None,
        "kalibrasyon": c.calibration,
        "kodlama": c.categorical_encoding,
        "tohum": c.seed,
        "sürümler": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "ayarlar": repr(c),
    }
