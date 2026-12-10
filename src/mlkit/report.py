"""Rapor çıktıları: Markdown ve Excel. Sonuç nesnesinden üretilir, hiçbir hesap yapmaz."""
from __future__ import annotations

import io

import pandas as pd

from .runner import RunResult

_LABELS = {"f1": "F1", "recall": "Recall (yakalama)", "precision": "Precision (isabet)",
           "accuracy": "Doğruluk", "roc_auc": "ROC AUC", "pr_auc": "PR AUC",
           "expected_cost": "Toplam maliyet (test)", "threshold": "Eşik",
           "f1_macro": "F1 macro", "roc_auc_ovr": "ROC AUC (ovr)"}


def summary_table(res: RunResult) -> pd.DataFrame:
    rows = [("Hedef", res.config.target), ("Problem tipi", res.problem_type),
            ("En iyi model", res.best_model), ("Eğitim satırı", res.n_train),
            ("Test satırı", res.n_test), ("Bölme", res.split_info.get("method"))]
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
             "## Model karşılaştırması (eğitim CV)", _md_table(res.cv_table.round(4)), "",
             "## Veri sağlığı"]
    if res.ci_table is not None:
        parts += ["", "## Belirsizlik aralıkları (test, %95)", _md_table(res.ci_table), ""]
    if res.baseline is not None:
        parts += ["## Basit referanslarla maliyet karşılaştırması", _md_table(res.baseline.round(2)), ""]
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
