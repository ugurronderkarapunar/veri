"""Şablon: standartlaştırma kuralları ve dashboard ayarı tek dosyada. Yeni ay verisine tek adımda uygulanır."""
from __future__ import annotations

import json

from .dashboard import dashboard_config_from_json
from .standardize import StandardRules

TEMPLATE_KIND = "mlkit-sablon"


def template_to_json(rules: StandardRules, dashboard: dict | None) -> str:
    doc = {"tur": TEMPLATE_KIND, "surum": 1, "kurallar": json.loads(rules.to_json()),
           "dashboard": dashboard or {}}
    return json.dumps(doc, ensure_ascii=False, indent=2)


def template_from_json(text: str) -> tuple[StandardRules, dict | None]:
    """Şablon ya da düz kural dosyasını okur. Şablonsa dashboard ayarını da döndürür; yoksa None.
    Geçersiz içerikte ValueError verir."""
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Dosya geçerli JSON değil: {exc.msg}") from exc
    if isinstance(doc, dict) and doc.get("tur") == TEMPLATE_KIND:
        if not isinstance(doc.get("kurallar"), dict):
            raise ValueError("Şablonda 'kurallar' bölümü eksik.")
        rules = StandardRules.from_json(json.dumps(doc["kurallar"], ensure_ascii=False))
        dash = doc.get("dashboard") or None
        if dash is not None:
            dash = dashboard_config_from_json(json.dumps(dash, ensure_ascii=False))
        return rules, dash
    return StandardRules.from_json(text), None
