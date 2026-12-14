"""Eğitilmiş modeli dosyaya kaydetme ve geri yükleme.

Format: joblib (pickle tabanlı). UYARI: Yalnızca kendi ürettiğiniz dosyaları yükleyin.
Güvenilmeyen bir kaynaktan gelen .joblib dosyası, yüklendiğinde kod çalıştırabilir.
"""
from __future__ import annotations

import io

import joblib
import sklearn

from .runner import RunResult

FORMAT = "mlkit-model"
FORMAT_VERSION = 1


def save_model(res: RunResult) -> bytes:
    buf = io.BytesIO()
    joblib.dump({"format": FORMAT, "format_version": FORMAT_VERSION,
                 "sklearn_version": sklearn.__version__, "result": res}, buf, compress=3)
    return buf.getvalue()


def load_model(data: bytes) -> tuple[RunResult, list[str]]:
    """Kaydedilmiş modeli RunResult olarak döndürür. İkinci değer uyarı listesidir (ör. sürüm farkı)."""
    bundle = joblib.load(io.BytesIO(data))
    if not isinstance(bundle, dict) or bundle.get("format") != FORMAT:
        raise ValueError("Bu dosya mlkit model dosyası değil.")
    if bundle.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Desteklenmeyen model sürümü: {bundle.get('format_version')}")
    warnings = []
    if bundle.get("sklearn_version") != sklearn.__version__:
        warnings.append(f"Model scikit-learn {bundle.get('sklearn_version')} ile eğitildi, "
                        f"şu an {sklearn.__version__} kurulu. Sonuçlar hafif değişebilir.")
    return bundle["result"], warnings
