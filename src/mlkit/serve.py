"""Model servisi (FastAPI). Eğitilmiş bir .joblib modelini HTTP üzerinden tahmin için sunar.

Çalıştırma:
    MLKIT_MODEL_PATH=model/mlkit_model.joblib MLKIT_API_KEY=gizli-anahtar uvicorn mlkit.serve:app --port 8000

Canlıda MLKIT_API_KEY mutlaka ayarlanmalı; yoksa /predict herkese açık olur.

Uç noktalar:
    GET  /health   servis ve model durumu
    GET  /model    modelin özeti (hedef, sınıflar, eşik, beklenen kolonlar)
    POST /predict  {"rows": [{"kolon": değer, ...}, ...]} → tahminler

UYARI: Model dosyası pickle tabanlıdır. Yalnızca kendi ürettiğiniz dosyaları yükleyin.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

try:
    from fastapi import Depends, FastAPI, HTTPException, Security
    from fastapi.security import APIKeyHeader
except ImportError as exc:  # pragma: no cover - servis bağımlılığı isteğe bağlıdır
    raise ImportError("Servis için: pip install 'mlkit[serve]'") from exc

from .persist import load_model
from .predict import predict_table

MAX_ROWS_PER_REQUEST = 10_000


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_ROWS_PER_REQUEST)


def create_app(model_path: str | None, api_key: str | None = None) -> FastAPI:
    """api_key verilirse /predict ve /model yalnızca X-API-Key başlığıyla çalışır (/health açık kalır)."""
    app = FastAPI(title="mlkit", version="0.1.0")
    header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def check_key(key: str | None = Security(header)):
        if api_key and key != api_key:
            raise HTTPException(401, "Geçersiz veya eksik X-API-Key")
    state: dict[str, Any] = {"res": None, "warnings": []}
    if model_path:
        res, warnings = load_model(Path(model_path).read_bytes())
        state["res"], state["warnings"] = res, warnings

    def loaded():
        if state["res"] is None:
            raise HTTPException(503, "Model yüklü değil. MLKIT_MODEL_PATH ayarlayın.")
        return state["res"]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": state["res"] is not None}

    @app.get("/model", dependencies=[Depends(check_key)])
    def model_info():
        res = loaded()
        info = {
            "problem_type": res.problem_type,
            "target": res.config.target,
            "best_model": res.best_model,
            "classes": [str(c) for c in res.classes],
            "feature_columns": list(res.feature_columns),
            "n_train": res.n_train,
            "warnings": state["warnings"],
        }
        if res.problem_type == "binary":
            info["positive_label"] = str(res.positive_label)
            info["threshold"] = res.threshold.threshold
        return info

    @app.post("/predict", dependencies=[Depends(check_key)])
    def predict(req: PredictRequest):
        res = loaded()
        X = pd.DataFrame(req.rows)
        try:
            out = predict_table(res, X)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        new_cols = out.iloc[:, len(X.columns):]
        return {"predictions": new_cols.to_dict(orient="records")}

    return app


app = create_app(os.environ.get("MLKIT_MODEL_PATH"), api_key=os.environ.get("MLKIT_API_KEY") or None)
