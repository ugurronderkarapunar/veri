"""Model servisi (FastAPI). Eğitilmiş bir .joblib modelini HTTP üzerinden tahmin için sunar.

Çalıştırma:
    MLKIT_MODEL_PATH=model/mlkit_model.joblib uvicorn mlkit.serve:app --port 8000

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

from .persist import load_model
from .predict import predict_table

try:
    from fastapi import FastAPI, HTTPException
except ImportError as exc:  # pragma: no cover - servis bağımlılığı isteğe bağlıdır
    raise ImportError("Servis için: pip install 'mlkit[serve]'") from exc

MAX_ROWS_PER_REQUEST = 10_000


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=MAX_ROWS_PER_REQUEST)


def create_app(model_path: str | None) -> FastAPI:
    app = FastAPI(title="mlkit", version="0.1.0")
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

    @app.get("/model")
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

    @app.post("/predict")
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


app = create_app(os.environ.get("MLKIT_MODEL_PATH"))
