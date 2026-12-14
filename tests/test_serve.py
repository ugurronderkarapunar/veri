import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlkit import PipelineConfig, run  # noqa: E402
from mlkit.persist import save_model  # noqa: E402
from mlkit.serve import create_app  # noqa: E402


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=300), "y": (x > 0).astype(int)})
    res = run(PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3), df)
    path = tmp_path_factory.mktemp("m") / "model.joblib"
    path.write_bytes(save_model(res))
    return path


def test_health_without_model():
    client = TestClient(create_app(None))
    assert client.get("/health").json() == {"status": "ok", "model_loaded": False}
    assert client.post("/predict", json={"rows": [{"x": 1.0}]}).status_code == 503


def test_model_info_and_predict(model_file):
    client = TestClient(create_app(str(model_file)))
    info = client.get("/model").json()
    assert info["problem_type"] == "binary"
    assert set(info["feature_columns"]) == {"x", "z"}
    resp = client.post("/predict", json={"rows": [{"x": 2.0, "z": 0.0}, {"x": -2.0, "z": 0.0}]})
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert len(preds) == 2
    assert {"tahmin", "olasilik_pozitif"} <= set(preds[0])
    assert preds[0]["olasilik_pozitif"] > preds[1]["olasilik_pozitif"]


def test_missing_column_is_422(model_file):
    client = TestClient(create_app(str(model_file)))
    resp = client.post("/predict", json={"rows": [{"x": 1.0}]})
    assert resp.status_code == 422


def test_empty_rows_rejected(model_file):
    client = TestClient(create_app(str(model_file)))
    assert client.post("/predict", json={"rows": []}).status_code == 422


def test_api_key_required_when_configured(model_file):
    client = TestClient(create_app(str(model_file), api_key="gizli-123"))
    body = {"rows": [{"x": 1.0, "z": 0.0}]}
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=body).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert client.post("/predict", json=body, headers={"X-API-Key": "gizli-123"}).status_code == 200
