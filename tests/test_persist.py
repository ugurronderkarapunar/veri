import io

import joblib
import numpy as np
import pandas as pd
import pytest

from mlkit import PipelineConfig, run
from mlkit.persist import load_model, save_model
from mlkit.predict import predict_table


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(0)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n),
                       "y": (x + rng.normal(scale=0.5, size=n) > 0).astype(int)})
    cfg = PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3)
    return run(cfg, df), df


def test_roundtrip_predicts_same_as_original(trained):
    res, df = trained
    loaded, warnings = load_model(save_model(res))
    assert warnings == []
    X = df.drop(columns=["y"])
    a = predict_table(res, X)["olasilik_pozitif"].to_numpy()
    b = predict_table(loaded, X)["olasilik_pozitif"].to_numpy()
    assert np.allclose(a, b)
    assert loaded.threshold.threshold == res.threshold.threshold


def test_rejects_foreign_joblib(trained):
    buf = io.BytesIO()
    joblib.dump({"hello": 1}, buf)
    with pytest.raises(ValueError, match="mlkit model dosyası değil"):
        load_model(buf.getvalue())


def test_warns_on_sklearn_version_mismatch(trained):
    res, _ = trained
    buf = io.BytesIO()
    joblib.dump({"format": "mlkit-model", "format_version": 1,
                 "sklearn_version": "0.0.1", "result": res}, buf)
    _, warnings = load_model(buf.getvalue())
    assert warnings and "0.0.1" in warnings[0]


def test_capacity_table_values():
    from mlkit.evaluation import capacity_table
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    p = [0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    row = capacity_table(y, p, fractions=(0.2,)).iloc[0]
    assert row["incelenen_satir"] == 2 and row["yakalanan_pozitif"] == 2
    assert row["precision"] == 1.0 and row["recall"] == 1.0
    assert row["lift"] == 5.0
