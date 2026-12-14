import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run
from mlkit.suggest import decision_summary, prep_suggestions


def test_flags_constant_id_missing_and_high_cardinality():
    n = 600
    df = pd.DataFrame({
        "sabit": [1] * n,
        "kimlik": [f"K{i}" for i in range(n)],
        "bos": [np.nan] * 300 + [1.0] * 300,
        "sehir": [f"s{i % 80}" for i in range(n)],
        "x": np.arange(n, dtype=float),
    })
    texts = [t for _, t in prep_suggestions(df)]
    joined = " | ".join(texts)
    assert "sabit" in joined and "kimlik" in joined and "boş" in joined and "kategori" in joined
    assert not any("**x**" in t for t in texts)


def test_small_data_warning():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    assert any("kararsız" in t for _, t in prep_suggestions(df))


def test_decision_summary_mentions_recall_precision_and_capacity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=400)
    df = pd.DataFrame({"x": x, "y": (x + rng.normal(scale=0.5, size=400) > 0).astype(int)})
    res = run(PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3), df)
    lines = decision_summary(res)
    assert any("yakalandı" in line for line in lines)
    assert any("gerçekti" in line for line in lines)
    assert any("incelenirse" in line for line in lines)
