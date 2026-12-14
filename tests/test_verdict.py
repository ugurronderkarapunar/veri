import pandas as pd

from mlkit.suggest import baseline_verdict


def _table(simple_cost, model_cost):
    return pd.DataFrame({
        "yöntem": ["Hiç uyarı verme", "Herkese uyarı ver", "Bizim model"],
        "kaçırılan": [0, 0, 0], "yanlış alarm": [0, 0, 0],
        "toplam maliyet": [simple_cost, simple_cost * 3, model_cost],
    })


def test_clearly_better_model():
    v = baseline_verdict(_table(100.0, 50.0))
    assert v["level"] == "iyi" and "belirgin" in v["title"] and "%50" in v["body"]


def test_similar_model_is_flagged_as_small_gain():
    v = baseline_verdict(_table(100.0, 95.0))
    assert v["level"] == "benzer" and "%5" in v["body"]


def test_worse_model_is_not_recommended():
    v = baseline_verdict(_table(100.0, 120.0))
    assert v["level"] == "kotu" and "önerilmez" in v["title"] and "%20" in v["body"]


def test_missing_model_row_raises():
    import pytest
    with pytest.raises(ValueError):
        baseline_verdict(_table(100.0, 50.0).iloc[:2])
