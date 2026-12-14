import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run


def test_run_sets_suspects_with_flagged_rows():
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    y = (x > 0).astype(int)
    y[:5] = 1 - y[:5]          # bilerek yanlış etiketlenmiş satırlar
    df = pd.DataFrame({"x": x, "y": y})
    res = run(PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3), df)
    assert isinstance(res.suspects, pd.DataFrame)
    assert {"satir", "y", "etiketin_olasiligi"} <= set(res.suspects.columns)
    assert (res.suspects["etiketin_olasiligi"] < 0.05).all()
    assert len(res.suspects) <= 200


def test_multiclass_has_no_suspect_table():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(size=240), "y": rng.integers(0, 3, 240)})
    res = run(PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3), df)
    assert res.suspects is None
