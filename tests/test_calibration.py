import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run


def test_isotonic_calibration_runs_and_reports_raw_brier():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.7, size=n) > 0).astype(int)
    df = pd.DataFrame({"x": x, "y": y})
    cfg = PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3,
                         calibration="isotonic")
    res = run(cfg, df)
    assert res.brier_raw is not None and 0 <= res.brier_raw <= 1
    assert res.test_proba.shape == (res.n_test, 2)
    assert res.test_X.shape[0] == res.n_test
    assert len(res.reference) == res.n_train


def test_no_calibration_leaves_raw_brier_empty():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.integers(0, 2, 200)})
    res = run(PipelineConfig(target="y", models=("logistic",), search_iter=2, cv_folds=3), df)
    assert res.brier_raw is None
