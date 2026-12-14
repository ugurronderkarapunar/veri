import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run
from mlkit.regression import RegressionConfig, run_regression
from mlkit.transformers import Winsorizer


def test_winsorizer_clips_to_train_quantiles_and_keeps_nan():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [1000.0], [np.nan]])
    w = Winsorizer(0.0, 0.8).fit(X[:4])          # sınırlar yalnızca ilk 4 satırdan
    out = w.transform(X)
    assert np.isclose(out[4, 0], 3.4)             # 1000 → eğitim %80 sınırı (0.8 çeyreği = 3.4)
    assert np.isnan(out[5, 0])                    # boş değer korunur


def test_winsorize_option_runs_end_to_end():
    rng = np.random.default_rng(1)
    n = 200
    x = rng.normal(size=n)
    x[:5] = 500.0                                 # aşırı aykırı değerler
    y = (x + rng.normal(scale=0.5, size=n) > 0).astype(int)
    df = pd.DataFrame({"x": x, "hedef": y})
    cfg = PipelineConfig(target="hedef", models=("logistic",), search_iter=2, cv_folds=3, outlier="winsorize")
    res = run(cfg, df)
    assert 0 <= res.test_metrics.get("roc_auc", 0.5) <= 1


def test_regression_outlier_option_runs():
    rng = np.random.default_rng(2)
    n = 150
    x = rng.normal(size=n)
    x[:3] = -800.0
    y = 2 * x + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"x": x, "hedef": y})
    cfg = RegressionConfig(target="hedef", models=("ridge",), search_iter=2, cv_folds=3, outlier="winsorize")
    res = run_regression(cfg, df)
    assert np.isfinite(res.test_metrics["MAE"])
