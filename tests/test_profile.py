import numpy as np
import pandas as pd

from mlkit.auto import auto_plan
from mlkit.profile import missing_features, outlier_features, outlier_share, profile


def test_outlier_share_detects_extremes_only():
    rng = np.random.default_rng(0)
    s = pd.Series(np.r_[rng.normal(size=195), [50, 60, -70, 80, 90]])
    assert 0.02 <= outlier_share(s) <= 0.05


def test_profile_reports_missing_and_outliers():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": ["x", "y", None, "x"], "hedef": [0, 1, 0, 1]})
    p = profile(df, "hedef").set_index("kolon")
    assert p.loc["a", "boş %"] == 25.0
    assert p.loc["hedef", "not"] == "hedef"


def test_auto_plan_adds_missing_and_outlier_decisions():
    rng = np.random.default_rng(4)
    n = 300
    x = rng.normal(size=n)
    x[:20] = 900.0                        # aykırı değerler (%6.7)
    z = rng.normal(size=n)
    z[::4] = np.nan                       # %25 boş
    y = ((x + np.nan_to_num(z)) > 0).astype(int)
    df = pd.DataFrame({"x": x, "z": z, "hedef": y})
    plan = auto_plan(df, "hedef", budget="hızlı")
    topics = [t for t, _ in plan.decisions]
    assert "aykırı değerler" in topics
    assert "boş değerler" in topics
    assert plan.config.outlier == "winsorize"
    assert missing_features(df, "hedef")[0][0] == "z"
    assert "x" in outlier_features(df, "hedef")
