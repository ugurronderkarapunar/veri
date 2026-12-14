import numpy as np
import pandas as pd

from mlkit.profile import outlier_share, profile


def test_outlier_share_detects_extremes_only():
    rng = np.random.default_rng(0)
    s = pd.Series(np.r_[rng.normal(size=195), [50, 60, -70, 80, 90]])
    assert 0.02 <= outlier_share(s) <= 0.05


def test_profile_reports_missing_and_outliers():
    df = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": ["x", "y", None, "x"]})
    p = profile(df).set_index("kolon")
    assert p.loc["a", "boş %"] == 25.0
    assert p.loc["b", "tür"] == "metin/kategori"
