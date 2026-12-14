import numpy as np
import pandas as pd

from mlkit.auto import auto_plan
from mlkit.leak import leak_candidates, single_column_auc


def _df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x > 0).astype(int)
    return pd.DataFrame({"x": x, "kopya": y * 5 + rng.normal(scale=0.01, size=n),
                         "gurultu": rng.normal(size=n), "y": y})


def test_auc_and_candidates():
    df = _df()
    assert single_column_auc(df["kopya"], df["y"]) > 0.99
    cands = [c for c, _ in leak_candidates(df, "y")]
    assert "kopya" in cands and "gurultu" not in cands


def test_non_binary_target_has_no_candidates():
    df = _df()
    df["y3"] = np.arange(len(df)) % 3
    assert leak_candidates(df, "y3") == []


def test_keep_leaks_prevents_auto_drop():
    df = _df()
    dropped_default = auto_plan(df, "y").dropped
    assert "kopya" in dropped_default
    kept = auto_plan(df, "y", keep_leaks=("kopya",)).dropped
    assert "kopya" not in kept
