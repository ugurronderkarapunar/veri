"""Sızıntı eşiği (AUC ≥ 0.99 / |korelasyon| ≥ 0.99) doğrulaması.

Amaç: gerçek sızıntı yakalansın, güçlü ama meşru bir özellik yanlışlıkla atılmasın."""
import numpy as np
import pandas as pd

from mlkit.leak import leak_candidates, single_column_auc


def _binary_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    legit_strong = y * 1.0 + rng.normal(scale=1.0, size=n)     # güçlü ama meşru (AUC ~0.8)
    leak = y + rng.normal(scale=0.001, size=n)                 # hedefin kopyası gibi (AUC ~1)
    noise = rng.normal(size=n)                                 # ilgisiz
    return pd.DataFrame({"legit": legit_strong, "sizinti": leak, "gurultu": noise, "hedef": y})


def test_true_leak_is_flagged_and_legit_strong_feature_is_not():
    df = _binary_frame()
    names = [c for c, _ in leak_candidates(df, "hedef")]
    assert "sizinti" in names
    assert "legit" not in names
    assert "gurultu" not in names


def test_auc_of_legit_feature_is_below_threshold():
    df = _binary_frame()
    assert 0.6 < single_column_auc(df["legit"], df["hedef"]) < 0.95


def test_numeric_target_leak_by_correlation():
    rng = np.random.default_rng(5)
    n = 400
    y = rng.normal(size=n)
    df = pd.DataFrame({"kopya": y * 2 + 0.0001 * rng.normal(size=n),      # neredeyse aynı
                       "ilgili": y + rng.normal(scale=1.0, size=n),        # ilgili ama kusurlu (r ~0.7)
                       "hedef": y})
    names = [c for c, _ in leak_candidates(df, "hedef")]
    assert "kopya" in names
    assert "ilgili" not in names


def test_exclude_argument_skips_columns():
    df = _binary_frame()
    names = [c for c, _ in leak_candidates(df, "hedef", exclude={"sizinti"})]
    assert "sizinti" not in names
