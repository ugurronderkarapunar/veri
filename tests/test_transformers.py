import numpy as np
import pandas as pd
import pytest

from mlkit.config import CustomFeature, PipelineConfig
from mlkit.safe_expr import FeatureError, eval_expression
from mlkit.transformers import CustomFeatures, MissingIndicator, build_preprocessor


def test_missing_indicator_columns_fixed_on_train():
    """Train'de boşluk yok → test'te boşluk olsa bile işaret üretilmez (train'den öğrenilir)."""
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    test = pd.DataFrame({"x": [np.nan, 2.0]})
    mi = MissingIndicator(min_ratio=0.05).fit(train)
    assert mi.columns_ == []
    assert "x_eksik" not in mi.transform(test).columns


def test_custom_feature_fill_uses_train_median_only():
    """Test'teki uç değer dolguyu değiştirmemeli."""
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    test = pd.DataFrame({"x": [np.nan]})
    cf = CustomFeatures((CustomFeature("x2", "x * 2"),)).fit(train)
    assert cf.fill_["x2"] == pytest.approx(4.0)
    out = cf.transform(test)
    assert out["x2"].iloc[0] == pytest.approx(4.0)


def test_custom_feature_unknown_column_fails_at_fit():
    with pytest.raises(FeatureError):
        CustomFeatures((CustomFeature("bad", "yok_kolon + 1"),)).fit(pd.DataFrame({"x": [1.0]}))


def test_train_fitted_preprocessor_is_same_object_for_predict(df):
    """Tek kod yolu: tahmin için ayrı bir dönüşüm yok; fit edilmiş pipeline doğrudan kullanılır."""
    cfg = PipelineConfig(target="Gecikti")
    pre = build_preprocessor(cfg)
    Xtr = df.drop(columns=["Gecikti"]).iloc[:300]
    Xte = df.drop(columns=["Gecikti"]).iloc[300:]
    pre.fit(Xtr)
    a = pre.transform(Xte)
    b = pre.transform(Xte.copy())
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def test_text_numbers_and_dates_are_numeric_after_preprocessing(df):
    cfg = PipelineConfig(target="Gecikti")
    X = df.drop(columns=["Gecikti"])
    out = build_preprocessor(cfg).fit_transform(X)
    assert out.shape[0] == len(X)
    assert np.isfinite(np.asarray(out, dtype=float)).all()


def test_eval_expression_safe_and_correct():
    df = pd.DataFrame({"a": [2.0, 4.0], "b": [1.0, 0.0]})
    assert eval_expression("a / b", df).iloc[0] == pytest.approx(2.0)
    assert np.isnan(eval_expression("a / b", df).iloc[1])  # sıfıra bölme → NaN
    assert eval_expression("log1p(a) + 1", df).iloc[0] == pytest.approx(np.log1p(2.0) + 1)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('x')",
    "a.__class__",
    "a[0]",
    "lambda: 1",
    "open('x')",
    "a if b else 1",
])
def test_eval_expression_rejects_unsafe(expr):
    with pytest.raises(FeatureError):
        eval_expression(expr, pd.DataFrame({"a": [1.0], "b": [1.0]}))
