import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run
from mlkit.evaluation import baseline_table, bootstrap_ci_table

FAST = dict(models=("logistic",), search_iter=2, cv_folds=3, test_size=0.25)


def test_bootstrap_interval_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.5 + rng.random(200) * 0.5, 0, 1)
    t = bootstrap_ci_table(y, p, 0.5, n_boot=100)
    assert (t["alt sınır (%95)"] <= t["üst sınır (%95)"]).all()
    assert set(t["metrik"]) == {"F1", "Recall", "Precision", "ROC AUC"}


def test_baseline_model_cost_is_computed():
    t = baseline_table([0, 1, 1, 0], fn_cost=5, fp_cost=1, pred=[0, 1, 0, 0])
    model = t[t["yöntem"] == "Bizim model"].iloc[0]
    assert model["kaçırılan"] == 1 and model["yanlış alarm"] == 0
    assert model["toplam maliyet"] == 5


def test_run_reports_reliability(df):
    res = run(PipelineConfig(target="Gecikti", **FAST), df)
    assert res.ci_table is not None and res.baseline is not None
    assert 0.0 <= res.brier <= 1.0
    assert set(res.importance["kolon"]) == set(res.feature_columns)


def test_group_split_is_used_and_group_not_a_feature(df):
    grouped = df.assign(grup=np.arange(len(df)) // 5)
    res = run(PipelineConfig(target="Gecikti", group_col="grup", **FAST), grouped)
    assert res.split_info["method"] == "grup"
    assert "grup" not in res.feature_columns


def test_group_and_time_together_rejected():
    import pytest
    with pytest.raises(ValueError):
        PipelineConfig(target="y", time_col="t", group_col="g")
