import dataclasses

import numpy as np
import pytest

from mlkit import CustomFeature, PipelineConfig, run

FAST = dict(models=("logistic",), search_iter=2, cv_folds=3, test_size=0.25)


def test_end_to_end_runs_and_reports(df):
    cfg = PipelineConfig(target="Gecikti", positive_class=1, fn_cost=5, fp_cost=1, **FAST)
    res = run(cfg, df)
    assert res.problem_type == "binary"
    assert res.positive_label == 1
    assert 0.0 < res.threshold.threshold < 1.0
    assert {"f1", "recall", "precision", "roc_auc", "expected_cost"} <= res.test_metrics.keys()
    assert res.n_train + res.n_test == df["Gecikti"].notna().sum()
    assert res.pipeline.predict_proba(df.drop(columns=["Gecikti"]).head(5)).shape == (5, 2)


def test_positive_class_zero_is_honored(df):
    """Eski hata: positive_class=0 'or None' ile kayboluyordu."""
    cfg = PipelineConfig(target="Gecikti", positive_class=0, **FAST)
    res = run(cfg, df)
    assert res.positive_label == 0
    assert res.classes[-1] == 0


def test_test_set_not_used_for_selection(df):
    """CV tablosunda test skoru yok; yalnızca CV skoru."""
    res = run(PipelineConfig(target="Gecikti", **FAST), df)
    assert list(res.cv_table.columns) == ["model", "cv_score", "best_params"]


def test_time_split_trains_on_past_tests_on_future(df):
    cfg = PipelineConfig(target="Gecikti", time_col="tarih", **FAST)
    res = run(cfg, df)
    assert res.split_info["method"] == "zaman"
    assert res.split_info["train_end"] < res.split_info["test_start"]


def test_runs_do_not_leak_state_between_calls(df):
    """Eski hata: global ayar sonraki çağrıya sızıyordu."""
    cfg_a = PipelineConfig(target="Gecikti", seed=1, **FAST)
    cfg_b = PipelineConfig(target="Gecikti", seed=2, positive_class=0, **FAST)
    alone = run(cfg_b, df)
    run(cfg_a, df)
    after = run(cfg_b, df)
    assert alone.test_metrics["f1"] == pytest.approx(after.test_metrics["f1"])
    assert alone.positive_label == after.positive_label == 0


def test_custom_feature_flows_through(df):
    cfg = PipelineConfig(target="Gecikti",
                         custom_features=(CustomFeature("ozel", "x1 * x1 + 1"),), **FAST)
    res = run(cfg, df)
    assert res.pipeline is not None


def test_config_dataclass_replace_is_safe():
    cfg = PipelineConfig(target="Gecikti")
    cfg2 = dataclasses.replace(cfg, fn_cost=9.0)
    assert cfg.fn_cost == 1.0 and cfg2.fn_cost == 9.0


def test_missing_target_column_raises(df):
    with pytest.raises(ValueError):
        run(PipelineConfig(target="yok", **FAST), df)


def test_oof_stored_for_threshold_simulator(df):
    res = run(PipelineConfig(target="Gecikti", **FAST), df)
    assert res.oof_proba is not None and res.oof_y is not None
    assert len(res.oof_proba) == len(res.oof_y) > 0
