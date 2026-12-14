"""mlkit: sınıflandırma için tek pipeline, kod hamallığı yok.

Kullanım:
    from mlkit import PipelineConfig, run
    cfg = PipelineConfig(target="Gecikti", positive_class=1, fn_cost=5, fp_cost=1)
    result = run(cfg, df)
"""
from .config import CustomFeature, PipelineConfig
from .runner import RunResult, run

__all__ = ["CustomFeature", "PipelineConfig", "RunResult", "run"]
