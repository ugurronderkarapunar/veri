import dataclasses

import pytest

from mlkit.config import PipelineConfig


def test_config_is_frozen():
    cfg = PipelineConfig(target="y")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 1


@pytest.mark.parametrize("kwargs", [
    {"test_size": 1.5},
    {"cv_folds": 1},
    {"fn_cost": -1},
    {"models": ("nope",)},
    {"models": ()},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        PipelineConfig(target="y", **kwargs)
