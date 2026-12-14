import numpy as np
import pandas as pd

from mlkit import PipelineConfig, run
from mlkit.evaluation import partial_dependence_table


def test_partial_dependence_accepts_integer_feature():
    rng = np.random.default_rng(0)
    n = 300
    hane = rng.integers(1, 7, size=n)           # tam sayı kolon (hane büyüklüğü)
    gelir = rng.normal(size=n)
    y = ((hane + gelir + rng.normal(scale=0.5, size=n)) > 4).astype(int)
    df = pd.DataFrame({"hane_buyuklugu": hane, "gelir": gelir, "hedef": y})
    cfg = PipelineConfig(target="hedef", models=("logistic",), search_iter=2, cv_folds=3)
    res = run(cfg, df)
    table = partial_dependence_table(res.pipeline, res.test_X, "hane_buyuklugu")
    assert len(table) > 0
    assert table["ortalama olasılık"].between(0, 1).all()
