import numpy as np
import pandas as pd

from mlkit.gates import forecast_gate
from mlkit.guide import GLOSSARY, WIZARD_STEPS, wizard_step
from mlkit.leak import leak_candidates
from mlkit.suggest import next_steps, skill_verdict


def test_wizard_progression():
    assert wizard_step(False, False) == 0
    assert wizard_step(True, False) == 1
    assert wizard_step(True, False, gate_passed=True) == 2
    assert wizard_step(True, True) == 3
    assert len(WIZARD_STEPS) == 4


def test_glossary_has_core_terms():
    for term in ("Yakalama oranı (recall)", "Eşik", "Kapasite", "Sızıntı (leakage)", "MAE"):
        assert GLOSSARY[term]


def test_skill_verdict_levels():
    assert skill_verdict(0.3, "basit")["level"] == "iyi"
    assert skill_verdict(0.05, "basit")["level"] == "benzer"
    assert skill_verdict(-0.2, "basit")["level"] == "kotu"
    assert skill_verdict(float("nan"), "basit")["level"] == "benzer"


def test_next_steps_by_level():
    assert any("kapalı" in s or "düzeltip" in s for s in next_steps("tamam", gate_status="kapalı"))
    assert any("önerilmez" in s for s in next_steps("kotu"))
    assert next_steps("iyi", leak_removed=True)[0].startswith("Sızıntı")


def test_numeric_leak_for_regression():
    rng = np.random.default_rng(2)
    x = rng.normal(size=200)
    df = pd.DataFrame({"x": x, "kopya": x * 2 + 1e-6, "gurultu": rng.normal(size=200),
                       "y": x + rng.normal(scale=0.5, size=200)})
    # hedef 'y' gürültülü: hiçbir kolon neredeyse kusursuz değil
    assert leak_candidates(df, "y") == []
    # hedef, 'kopya' kolonunun doğrusal kopyası olduğunda sızıntı yakalanmalı
    df["y"] = df["kopya"] * 3
    assert "kopya" in [c for c, _ in leak_candidates(df, "y")]


def test_forecast_gate_closes_on_few_periods():
    df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=10, freq="D").astype(str),
                       "v": range(10)})
    assert forecast_gate(df, "t", "v")["durum"] == "kapalı"
