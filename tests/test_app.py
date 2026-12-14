from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_without_data():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Soldan bir dosya" in i.value for i in at.info)


def test_sample_toggle_shows_config_form():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    at.sidebar.checkbox[0].check().run()
    assert not at.exception
    assert len(at.button) >= 1


def test_training_flow_renders_results_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.sidebar.checkbox[0].check().run()
    train = [b for b in at.button if "Modeli eğit" in b.label]
    assert train, "eğitim düğmesi yok"
    train[0].click().run()
    assert not at.exception
    assert any(h.value == "3. Sonuçlar" for h in at.header)
