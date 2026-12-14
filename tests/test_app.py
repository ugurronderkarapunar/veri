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
    mode = [r for r in at.sidebar.radio if r.label == "Çalışma modu"][0]
    mode.set_value("Manuel (tam kontrol)").run()
    train = [b for b in at.button if "Modeli eğit" in b.label]
    assert train, "eğitim düğmesi yok"
    train[0].click().run()
    approve = [b for b in at.button if "Onayla ve eğit" in b.label]
    assert approve, "onay düğmesi yok"
    approve[0].click().run()
    assert not at.exception
    assert any(h.value == "3. Sonuçlar" for h in at.header)


def test_auto_flow_renders_results_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.sidebar.checkbox[0].check().run()
    auto = [b for b in at.button if "Otomatik eğit" in b.label]
    assert auto, "otomatik eğitim düğmesi yok"
    auto[0].click().run()
    assert not at.exception
    assert any(h.value == "3. Sonuçlar" for h in at.header)


def test_classification_prediction_dashboard_shows_sliders_and_gauge():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.sidebar.checkbox[0].check().run()
    [b for b in at.button if "Otomatik eğit" in b.label][0].click().run()
    assert not at.exception
    assert any(h.value == "5. Tahmin paneli" for h in at.header)
    assert len(at.slider) > 0, "tahmin paneli kaydırıcı göstermiyor"


def test_regression_auto_shows_prediction_dashboard():
    at = AppTest.from_file(str(APP), default_timeout=300).run()
    at.sidebar.checkbox[0].check().run()
    [r for r in at.sidebar.radio if r.label == "Görev türü"][0].set_value("Regresyon").run()
    # Form içindeki değerler yalnızca gönderme ile işlenir: değeri ayarlayıp hemen düğmeye tıklıyoruz
    [s for s in at.selectbox if s.label.startswith("Ne tahmin")][0].set_value("x1")
    [b for b in at.button if "Otomatik eğit" in b.label][0].click().run()
    assert not at.exception
    assert any(s.value == "Tahmin paneli" for s in at.subheader)
