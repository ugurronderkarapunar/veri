from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"


def _sample_app():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.sidebar.checkbox[0].check().run()
    return at


def test_app_asks_for_data_first():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Soldan bir dosya" in i.value for i in at.info)


def test_sample_flow_renders_all_sections():
    at = _sample_app()
    assert not at.exception
    headers = [h.value for h in at.header]
    for title in ["2. Standartlaştırma", "3. Veri kalitesi", "4. Dashboard", "5. İçgörüler", "6. Dışa aktarma"]:
        assert title in headers, title


def test_dashboard_responds_to_measure_and_dimension_choice():
    at = _sample_app()
    sel = lambda label: [s for s in at.selectbox if s.label == label][0]  # noqa: E731
    sel("Ölçü (sayı)").set_value("tutar_tl").run()
    sel("Kırılım (kategori)").set_value("sube_adi").run()
    assert not at.exception
    assert any(m.label == "Toplam tutar_tl" for m in at.metric)
    assert any("sube_adi" in d.value.columns for d in at.dataframe), "kırılım tablosu yok"


def test_export_offers_downloads():
    at = _sample_app()
    labels = [b.label for b in at.get("download_button")]
    assert "Excel indir (.xlsx)" in labels
    assert "Etkileşimli HTML rapor" in labels
    assert "Standart kuralları indir" in labels


def test_insights_render_as_bullets():
    at = _sample_app()
    bullets = [m.value for m in at.markdown if m.value.startswith("- ")]
    assert any("tekrar eden satır" in b for b in bullets)
