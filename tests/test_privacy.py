import pandas as pd

from mlkit.privacy import pii_findings


def test_flags_by_column_name_and_by_value_pattern():
    df = pd.DataFrame({
        "musteri_email": ["a@b.com"] * 3,
        "not_bilgisi": ["x", "y", "z"],
        "kod": ["12345678901", "10987654321", "55512345678"],
        "telefon_no": ["0532 123 45 67", "05321234567", "+90 532 123 45 67"],
    })
    found = dict(pii_findings(df))
    assert "musteri_email" in found
    assert "kod" in found and "11 hane" in found["kod"]
    assert "telefon_no" in found
    assert "not_bilgisi" not in found


def test_clean_data_has_no_findings():
    df = pd.DataFrame({"yas": [20, 30, 40], "sehir": ["Ankara", "İzmir", "Burdur"]})
    assert pii_findings(df) == []
