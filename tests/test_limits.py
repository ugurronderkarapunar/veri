"""Dosya ve satır sınırları: büyük veri Streamlit'i yavaşlatmadan kullanıcıya açık bir uyarıyla reddedilir."""
import pytest

from mlkit import loading
from mlkit.loading import TableLoadError, read_table


def test_row_limit_is_enforced_with_turkish_message(monkeypatch):
    monkeypatch.setattr(loading, "MAX_ROWS", 5)
    data = ("a,b\n" + "\n".join(f"{i},{i}" for i in range(6))).encode("utf-8")
    with pytest.raises(TableLoadError, match="en fazla 5 satır"):
        read_table("buyuk.csv", data)


def test_rows_at_limit_are_accepted(monkeypatch):
    monkeypatch.setattr(loading, "MAX_ROWS", 5)
    data = ("a,b\n" + "\n".join(f"{i},{i}" for i in range(5))).encode("utf-8")
    assert len(read_table("tamam.csv", data)) == 5


def test_file_size_limit_rejects_before_parsing(monkeypatch):
    monkeypatch.setattr(loading, "MAX_FILE_MB", 0)
    with pytest.raises(TableLoadError, match="en fazla 0 MB"):
        read_table("dosya.csv", b"a,b\n1,2\n")
