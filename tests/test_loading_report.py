
import pandas as pd
import pytest

from mlkit.loading import TableLoadError, read_table


def test_csv_turkish_encoding_cp1254():
    data = "ad,fiyat\nİstanbul,12.5\nİzmir,3\n".encode("cp1254")
    df = read_table("veri.csv", data)
    assert list(df.columns) == ["ad", "fiyat"]
    assert df["ad"].iloc[0] == "İstanbul"


def test_missing_excel_engine_gives_turkish_message(monkeypatch):
    def boom(*a, **k):
        raise ImportError("Missing optional dependency 'openpyxl'")
    monkeypatch.setattr(pd, "read_excel", boom)
    with pytest.raises(TableLoadError, match="openpyxl"):
        read_table("veri.xlsx", b"x")


def test_broken_excel_gives_load_error():
    with pytest.raises(TableLoadError):
        read_table("veri.xlsx", b"not an excel file")


def test_unsupported_file_gives_clear_error_text():
    with pytest.raises(TableLoadError):
        read_table("veri.bin", b"\x00\x01\x02")
