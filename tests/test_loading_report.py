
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


def test_excel_header_below_title_row_is_detected():
    import io

    import pandas as pd

    from mlkit.loading import read_table

    body = pd.DataFrame({"Bölge": ["A", "B", "C"], "Tutar": [1.5, 2.5, 3.5]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        pd.DataFrame([["Kasım raporu"]]).to_excel(w, index=False, header=False)
        body.to_excel(w, index=False, startrow=2)
    df = read_table("rapor.xlsx", buf.getvalue(), None)
    assert list(df.columns) == ["Bölge", "Tutar"]
    assert df["Tutar"].tolist() == [1.5, 2.5, 3.5]


def test_excel_empty_columns_are_dropped():
    import io

    import pandas as pd

    from mlkit.loading import read_table

    buf = io.BytesIO()
    pd.DataFrame({"Bölge": ["A", "B"], "Boş": [None, None]}).to_excel(buf, index=False, engine="openpyxl")
    df = read_table("x.xlsx", buf.getvalue(), None)
    assert list(df.columns) == ["Bölge"]
