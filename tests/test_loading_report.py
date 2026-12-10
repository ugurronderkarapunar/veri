import io

import pandas as pd
import pytest

from mlkit import PipelineConfig, run
from mlkit.loading import TableLoadError, read_table
from mlkit.predict import predict_table
from mlkit.report import to_excel_bytes, to_markdown

FAST = dict(models=("logistic",), search_iter=2, cv_folds=3, test_size=0.25)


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


def test_predict_table_adds_prediction_columns(df):
    res = run(PipelineConfig(target="Gecikti", positive_class=1, **FAST), df)
    out = predict_table(res, df.drop(columns=["Gecikti"]).head(10))
    assert len(out) == 10
    assert set(out["tahmin"].unique()) <= {"1", "0"}
    assert out["olasilik_pozitif"].between(0, 1).all()


def test_predict_table_missing_column_raises(df):
    res = run(PipelineConfig(target="Gecikti", **FAST), df)
    with pytest.raises(ValueError, match="eksik"):
        predict_table(res, df[["x1"]].head(3))


def test_reports_are_produced(df):
    res = run(PipelineConfig(target="Gecikti", **FAST), df)
    md = to_markdown(res, {"x1": "ölçülen değer"})
    assert "En iyi model" in md and "ölçülen değer" in md
    sheets = pd.ExcelFile(io.BytesIO(to_excel_bytes(res))).sheet_names
    assert "Özet" in sheets and "Veri sağlığı" in sheets


def test_progress_callback_called_per_model(df):
    msgs = []
    run(PipelineConfig(target="Gecikti", **{**FAST, "models": ("logistic", "knn")}),
        df, progress=msgs.append)
    assert len(msgs) == 2
