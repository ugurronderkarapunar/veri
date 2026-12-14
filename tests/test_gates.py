import numpy as np
import pandas as pd

from mlkit.gates import data_gate


def _df(n=600, pos=0.3, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n),
                         "y": (rng.random(n) < pos).astype(int)})


def _status(gate, name):
    return next(c["durum"] for c in gate["kontroller"] if c["kontrol"] == name)


def test_good_data_is_open():
    g = data_gate(_df(), "y")
    assert g["durum"] == "tamam"


def test_too_few_rows_closes_gate():
    g = data_gate(_df(n=20), "y")
    assert g["durum"] == "kapalı" and _status(g, "Satır sayısı") == "kapalı"


def test_rare_class_closes_gate():
    df = _df(n=600, pos=0.0)
    df.loc[:19, "y"] = 1          # yalnızca 20 pozitif
    g = data_gate(df, "y")
    assert _status(g, "En küçük sınıf") == "kapalı"
    assert g["durum"] == "kapalı"


def test_mid_size_rare_class_is_caution():
    df = _df(n=600, pos=0.0)
    df.loc[:59, "y"] = 1          # 60 pozitif
    assert _status(data_gate(df, "y"), "En küçük sınıf") == "dikkat"


def test_duplicates_and_missing_target_are_caution():
    df = pd.concat([_df(), _df().iloc[:100]], ignore_index=True)
    df.loc[200:349, "y"] = np.nan  # hedef boşluğu (tekrarlardan ayrı satırlar)
    g = data_gate(df, "y")
    assert _status(g, "Tekrarlanan satırlar") == "dikkat"
    assert _status(g, "Hedef boşlukları") == "dikkat"
    assert g["durum"] in ("dikkat", "kapalı")


def test_time_column_is_reported():
    df = _df()
    df["tarih"] = pd.date_range("2024-01-01", periods=len(df), freq="D").astype(str)
    g = data_gate(df, "y")
    assert "gün" in next(c["açıklama"] for c in g["kontroller"] if c["kontrol"] == "Zaman sırası")
