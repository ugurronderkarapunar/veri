"""Sentetik örnek veri (demo ve testler için)."""
import numpy as np
import pandas as pd


def make_sample_data(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Türkçe biçimli: metin sayı (virgüllü), tarih, bool, kategorik, boş değerler."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["A", "B", "C"], n)
    logit = 1.5 * x1 - x2 + (cat == "A") * 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    x2_text = [f"{v:.2f}".replace(".", ",") for v in x2]
    x1_missing = np.where(rng.random(n) < 0.2, np.nan, x1)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D")
    return pd.DataFrame({
        "x1": x1_missing,
        "x2_metin": x2_text,
        "kategori": cat,
        "aktif": rng.random(n) < 0.5,
        "tarih": [d.strftime("%d.%m.%Y") for d in dates],
        "Gecikti": y,
    })
