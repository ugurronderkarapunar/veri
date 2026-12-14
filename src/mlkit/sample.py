"""Örnek veri: Türkçe biçimli, dağınık bir satış tablosu (tarih metin, tutar metin, boş ve tekrar satırlar)."""
import numpy as np
import pandas as pd


def make_sales_sample(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    sube = rng.choice(["Kadıköy", "Beşiktaş", "Ankara", "İzmir"], n, p=[0.45, 0.25, 0.2, 0.1])
    urun = rng.choice(["Kahve", "Çay", "Tatlı", "Kek"], n)
    adet = rng.integers(1, 9, n).astype(float)
    birim = np.select([urun == "Kahve", urun == "Çay", urun == "Tatlı"], [85.0, 45.0, 120.0], 95.0)
    tutar = adet * birim * (1 + 0.1 * np.sin(np.arange(n) / 30))
    tutar_text = [f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".") for v in tutar]
    tutar_text = np.array(tutar_text, dtype=object)
    tutar_text[rng.random(n) < 0.03] = None          # boş tutarlar
    tutar_text[rng.integers(0, n, 5)] = "bilinmiyor"  # okunamayan değerler
    tarih = pd.Series(dates).dt.strftime("%d.%m.%Y").to_numpy(dtype=object)
    tarih[rng.random(n) < 0.02] = None
    df = pd.DataFrame({"Satış Tarihi": tarih, "Şube Adı": sube, "Ürün": urun,
                       "Adet": adet, "Tutar (TL)": tutar_text})
    return pd.concat([df, df.iloc[:25]], ignore_index=True)   # 25 tekrar satır
