"""Veri kapısı: bu veri bu soruyu cevaplamaya yeter mi?

Her kontrol üç durumdan birini alır:
- 'tamam'   : sorun yok
- 'dikkat'  : sonuç yorumlanırken dikkat gerekir, eğitime izin verilir
- 'kapalı'  : bu veriyle güvenilir bir sonuç çıkmaz, eğitim durdurulur

Genel durum en kötü kontrolün durumudur.
"""
from __future__ import annotations

import pandas as pd

from .auto import detect_task, detect_time_col
from .parsing import parse_dates, to_number_series

MIN_ROWS_CLOSED = 50
MIN_ROWS_CAUTION = 500
MIN_CLASS_CLOSED = 30      # en küçük sınıfta bundan az kayıt varsa kapalı
MIN_CLASS_OK = 100         # bundan azsa dikkat
MISSING_TARGET_CAUTION = 0.2
DUPLICATE_CAUTION = 0.05

_RANK = {"tamam": 0, "dikkat": 1, "kapalı": 2}


def _check(out: list, name: str, status: str, text: str) -> None:
    out.append({"kontrol": name, "durum": status, "açıklama": text})


def data_gate(df: pd.DataFrame, target: str) -> dict:
    if target not in df.columns:
        raise ValueError(f"Hedef kolon yok: {target}")
    n = len(df)
    y = df[target].dropna()
    task = detect_task(y) if len(y) else "binary"
    out: list[dict] = []

    if n < MIN_ROWS_CLOSED:
        _check(out, "Satır sayısı", "kapalı", f"{n} satır var. Güvenilir sonuç için en az {MIN_ROWS_CLOSED} gerekir.")
    elif n < MIN_ROWS_CAUTION:
        _check(out, "Satır sayısı", "dikkat", f"{n} satır. {MIN_ROWS_CAUTION} satırın altında sonuçlar oynak olabilir.")
    else:
        _check(out, "Satır sayısı", "tamam", f"{n} satır, yeterli.")

    missing = float(df[target].isna().mean())
    if missing > MISSING_TARGET_CAUTION:
        _check(out, "Hedef boşlukları", "dikkat",
               f"Hedefin %{missing * 100:.0f}'i boş. Bu satırlar eğitimde kullanılmayacak.")
    else:
        _check(out, "Hedef boşlukları", "tamam", f"Hedefin %{missing * 100:.0f}'i boş.")

    if task in ("binary", "multiclass"):
        counts = y.value_counts()
        smallest = int(counts.min()) if len(counts) else 0
        if len(counts) < 2:
            _check(out, "Sınıf sayısı", "kapalı", "Hedefte en az iki farklı sınıf olmalı.")
        elif smallest < MIN_CLASS_CLOSED:
            _check(out, "En küçük sınıf", "kapalı",
                   f"En küçük sınıfta yalnızca {smallest} kayıt var. En az {MIN_CLASS_CLOSED} gerekir. "
                   "Bu sınıf için model öğrenemez.")
        elif smallest < MIN_CLASS_OK:
            _check(out, "En küçük sınıf", "dikkat",
                   f"En küçük sınıfta {smallest} kayıt var. {MIN_CLASS_OK} altı, sonuçlar oynak olabilir.")
        else:
            _check(out, "En küçük sınıf", "tamam", f"En küçük sınıfta {smallest} kayıt, yeterli.")
    else:
        if len(y) < 30:
            _check(out, "Sayısal hedef", "kapalı", f"Hedefte {len(y)} sayısal değer var. En az 30 gerekir.")
        else:
            _check(out, "Sayısal hedef", "tamam", f"Hedefte {len(y)} sayısal değer var.")

    dup = float(df.duplicated().mean())
    if dup > DUPLICATE_CAUTION:
        _check(out, "Tekrarlanan satırlar", "dikkat",
               f"Satırların %{dup * 100:.0f}'i birebir tekrar. Aynı kayıt hem eğitimde hem testte olabilir.")
    else:
        _check(out, "Tekrarlanan satırlar", "tamam", f"Tekrar oranı %{dup * 100:.1f}.")

    tcol = detect_time_col(df, target)
    if tcol:
        t = pd.to_datetime(df[tcol], errors="coerce")
        span = (t.max() - t.min()).days
        _check(out, "Zaman sırası", "tamam",
               f"'{tcol}' kolonu {span} günlük bir aralığı kapsıyor. Eğitim geçmişte, test sonrasında kalacak.")
    else:
        _check(out, "Zaman sırası", "tamam", "Zaman kolonu yok; veriler rastgele bölünecek.")

    overall = max((c["durum"] for c in out), key=lambda s: _RANK[s])
    return {"durum": overall, "kontroller": out, "görev": task}


def forecast_gate(df: pd.DataFrame, time_col: str, value_col: str) -> dict:
    """Zaman serisi için veri kapısı: zaman sütunu, dönem sayısı, boşluklar ve tekrarlar."""
    out: list[dict] = []
    t = parse_dates(df[time_col])
    parsed = float(t.notna().mean())
    if parsed < 0.9:
        _check(out, "Zaman kolonu", "kapalı", f"'{time_col}' kolonunun %{(1 - parsed) * 100:.0f}'i tarih olarak okunamadı.")
    else:
        _check(out, "Zaman kolonu", "tamam", f"'{time_col}' tarih olarak okunuyor (%{parsed * 100:.0f}).")
    periods = int(t.dropna().nunique())
    if periods < 30:
        _check(out, "Dönem sayısı", "kapalı", f"Yalnızca {periods} farklı dönem var. En az 30 gerekir.")
    elif periods < 100:
        _check(out, "Dönem sayısı", "dikkat", f"{periods} dönem. 100'ün altı, mevsimsellik zor öğrenilir.")
    else:
        _check(out, "Dönem sayısı", "tamam", f"{periods} dönem, yeterli.")
    dup = float(t.dropna().duplicated().mean()) if periods else 0.0
    if dup > 0:
        _check(out, "Tekrarlanan zaman damgası", "dikkat",
               f"Zaman damgalarının %{dup * 100:.0f}'i tekrar ediyor. Aynı dönemde birden çok kayıt var.")
    else:
        _check(out, "Tekrarlanan zaman damgası", "tamam", "Her dönemde tek kayıt var.")
    values = to_number_series(df[value_col])
    numeric_share = float(values.notna().mean())
    if numeric_share < 0.9:
        _check(out, "Değer kolonu", "kapalı",
               f"'{value_col}' değerlerinin %{(1 - numeric_share) * 100:.0f}'i sayıya çevrilemedi.")
    else:
        _check(out, "Değer kolonu", "tamam", f"'{value_col}' değerleri sayıya çevrildi (%{numeric_share * 100:.0f}).")
    missing = float(df[value_col].isna().mean())
    if missing > MISSING_TARGET_CAUTION:
        _check(out, "Değer boşlukları", "dikkat", f"'{value_col}' değerlerinin %{missing * 100:.0f}'i boş.")
    else:
        _check(out, "Değer boşlukları", "tamam", f"'{value_col}' değerlerinin %{missing * 100:.0f}'i boş.")
    overall = max((c["durum"] for c in out), key=lambda s: _RANK[s])
    return {"durum": overall, "kontroller": out, "görev": "zaman"}
