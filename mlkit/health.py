"""Veri sağlık kontrolü. Saf fonksiyon: df alır, bulgu listesi döner. Hiçbir şeyi değiştirmez."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.metrics import roc_auc_score

from .parsing import looks_date, looks_numeric_text

LEVEL_ORDER = {"KRİTİK": 0, "UYARI": 1, "BİLGİ": 2}


@dataclass(frozen=True)
class Finding:
    level: str
    title: str
    detail: str
    advice: str = ""


def check_health(df: pd.DataFrame, target: str, *, locale: str = "tr",
                 time_col: str | None = None, max_leak_checks: int = 50) -> list[Finding]:
    out: list[Finding] = []

    def add(level, title, detail, advice=""):
        out.append(Finding(level, title, detail, advice))

    if target not in df.columns:
        add("KRİTİK", "Hedef kolon yok", f"'{target}' veri setinde bulunamadı.")
        return out
    y = df[target].dropna()
    if len(y) < len(df):
        add("BİLGİ", "Hedefi boş satırlar", f"{len(df) - len(y)} satır çıkarılacak.")
    counts = y.value_counts()
    if len(counts) < 2:
        add("KRİTİK", "Hedefte tek sınıf", "Sınıflandırma için en az 2 sınıf gerekir.")
    else:
        if counts.min() < 10:
            add("KRİTİK", "Çok az örnekli sınıf", f"En küçük sınıfta {int(counts.min())} kayıt var.",
                "Sınıfı birleştirin veya veri ekleyin.")
        share = counts.min() / counts.sum()
        if share < 0.2:
            add("UYARI", "Sınıf dengesizliği", f"Azınlık sınıf oranı %{share * 100:.1f}.",
                "Accuracy yanıltıcıdır; f1 / pr_auc ve fn/fp maliyeti kullanın.")
    if len(y) < 300:
        add("UYARI", "Az veri", f"Yalnızca {len(y)} satır var; sonuçlar dalgalanabilir.")
    if time_col is not None:
        if time_col not in df.columns:
            add("KRİTİK", "Zaman kolonu yok", f"'{time_col}' bulunamadı.")
        else:
            add("BİLGİ", "Zamana göre bölme", f"'{time_col}' kolonuna göre eğitim geçmiş, test gelecek.")
    dup = int(df.duplicated().sum())
    if dup:
        add("BİLGİ", "Tekrarlayan satırlar", f"{dup} birebir aynı satır var.", "Temizleyin.")

    n = len(df)
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        if s.nunique(dropna=True) <= 1:
            add("UYARI", f"Sabit kolon: {c}", "Tüm değerler aynı; bilgi taşımaz.",
                "Otomatik silinir (train'de sabitse).")
        miss = float(s.isna().mean())
        if miss >= 0.3:
            add("UYARI", f"Çok eksik değer: {c}", f"%{miss * 100:.0f} boş.")
        if (not pd.api.types.is_numeric_dtype(s) and n >= 20
                and s.nunique(dropna=True) >= 0.95 * n):
            add("UYARI", f"ID benzeri kolon: {c}", "Neredeyse her satır farklı; genel örüntü taşımaz.",
                "drop_cols'a ekleyin.")
        if s.dtype == object and looks_numeric_text(s, locale):
            add("BİLGİ", f"Metin olarak okunmuş sayı: {c}",
                f"locale='{locale}' ile sayıya çevrilecek.",
                "Yanlış çevriliyorsa (ör. '1.5' → 15 olmuş) locale ayarını değiştirin.")
        if s.dtype == object and looks_date(s):
            add("BİLGİ", f"Tarih kolonu: {c}", "Yıl / ay / gün / haftanın günü olarak ayrılacak.")

    # Sızıntı taraması: tek bir sayısal kolon hedefi neredeyse mükemmel ayırıyorsa uyar.
    if len(counts) == 2 and len(y) >= 30:
        pos = sorted(counts.index)[-1]
        ybin = (y == pos).astype(int).to_numpy()
        numeric_cols = [c for c in df.columns
                        if c != target and pd.api.types.is_numeric_dtype(df[c])][:max_leak_checks]
        for c in numeric_cols:
            x = df.loc[y.index, c]
            if x.nunique(dropna=True) <= 1:
                continue
            x = x.fillna(x.median())
            try:
                auc = roc_auc_score(ybin, x)
            except ValueError:
                continue
            strength = max(auc, 1 - auc)
            if strength > 0.97:
                add("UYARI", f"Olası veri sızıntısı: {c}",
                    f"Tek başına hedefi neredeyse tam ayırıyor (AUC≈{strength:.2f}).",
                    "Bu değer hedef gerçekleşmeden önce biliniyor mu? Değilse drop_cols'a ekleyin.")

    if not out:
        add("BİLGİ", "Belirgin sorun yok", "Temel kontroller temiz.")
    out.sort(key=lambda f: LEVEL_ORDER[f.level])
    return out
