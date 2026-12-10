"""Veri bilimi 'hamallığının' ne kadarının bu araçta otomatikleştiği.

ÖNEMLİ: Bu bir ölçüm değil, bir DEĞERLENDİRME tablosudur. Ağırlıklar (bir tipik projede o işin payı)
ve kapsama oranları (araç o işin ne kadarını yapıyor) geliştirici tarafından tahmin edilmiştir.
Yüzde = ağırlıklı ortalama. Yeni özellik eklendikçe kapsama değerleri güncellenmelidir."""
from __future__ import annotations

import pandas as pd

# (iş, tipik projedeki pay %, otomatik kapsama 0-1, ne yapılıyor / ne yapılmıyor)
COVERAGE = [
    ("Veri temizliği ve dönüşüm", 12, 0.80, "Metin sayı, tarih, eksik değer, aykırı değer otomatik; sözlük ve yeniden adlandırma elle"),
    ("Veri kalite kontrolleri", 8, 0.75, "Sızıntı, dengesizlik, eksiklik–hedef ilişkisi, mantık kuralları; iş kuralını kullanıcı tanımlar"),
    ("Özellik mühendisliği", 12, 0.60, "Tarih (sin/cos), hedef kodlama, gecikme ve kayan ortalama; ifade yazma elle"),
    ("Özellik seçimi", 4, 0.80, "Permütasyon tabanlı eleme ve kararlılık testi"),
    ("Model seçimi ve arama", 10, 0.95, "7+ model, hiperparametre araması, erken durdurma; yeni model tasarımı yok"),
    ("Doğrulama tasarımı", 8, 0.85, "CV, zaman, grup, iç içe CV, zaman geri testi"),
    ("Karar maliyeti (eşik / karar payı)", 7, 0.85, "Sınıflandırmada eşik, regresyon ve zaman serisinde karar payı; maliyet değerini iş bilgisi verir"),
    ("Güvenilirlik ve deneyler", 10, 0.95, "Aralık, baseline, kalibrasyon, etiket gürültüsü, sınıf ağırlığı deneyi"),
    ("Açıklama", 8, 0.60, "Önem, yerel etki, kısmi bağımlılık, alt grup; tam SHAP yok"),
    ("Raporlama ve dokümantasyon", 7, 0.90, "Markdown, Excel, model kartı, deney kaydı"),
    ("Tahmin ve dağıtım", 5, 0.60, "Tek kayıt ve toplu tahmin; API ve sunucu dağıtımı yok"),
    ("İzleme", 5, 0.60, "Kayma (PSI) ve yeniden üretilebilirlik; sürekli izleme yok"),
    ("Görev türleri", 4, 0.80, "Sınıflandırma, regresyon ve tek seri zaman serisi; çok seri ve üretim tahmini sınırlı"),
]


def coverage_summary() -> tuple[float, pd.DataFrame]:
    df = pd.DataFrame(COVERAGE, columns=["iş", "pay %", "kapsama", "açıklama"])
    total = df["pay %"].sum()
    pct = float((df["pay %"] * df["kapsama"]).sum() / total * 100)
    df["kapsama %"] = (df["kapsama"] * 100).round(0).astype(int)
    return round(pct, 1), df.drop(columns=["kapsama"])
