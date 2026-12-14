# mlkit: veri analistliği aracı

Veriyi yükleyin; sistem onu standartlaştırsın, kalitesini raporlasın, dashboard'a dönüştürsün, içgörü yazsın ve Excel ya da HTML rapor olarak dışa aktarsın.

## Akış

1. **Veri:** CSV ya da Excel yükleyin (Türkçe kodlama ve virgüllü sayılar desteklenir).
2. **Standartlaştırma:** Kolon adları sadeleşir, metin sayılar ve tarihler çözülür, boş ve tekrar satırlar ayıklanır. Her değişiklik günlükte görünür. Kurallar JSON olarak indirilir ve bir sonraki veriye aynen uygulanır.
3. **Kalite:** Boş ve aykırı değer profili, KVKK taraması (TC kimlik, e-posta, telefon, IBAN).
4. **Dashboard:** Ölçü, toplama, tarih, dönem ve kategori seçilir. KPI kartları, trend grafiği, kırılım ve filtreler.
5. **İçgörü:** Baskın kategoriler, eksik son dönem, aykırı değerler ve dönemsel değişimler Türkçe cümlelerle yazılır.
6. **Dışa aktarma:** Çok sayfalı Excel, tek dosya HTML rapor, standart kuralları JSON.

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Testler

```bash
pytest -q
ruff check src tests app.py
```

## Kod yapısı

- `src/mlkit/standardize.py`: kural önerisi, standartlaştırma, günlük, kuralların JSON'u
- `src/mlkit/dashboard.py`: filtreler, KPI, trend, kırılım
- `src/mlkit/insights.py`: otomatik Türkçe içgörü
- `src/mlkit/export.py`: Excel ve HTML rapor
- `src/mlkit/profile.py`, `privacy.py`, `parsing.py`, `loading.py`, `safe_expr.py`: veri profili, KVKK, sayı ve tarih çözümleme, dosya okuma, güvenli hesaplanan kolonlar

## Not

Bu proje önceden tahmin (makine öğrenmesi) modülleri içeriyordu. Bu sürüm yalnızca veri analistliğine odaklanır. Önceki sürüm `arsiv-veri-bilimi-3adfba3` etiketiyle yerelde saklanır.
