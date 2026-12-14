# mlkit: tablo verisi için karar destekli makine öğrenmesi

Excel ya da CSV dosyanızdan, bir kararı destekleyecek modeli Streamlit arayüzüyle eğitir ve güvenilirliğini ölçer.
Sınıflandırma, regresyon ve tek seri zaman serisi tahmini destekler.

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

```bash
streamlit run app.py
```

Arayüzde önce **veri**, sonra **hedef ve ayarlar** seçilir. Temel ayarlar yeterlidir; gelişmiş ayarlar isteğe bağlıdır.
Önce `docs/VERI_BILIMI_REHBERI.md` dosyasının **Bölüm 0**'ını okuyun: karar, hata maliyetleri ve kapsam orada anlatılır.

## Testler

```bash
pip install pytest
python -m pytest -q
```

Streamlit kurulu değilse arayüz testleri atlanır.

## Kullanılabilir kütüphane

```python
import pandas as pd
from mlkit import PipelineConfig, run
from mlkit.persist import save_model, load_model
from mlkit.predict import predict_table

df = pd.read_csv("veri.csv")
res = run(PipelineConfig(target="y", fn_cost=10000, fp_cost=200), df)
open("model.joblib", "wb").write(save_model(res))

loaded, uyarilar = load_model(open("model.joblib", "rb").read())
tahminler = predict_table(loaded, df.drop(columns=["y"]))
```

> **Güvenlik:** `.joblib` dosyaları pickle tabanlıdır. Yalnızca kendi ürettiğiniz dosyaları yükleyin.

## Proje yapısı

- `app.py`: Streamlit arayüzü
- `src/mlkit/`: çekirdek kütüphane (eğitim, ölçüm, tahmin, kayıt)
- `docs/`: veri bilimi rehberi (Türkçe)
- `tests/`: birim ve uçtan uca testler
