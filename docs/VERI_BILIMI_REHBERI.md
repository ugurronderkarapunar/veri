# Veri Bilimi Rehberi: Ne, Neden, Bizde Durum

Bu rehber, veri bilimi konusunda hiç bilgisi olmayan biri için yazıldı. Her madde üç soruya cevap veriyor:
**Ne demek? Neden önemli? Bizim programda durum nedir?**

Durum işaretleri:
- ✅ Bu sürümde var
- 🔜 Sonraki sürümlerde planlı
- ⚠️ Kısmen var, eksik kalan kısım belirtildi

---

## Önce kısa sözlük

- **Model:** Geçmiş verilerden kalıp öğrenip yeni durumlar hakkında tahmin yapan matematiksel araç. Bir çocuğun örneklerden kedi ile köpeği ayırt etmeyi öğrenmesine benzer.
- **Eğitim verisi:** Modelin öğrendiği veri. Ders kitabı gibi.
- **Test verisi:** Model öğrendikten sonra hiç görmediği, sınavda karşısına çıkan veri. Sınav sorularının ders kitabında olmaması gerekir.
- **Çapraz doğrulama (CV):** Eğitim verisini parçalara bölüp her seferinde bir parçayı sınav gibi kullanma yöntemi. Tek bir şanslı bölünmeye güvenmeyi engeller.
- **Hiperparametre:** Modelin dışarıdan ayarlanan düğmeleri (ör. karar ağacının derinliği). Modelin kendisi öğrenmez, biz seçeriz.
- **Olasılık:** Modelin "bu kişinin geç kalma olasılığı %70" gibi verdiği sayı.
- **Eşik:** Olasılık bu değeri geçerse "uyarı ver" denen sınır. Örneğin 0.5.
- **Maliyet (FN, FP):** Yanlış kararların bedeli. FN (kaçırma): gerçekte olanı görmemek. FP (yanlış alarm): olmayanı olmuş sanmak. Bu ikisinin bedeli çoğu zaman eşit değildir.
- **Sızıntı (leakage):** Modelin, tahmin etmesi gereken şeyi zaten içeren bilgiyi görmesi. Sınav cevaplarını ders kitabına yazıp "bu kadar başarılıyım" demeye benzer. Sonuç olduğundan iyi görünür.
- **Kalibrasyon:** Modelin verdiği olasılıkların gerçeği yansıtması. Model "%70" dediğinde gerçekte o grubun yaklaşık %70'i olumlu çıkmalı.

---

> **Güncel durum:** Bu dosyadaki başlık işaretleri "Durum güncellemesi" bölümüne göre eşitlenmiştir. Çelişki olursa o bölüm esastır.

## Bölüm 0: Başlamadan önce (karar, maliyet, kapsam)

Model kurmadan önce üç soruya net cevap gerekir. Cevap yoksa model ne kadar iyi olursa olsun işe yaramaz.

### 0.1 Karar nedir?
**Ne demek?** Modelin çıktısıyla ne yapılacağı. Örnek: "Bu siparişi manuel kontrole alalım mı?"
**Kim, ne sıklıkla?** Kararı kim verir, hangi sıklıkla (her gün, her hafta)? Model çıktısı bu ritme uymalı.
**Başarı nasıl ölçülür?** Örnek: "Kontrol kapasitemiz günde 50 sipariş; en riskli 50'yi yakalamak istiyoruz." Bu cümle, doğru ölçütü (precision@50 gibi) seçmemizi sağlar.

### 0.2 Hatanın bedeli ne?
Bu araç, iki hata türünün bedelini girmenizi ister:
- **FN (kaçırma):** Gerçek olanı görmemek. Örnek kredi: ortalama zarar (TL).
- **FP (yanlış alarm):** Olmayanı olmuş sanmak. Örnek kredi: bir dosyanın ek incelemesinin maliyeti (TL veya saat × ücret).

**Nasıl tahmin edilir?** İş ekibine şu üç soruyu sorun:
1. Bir kaçan vakanın bize maliyeti nedir? (doğrudan kayıp + itibar + yeniden kazanma maliyeti)
2. Bir yanlış alarmın maliyeti nedir? (inceleme süresi × birim ücret)
3. Kapasite sınırı var mı? Varsa, eşik bu sınıra göre de seçilmeli.

**Örnek hesap (sayılar uydurmadır, yalnızca yöntemi gösterir):** Kaçan bir vaka 10.000 TL kayıp, bir yanlış alarm 200 TL inceleme. FN/FP = 50. Yani bir kaçırma, 50 yanlış alarmdan daha pahalıdır; eşik düşük seçilir ve daha çok alarm kabul edilir.

**Varsayılan 1 ve 1 ne anlama gelir?** Eşit maliyet. Gerçek iş maliyeti bilinmiyorsa bu bir başlangıçtır, sonuç olarak sunulmamalıdır.

### 0.3 Bu araç ne zaman kullanılmaz?
- **Nedensellik sorusu:** "Kampanya satışı artırdı mı?" gibi sorular tahmin modeli ile cevaplanmaz. Deney (A/B testi) gerekir.
- **Çok küçük veri:** 200 satırın altı güvenilir değildir; araç uyarı verir.
- **Tek bir zaman serisi tahmini:** Bunun için "Zaman serisi tahmini" sekmesi kullanılır. Çok müşteri/ürün varsa her biri için ayrı bakılır.
- **Karar yoksa:** Sadece "ilginç bir örüntü" aranıyorsa, bu bir keşif işidir; model kararına dönüştürülmeden önce 0.1 ve 0.2 tamamlanmalı.

---

## Bölüm 1: Ölçümün güvenilirliği (en önemli)

### 1.1 Eşik ve ayarlar aynı veriyle seçiliyor ⚠️ Kısmen (iç içe CV kodda, rapor metni eski)
**Ne demek?** Modelin ayarlarını (ve eşiği) deneyip en iyi görüneni seçiyoruz. Bu seçim, kullandığımız veri üzerinde yapılıyor. Bir öğrencinin, notunu ölçmek için kullandığı sorularda en iyi sonucu veren ayarı seçmesine benzer: o ayar o sorulara uygun olduğu için not olduğundan iyi çıkar.

**Neden önemli?** Yaptığımız ölçüm biraz iyimser olur. Gerçek hayatta sonuç daha kötü çıkabilir.

**Bizde durum:** Eşik, eğitim verisinin çapraz doğrulama tahminlerinden seçiliyor. Test verisi bu seçimde kullanılmıyor, yani test sonucu dürüst. Ama eğitim sırasındaki CV skoru hafif iyimser olabilir. 🔜 Tam çözüm için "iç içe CV" (her dış parçanın içinde ayrı bir seçim yapmak) planlı.

### 1.2 Tek test bölmesi gürültülüdür ✅
**Ne demek?** Verinin %20'sini test için ayırdık. Başka bir rastgele %20 seçseydik sonuç biraz farklı çıkardı. Sonucun ne kadar oynayabileceğini bilmiyorduk.

**Benzetme:** Bir zar 10 kez atılıp "altı çok çıkıyor" denemez. Sonuç şansa bağlı olabilir.

**Neden önemli?** İki model arasında küçük bir fark varsa, bu fark gerçek mi yoksa şans mı? Bilmeden "A modeli daha iyi" demek yanıltıcıdır.

**Bizde durum:** Bootstrap yöntemiyle test verisinden yüzlerce yeniden örnek alınıyor ve F1, Recall, Precision, ROC AUC için %95 aralık hesaplanıyor. Aralık dar ise sonuç kararlı, geniş ise dikkatli yorumlanmalı. Tekrarlı CV ise 🔜.

### 1.3 Sızıntı türleri ✅ (tek ve çok değişkenli sızıntı taraması, grup bölmesi)
**Ne demek?** Sızıntı üç biçimde olabilir:
- **Tek değişkenli sızıntı:** Bir kolon tek başına hedefi neredeyse kusursuz söylüyor. (Bizde var, kontrol ediliyor.)
- **Çok değişkenli sızıntı:** Tek tek bakınca zararsız görünen kolonlar birlikte hedefi ele veriyor. (🔜)
- **Grup sızıntısı:** Aynı kişiye, ürüne ya da cihaza ait satırlar hem eğitimde hem testte. Model kişiyi ezberler, yeni kişide başarısız olur.

**Benzetme (grup sızıntısı):** Bir öğrencinin aynı kitabın farklı sayfalarından soru çözüp sınavda da o kitaptan soru görmesi. Başarısı, öğrendiği için değil, kitabı tanıdığı için olur.

**Neden önemli?** Yeni müşteri, yeni ürün ya da yeni cihaz geldiğinde model beklenenden çok kötü çalışabilir.

**Bizde durum:** Grup kolonu seçilirse, aynı grubun tüm satırları ya eğitime ya teste konuyor (`GroupShuffleSplit`). Grup kolonu otomatik olarak modelin girdisi olmaktan çıkarılıyor. ✅ Çok değişkenli sızıntı taraması 🔜.

---

## Bölüm 2: Olasılık kalitesi ve maliyet eşiği

Maliyet eşiği, modelin verdiği olasılıkların gerçeğe yakın olmasına dayanır. Bu bölüm bu varsayımı kontrol eder.

### 2.1 Kalibrasyon ✅ (ölçüm ve isotonic/Platt düzeltmesi)
**Ne demek?** Model "%80 olasılık" dediğinde, o grubun gerçekte yaklaşık %80'i olumlu mu çıkıyor? Çıkmıyorsa olasılıklar yanıltıcıdır.

**Benzetme:** Hava durumu uzmanı "yağmur yüzde 70" diyor. Bu tür 100 günde gerçekten yaklaşık 70 gün yağıyorsa kalibre. 30 gün yağıyorsa kalibre değil, söylediği sayılar gerçeği yansıtmıyor.

**Neden önemli?** Maliyet eşiği olasılıklara göre karar veriyor. Olasılıklar kaymışsa, "en iyi eşik" de kayar.

**Bizde durum:** Kalibrasyon eğrisi ve Brier skoru ✅ test verisinde hesaplanıyor ve arayüzde gösteriliyor. Eğer model kalibre değilse düzeltme (isotonic ya da Platt yöntemi) 🔜.

### 2.2 Basit referanslarla karşılaştırma ✅
**Ne demek?** Karmaşık bir model kurmadan önce, en basit yollarla ne kadar maliyet olduğuna bakmak. Örneğin "hiç uyarı vermesek ne olur, herkese uyarı versek ne olur?"

**Benzetme:** Yeni bir ilaç denemeden önce "hiç tedavi etmesek hastalar nasıl iyileşiyor?" sorusunun cevabını bilmek gerekir. İlaç bu basit yoldan iyi değilse bir anlamı yoktur.

**Neden önemli?** Model, hiç uyarı vermemekten daha pahalıysa, tüm bu karmaşa boşunadır.

**Bizde durum:** Sonuç ekranında üç satır var: "Hiç uyarı verme", "Herkese uyarı ver" ve "Bizim model". Toplam maliyeti en düşük olan iyidir. ✅

### 2.3 Sınıf ağırlığı ile eşik birlikte kullanımı ✅ (deney: sınıf ağırlığı karşılaştırması)
**Ne demek?** `class_weight="balanced"` nadir sınıfa daha fazla önem verir ve olasılıkları kaydırır. Ardından bir de maliyet eşiği uygulanırsa, dengesizlik düzeltmesi iki kez yapılmış olur.

**Benzetme:** Bir hakem hem oyuncuya haksız gördüğü için kenara çekip hem de sonra "bu sefer sen ayarla" derse, dengeyi iki kez bozmuş olur.

**Neden önemli?** Eşik yanlış yerde kalabilir. Ya ağırlığı kapatıp yalnızca eşikle çalışmak ya da ikisini birlikte test etmek gerekir.

---

## Bölüm 3: Açıklanabilirlik

### 3.1 Değişken önemi (permütasyon) ✅
**Ne demek?** Bir kolonun değerlerini rastgele karıştırıyoruz. Model kötüleşiyorsa, o kolon önemlidir. Kötüleşmiyorsa model ona ihtiyaç duymuyor demektir.

**Benzetme:** Bir yemek tarifinde tuzun yerine şeker koyup tadın ne kadar değiştiğine bakmak. Değişim büyükse tuz önemlidir.

**Neden önemli?** İş tarafı "model neye bakıyor?" sorusunu sorar. Bu soruya cevap vermeden kararı kimse güvenle uygulamaz.

**Bizde durum:** Test verisi üzerinde, her kolon için skor düşüşü gösteriliyor. Çubuk ne kadar uzunsa o kolon o kadar önemli. ✅

### 3.2 Tek kayıt için açıklama (SHAP) 🔜 Gerçek SHAP henüz yok; yerel etki yaklaşımı var
**Ne demek?** "Bu müşteri neden riskli?" sorusuna, o müşteri için tek tek hangi özelliğin olasılığı yukarı ya da aşağı ittiğini göstererek cevap vermek.

**Neden önemli?** Genel önemler "ortalamada ne oluyor" der; bu ise "şu kişide ne oldu" der. Karar veren kişi için en kullanışlı olan budur.

### 3.3 Alt grup performansı ✅
**Ne demek?** Genel başarı iyi görünse de, belirli bir bölgede ya da ürün tipinde model çok kötü olabilir. Her grubu ayrı ayrı ölçmek gerekir.

**Benzetme:** Bir sınıfın ortalaması 75 olabilir ama kız öğrencilerin ortalaması 90, erkeklerinki 60 olabilir. Ortalama bu farkı gizler.

**Neden önemli?** Adalet ve iş riski. Bir grupta sistematik hata yapan model, o grubu haksız yere etkiler.

### 3.4 Kısmi bağımlılık grafiği ✅
**Ne demek?** Bir değişken değiştikçe tahminin nasıl değiştiğini gösteren çizgi. Örneğin "fiyat arttıkça geç kalma olasılığı nasıl değişiyor?"

---

## Bölüm 4: Özellik mühendisliği

Özellik (feature), modelin kullandığı girdi kolonudur. Özellik mühendisliği, ham veriyi modelin daha iyi anlayacağı biçime çevirmektir.

### 4.1 Çok kategorili kolonlar ✅
**Ne demek?** Bir kolonda 500 farklı şehir varsa, her biri için ayrı bir kolon açmak hem yavaş hem anlamsızdır. Hedef kodlama (her kategorinin geçmiş hedef ortalamasını kullanma) daha iyi olabilir. Ama bunu dikkatli yapmak gerekir; yoksa sızıntı yaratır.

### 4.2 Döngüsel zaman özellikleri ✅
**Ne demek?** Ay numarası 12 ile 1 birbirine çok uzak görünür, oysa Aralık ile Ocak komşudur. Sinüs ve kosinüs dönüşümü bu döngüselliği yakalar.

**Benzetme:** Saat 23:50 ile 00:10 arası 20 dakikadır, ama sayılar olarak çok uzaktır.

### 4.3 Geçmişe dayalı özellikler ⚠️ Zaman serisi tahmininde var; sınıflandırmada kimlik tabanlı gecikme yok
**Ne demek?** "Bu müşterinin son 30 günde kaç siparişi var?" gibi özellikler. Çoğu iş verisinde en güçlü sinyal budur. Ama geleceği görmemek için yalnızca o tarihten önceki veriyi kullanmak gerekir.

### 4.4 Aykırı değerler ✅
**Ne demek?** Diğerlerinden çok uzakta olan değerler. Şu an bunları yalnızca raporluyoruz. Kırpma (üst sınırın üstünü sınıra çekmek) ya da log dönüşümü 🔜.

### 4.5 Otomatik özellik seçimi ⚠️ Kararlılık analizi var; eğitimi otomatik değiştirmiyor
**Ne demek?** Çok sayıda kolon, modelin gürültüye boğulmasına yol açar. Önemsiz olanları elemek gerekir.

---

## Bölüm 5: Model kapsamı

### 5.1 Daha güçlü ağaç modelleri ✅
LightGBM, XGBoost ve CatBoost gibi kütüphaneler, tablo verilerinde çoğu zaman en iyi sonucu verir. CatBoost kategorik kolonları kendisi güvenli biçimde işler.

### 5.2 Erken durdurma ✅ LightGBM/XGBoost için; sklearn modellerinde gerekmez
Boosting modelleri çok tur öğrenebilir ama bir noktadan sonra ezberlemeye başlar. Erken durdurma, doğrulama skoru artmayı bıraktığında eğitimi keser.

### 5.3 Regresyon desteği ✅
Bugün yalnızca "evet/hayır" tipi sınıflandırma var. "Teslimat kaç gün sürer?" gibi sayısal hedefler için MAE, RMSE gibi ölçütler ve sayısal maliyet gerekir.

### 5.4 Zaman serisi ve geri test ✅
Geleceği tahmin ederken geçmişe dönüp "eğer o zaman bu modeli kullansaydık ne olurdu?" diye sınamak. Mevsimsellik (yaz-kış farkı gibi) de dikkate alınmalı. Bugün tek bir zaman kesimi var.

### 5.5 Çok sınıflıda maliyet matrisi ✅
Üç sınıflı bir problemde, "A'yı B sanmak" ile "A'yı C sanmak" aynı bedele sahip olmayabilir. Her hata çifti için ayrı maliyet girilebilmeli.

---

## Bölüm 6: Yaşam döngüsü ve izleme

Model bir kez eğitilip bırakılmaz. Dünya değişir, veri değişir, model eskir.

### 6.1 Veri kayması (drift) ✅
**Ne demek?** Eğitimde kullanılan verinin dağılımı zamanla değişir. Örneğin pandemi öncesi ve sonrası müşteri davranışı çok farklıdır. Yeni veriyi eski veriyle karşılaştırıp farkı ölçmek gerekir.

**Benzetme:** Bir haritayla yol tarif etmek. Yollar değiştiyse harita eskimiştir; kullanmadan önce kontrol etmek gerekir.

### 6.2 Model kartı ✅
Modelin "kimlik kartı": ne için yapıldığı, hangi veriyle eğitildiği, başarısı, bilinen sınırları ve nerede kullanılmaması gerektiği. Herkesin okuyabileceği kısa bir belge.

### 6.3 Deney kaydı ✅
Her çalıştırmanın ayarlarını ve sonucunu saklamak. Altı ay sonra "neden bu ayarı seçtik?" sorusunun cevabı bulunabilmeli.

### 6.4 Yeniden üretilebilirlik ✅
Aynı sonucu tekrar elde edebilmek için: veri parmak izi (hash), kütüphane sürümleri ve rastgelelik tohumu (seed) birlikte kaydedilmeli. Tohum, rastgele sayıların her seferinde aynı sırayla gelmesini sağlar.

---

## Bölüm 7: Veri kalitesi

Model, verinin kalitesi kadar iyidir. "Çöp girerse çöp çıkar" ilkesi.

### 7.1 Etiket kalitesi ⚠️ Şüpheli etiket listesi var; gürültü dayanıklılık testi ayrı
**Ne demek?** Hedef kolon (ör. "geç kaldı mı?") gerçekten doğru mu? Yanlış etiketler modeli yanıltır. Bazen etiket, gerçek olaydan önce ya da sonra yazılmış olabilir.

### 7.2 Eksik verinin nedeni 🔜
**Ne demek?** Bir değer neden boş? Rastgele mi (ör. kayıt hatası), yoksa bir şeyle ilgili mi (ör. yüksek gelirli kişiler gelir sormamış)? İkincisi modeli yanıltır ve doldurma yöntemi buna göre seçilmelidir.

### 7.3 Mantık kontrolleri ✅
**Ne demek?** Kolonların birbiriyle tutarlılığı: yaş negatif olamaz, teslim tarihi sipariş tarihinden önce olamaz, gelecek tarihli işlem olmaz. Bu hatalar otomatik kurallarla yakalanabilir.

---

## Özet tablo

| Bölüm | Konu | Durum |
|---|---|---|
| 0 | Karar, maliyet, kapsam | ✅ Rehber |
| 1.1 | Eşik ve ayar iyimserliği | ⚠️ İç içe CV var, ölçüm raporu eski |
| 1.2 | Belirsizlik aralıkları | ✅ |
| 1.3 | Sızıntı ve grup bölmesi | ✅ |
| 2.1 | Kalibrasyon (ölçüm ve düzeltme) | ✅ |
| 2.2 | Basit referanslar | ✅ |
| 2.3 | Sınıf ağırlığı deneyi | ✅ |
| 3.1 | Değişken önemi | ✅ |
| 3.2 | Gerçek SHAP | 🔜 |
| 3.3 | Alt grup performansı | ✅ |
| 3.4 | Kısmi bağımlılık | ✅ |
| 4.1 / 4.2 / 4.4 | Hedef kodlama, döngüsel tarih, aykırı değer | ✅ |
| 4.3 | Gecikme özellikleri | ⚠️ Zaman serisinde var |
| 4.5 | Otomatik özellik seçimi | ⚠️ Yalnızca kararlılık analizi |
| 5.1 / 5.2 | LightGBM, XGBoost, erken durdurma | ✅ |
| 5.3 | Regresyon | ✅ |
| 5.4 / 5.5 | Zaman geri testi, çok sınıflı maliyet | ✅ |
| 6.1 – 6.4 | Kayma, model kartı, deney kaydı, yeniden üretilebilirlik | ✅ |
| 7.1 | Etiket kalitesi | ⚠️ Şüpheli etiketler var |
| 7.2 | Eksik verinin nedeni | 🔜 |
| 7.3 | Mantık kontrolleri | ✅ |

## Durum güncellemesi (son sürüm)

Kodda bulunan ve bu rehberin anlattığı özellikler:

- Ölçüm: iç içe CV, belirsizlik aralıkları, basit referanslar, grup bölmesi, sızıntı taraması, kalibrasyon ölçümü ve düzeltmesi (isotonic / Platt)
- Açıklanabilirlik: değişken önemi, yerel etki (tam SHAP değil), alt grup performansı, kısmi bağımlılık
- Özellikler: hedef kodlama, döngüsel tarih, aykırı değer kırpma, mantık kuralları
- Modeller: LightGBM ve XGBoost (kuruluysa otomatik, erken durdurmalı), regresyon, zaman geri testi, çok sınıflı maliyet matrisi
- Yaşam döngüsü: kayma (PSI), model kartı, deney kaydı, eğitilmiş modeli kaydetme (`.joblib`)
- Veri kalitesi: şüpheli etiket listesi (otomatik değiştirmez), mantık kuralları

Hâlâ yapılmayanlar, dürüstçe:

- 3.2 Gerçek SHAP: `shap` kütüphanesi ve ağır hesap gerektirir
- 4.3 Kimlik tabanlı gecikme: müşteri/ürün geçmişine bakan kurallar gerektirir (zaman serisi tahmininde var)
- 4.5 Otomatik özellik seçimi: şu an arayüzdeki kutu yalnızca kararlılık analizini açar, eğitimi değiştirmez
- 7.1 Etiket gürültüsü dayanıklılık testi: eğitim etiketlerini bilinçli bozup yeniden ölçmek gerektirir
- 7.2 Eksik verinin nedeni: kolon bazında eksiklik analizi
- Zamanlanmış izleme ve yeniden eğitim takvimi: kayma ölçülür ama otomatik çalışmaz

Bu sürümde değişenler: model kaydetme ve yükleme, kalibrasyon ayarının gerçekten uygulanması, eğitim sonrası çökmenin düzeltilmesi, maliyet matrisi giriş biçimi (`0 1 5 | 1 0 2 | 4 1 0`), temel ve gelişmiş ayarların ayrılması.

---

## Genel ilke: karar katmanı (tüm görevler için)

Veri bilimi bir tahmin işi değil, bir karar işidir. Tahmin ne kadar iyi olursa olsun, yanlış kararın bedeli
eşit değilse modelin çıktısı doğrudan kullanılmamalıdır. Bu yüzden her görev türünde bir karar kuralı vardır:

| Görev | Karar kuralı | Ne ayarlanır | Yanlış karar iki yönde de pahalı mı? |
|---|---|---|---|
| Sınıflandırma | Eşik | Olasılık sınırı (maliyetle seçilir) | Evet: FN ve FP ayrı maliyetli |
| Regresyon | Karar payı | Tahmine eklenen kayma (artıkların yüzdeliği) | Evet: eksik ve fazla tahmin ayrı maliyetli |
| Zaman serisi | Karar payı | Tahmin + güvenlik payı (stok gibi) | Evet: eksik stok ve fazla stok |

Ortak mantık: beklenen maliyeti en aza indiren tahmin, koşullu dağılımın **q = eksik maliyeti / (eksik + fazla maliyeti)**
yüzdeliğidir. Eşit maliyette bu medyandır. Bu, haber satıcı probleminin (newsvendor) klasik sonucudur.

Neden regresyonda sınıf ağırlığı yok? Sınıf ağırlığı, bir sınıfın az olmasını telafi eder. Sayısal hedefte
"sınıf" yoktur. Onun yerine çarpık hedef sorunu (log dönüşümü) ve asimetrik hata maliyeti vardır.

Küçük veri uyarısı: Erken durdurma için iç doğrulama kümesi en az 40 satır olur. Eğitim verisi 200 satırın
altındaysa erken durdurma kapatılır ve sabit tur sayısı kullanılır. Böyle bir veride durma noktası şansa bağlıdır.
