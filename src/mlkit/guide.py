"""Kullanıcı rehberi: terimler sözlüğü ve adım göstergesi. Saf Python; test edilebilir."""
from __future__ import annotations

WIZARD_STEPS = ["Veri yükle", "Hedef ve ayarlar", "Kapılar (veri, sızıntı)", "Sonuç ve karar"]

GLOSSARY = {
    "Yakalama oranı (recall)": "Gerçek olayların kaçını yakaladık? Örnek: 100 arızadan 72'si yakalandıysa %72.",
    "Doğruluk oranı (precision)": "Uyardığımız kayıtların kaçı gerçekten olaydı? Örnek: 100 uyarıdan 64'ü gerçekse %64.",
    "Eşik": "Bir kaydın 'uyarı' sayılması için gereken olasılık sınırı. Düşürürseniz daha çok yakalarsınız, daha çok yanlış alarm da olur.",
    "Kapasite": "Ekibinizin incelemeye yetebileceği satır oranı. Örnek: 'En riskli %10'u inceleyebiliriz.'",
    "AUC (ROC)": "Modelin olayı olmayanlardan ayırma gücü. 0,5 rastgele tahmin, 1,0 mükemmel demektir.",
    "PR AUC": "Nadir olaylarda daha anlamlı bir güç ölçüsü. Yüksek olması, olayların öne çıkarıldığını gösterir.",
    "Kalibrasyon": "Model '%70' dediğinde gerçekten %70'i olaysa, olasılıklar güvenilirdir.",
    "Sızıntı (leakage)": "Hedefin, tahmin anından sonra oluşmuş bir bilgiden tahmin edilmesi. Sonuçlar gerçekte olduğundan iyi görünür.",
    "MAE": "Tahminlerin ortalama olarak kaç birim saptığı. Örnek: MAE 2 gün ise tahmin ortalama 2 gün sapıyor.",
    "R²": "Modelin hedefteki değişimin yüzde kaçını açıkladığı. 0 hiç yardımcı değil, 1 mükemmel.",
    "Basit referans": "Hiç model kullanmadan yapılan tahmin: sayılar için medyan, zaman serisi için son değer.",
    "Test verisi": "Model eğitilirken hiç görmediği, sınav gibi kullanılan veri kısmı.",
    "Çapraz doğrulama (CV)": "Eğitim verisini parçalara bölüp sırayla sınav yaparak modelin kararlılığını ölçme.",
    "Kayma (drift)": "Yeni verinin dağılımının eğitim verisinden zamanla farklılaşması. Model eskiyebilir.",
}


def wizard_step(has_source: bool, has_result: bool, gate_passed: bool = False) -> int:
    """Hangi adımda olduğumuz (0-tabanlı). Sonuç varsa son adım."""
    if has_result:
        return 3
    if gate_passed:
        return 2
    if has_source:
        return 1
    return 0
