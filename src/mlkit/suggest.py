"""Eğitimden önce veri hazırlık önerileri ve eğitimden sonra düz dille karar özeti.

Her fonksiyon saf Python'dır (Streamlit bağımlılığı yok), bu yüzden doğrudan test edilebilir.
"""
from __future__ import annotations

import pandas as pd

MISSING_WARN = 0.4
HIGH_CARD = 50
SMALL_DATA = 500


def prep_suggestions(df: pd.DataFrame) -> list[tuple[str, str]]:
    """(seviye, metin) listesi. Seviye: 'dikkat' ya da 'öneri'. Hedefe bağlı olmayan kontroller."""
    out: list[tuple[str, str]] = []
    n = len(df)
    if n < SMALL_DATA:
        out.append(("dikkat", f"Veri {n} satır. {SMALL_DATA} satırın altında sonuçlar kararsız olabilir."))
    for col in df.columns:
        s = df[col]
        nunique = s.nunique(dropna=True)
        missing = s.isna().mean()
        if missing >= MISSING_WARN:
            out.append(("dikkat", f"**{col}** değerlerinin %{missing * 100:.0f}'i boş. Doldurma mı, çıkarma mı, karar verin."))
        if nunique <= 1:
            out.append(("dikkat", f"**{col}** sabit (tek değer). Modele katkısı yok; çıkarın."))
            continue
        if n >= 20 and nunique == n and not pd.api.types.is_float_dtype(s):
            out.append(("öneri", f"**{col}** her satırda farklı (kimlik gibi). Modele girerse ezberlemeye yol açar; "
                                 "'Modele girmeyecek kolonlar'a ekleyin."))
        if not pd.api.types.is_numeric_dtype(s) and nunique > HIGH_CARD:
            out.append(("öneri", f"**{col}** {nunique} farklı kategori içeriyor. One-hot yerine hedef kodlama deneyin."))
    return out


def decision_summary(res) -> list[str]:
    """İkili sınıflandırma sonuçlarını iş diliyle özetler. Sayılar test verisinden gelir."""
    if res.problem_type != "binary":
        return []
    m = res.test_metrics
    lines = [
        f"Test verisinde gerçek pozitiflerin **%{m['recall'] * 100:.0f}**'i yakalandı.",
        f"Model 'pozitif' dediğinde bunun **%{m['precision'] * 100:.0f}**'i gerçekti.",
        f"Eşik **{res.threshold.threshold:.2f}** olarak, kaçırma maliyeti {res.config.fn_cost:g} ve "
        f"yanlış alarm maliyeti {res.config.fp_cost:g} girilerek seçildi.",
    ]
    if res.capacity is not None and len(res.capacity):
        sel = res.capacity[res.capacity["kapasite"] == "%10"]
        row = sel.iloc[0] if len(sel) else res.capacity.iloc[-1]
        lines.append(
            f"En riskli **{row['kapasite']}** satır incelenirse pozitiflerin **%{row['recall'] * 100:.0f}**'i "
            f"yakalanır (taban orana göre {row['lift']} kat). Kapasiteniz sınırlıysa bu rakam eşikten daha önemlidir.")
    return lines


SIMPLE_RULES = ("Hiç uyarı verme", "Herkese uyarı ver")
BEATS_SIMPLE = 0.10   # model en iyi basit kuraldan en az %10 daha ucuzsa "belirgin iyi" sayılır


def baseline_verdict(baseline: pd.DataFrame) -> dict:
    """Modelin basit kurallardan (hiç uyarı verme / herkese uyarı verme) iyi olup olmadığına karar verir.

    Seviye: 'iyi' (en az %10 daha ucuz), 'benzer' (0-%10 arası ucuz), 'kotu' (daha pahalı).
    Dönen sözlük: level, title, body. Metinler teknik olmayan (junior) kullanıcı için yazılmıştır.
    """
    costs = dict(zip(baseline["yöntem"], baseline["toplam maliyet"], strict=True))
    if "Bizim model" not in costs:
        raise ValueError("Temel çizgi tablosunda model satırı yok")
    model = float(costs["Bizim model"])
    best_name = min(SIMPLE_RULES, key=lambda k: costs[k])
    simple = float(costs[best_name])
    if simple <= 0:
        return {"level": "benzer", "title": "Basit kurallarla fark ölçülemedi",
                "body": "Basit kuralların maliyeti sıfır. Maliyet değerlerini kontrol edin."}
    saving = (simple - model) / simple
    if saving >= BEATS_SIMPLE:
        return {"level": "iyi",
                "title": "Model, basit kurallardan belirgin biçimde daha iyi",
                "body": f"En iyi basit kurala ({best_name.lower()}) göre toplam maliyet %{saving * 100:.0f} daha düşük."}
    if saving >= 0:
        return {"level": "benzer",
                "title": "Model basit kurallara yakın; kazanç küçük",
                "body": f"Toplam maliyet farkı %{saving * 100:.0f}. Bu kadar küçük fark test verisinin şansından "
                        "kaynaklanmış olabilir. Modeli kullanmadan önce daha fazla veriyle deneyin."}
    return {"level": "kotu",
            "title": "Bu veriyle model basit kuraldan kötü; karar desteği önerilmez",
            "body": f"Model, '{best_name.lower()}' kuralından %{-saving * 100:.0f} daha pahalı. "
                    "Basit kural bu veri için yeterli olabilir."}


RULE_EXPLANATIONS = {
    "Hiç uyarı verme": "Kimseye uyarı vermezsiniz. Gerçek olayların hepsini kaçırırsınız.",
    "Herkese uyarı ver": "Herkese uyarı verirsiniz. Olayların hepsini yakalarsınız ama olmayanlara da uyarı gider.",
    "Bizim model": "Model, eşik üzerindeki satırlara uyarı verir.",
}


def skill_verdict(improvement: float, reference: str) -> dict:
    """Regresyon ve zaman serisi için: model, basit referanstan ne kadar iyi? improvement = 1 - model_hata / referans_hata."""
    if improvement != improvement:  # NaN
        return {"level": "benzer", "title": "Karşılaştırma yapılamadı",
                "body": f"'{reference}' referansının hatası sıfır ya da hesaplanamadı."}
    if improvement >= BEATS_SIMPLE:
        return {"level": "iyi", "title": f"Model, '{reference}' referansından belirgin biçimde daha iyi",
                "body": f"Hata, referansa göre %{improvement * 100:.0f} daha düşük."}
    if improvement >= 0:
        return {"level": "benzer", "title": f"Model '{reference}' referansına yakın; kazanç küçük",
                "body": f"Hata farkı %{improvement * 100:.0f}. Bu fark şansdan kaynaklanmış olabilir."}
    return {"level": "kotu", "title": f"Bu veriyle model '{reference}' referansından kötü; tahmin güvenilmez",
            "body": f"Hata, referanstan %{-improvement * 100:.0f} daha büyük. Basit referans bu veri için yeterli olabilir."}


def next_steps(level: str, gate_status: str = "tamam", leak_removed: bool = False) -> list[str]:
    """Sonuç seviyesine göre kullanıcıya ne yapacağını söyleyen kısa öneriler."""
    steps: list[str] = []
    if leak_removed:
        steps.append("Sızıntı şüphesi olan kolonlar çıkarıldı; sonuçlar bu kolonlar olmadan hesaplandı.")
    if gate_status == "kapalı":
        return steps + ["Veri kapısındaki kapalı kontrolleri düzeltip yeniden deneyin."]
    if level == "iyi":
        steps += ["Modeli indirip 'Kayıtlı modelle tahmin' bölümünde yeni verilerde kullanabilirsiniz.",
                  "Kapasite ya da maliyet değerlerini iş ekibinizle birlikte bir kez daha gözden geçirin."]
    elif level == "benzer":
        steps += ["Daha fazla veri toplayın ya da geçmiş davranışa ait kolon ekleyin.",
                  "Sonucu tek başına karar için kullanmayın; yardımcı bilgi olarak okuyun."]
    else:
        steps += ["Bu veriyle karar desteği önerilmez.",
                  "Hedefin doğru tanımlandığını ve tahmin anında bilinebildiğini kontrol edin.",
                  "Basit kuralı (ör. geçen dönemin değeri) iş kuralı olarak kullanmayı değerlendirin."]
    if gate_status == "dikkat":
        steps.append("Veri kapısındaki dikkat notlarını sonuçları yorumlarken hatırlayın.")
    return steps
