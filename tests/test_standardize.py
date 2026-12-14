import numpy as np
import pandas as pd

from mlkit.standardize import StandardRules, normalize_name, propose_rules, standardize


def _messy():
    return pd.DataFrame({
        "Satış Tarihi": ["01.02.2025", "02.02.2025", "03.02.2025", "32.02.2025", None, "01.02.2025"],
        "Şube Adı ": [" Kadıköy", "Beşiktaş ", "Kadıköy", "Ankara", None, " Kadıköy"],
        "Tutar (TL)": ["1.234,50", "980,00", "500,25", "bilinmiyor", None, "1.234,50"],
        "Adet": [2, 1, 3, 1, 1, 2],
    })


def test_normalize_name_handles_turkish_and_symbols():
    assert normalize_name("Satış Tutarı (TL)") == "satis_tutari_tl"
    assert normalize_name("  İlçe-Kodu ") == "ilce_kodu"
    assert normalize_name("%%%") == "kolon"


def test_propose_rules_finds_dates_and_text_numbers():
    rules = propose_rules(_messy())
    assert "Satış Tarihi" in rules.dates
    assert "Tutar (TL)" in rules.numeric
    assert "Adet" not in rules.numeric          # zaten sayı
    assert rules.rename["Satış Tarihi"] == "satis_tarihi"


def test_standardize_converts_and_logs_lost_values():
    df = _messy()
    rules = propose_rules(df)
    clean, log = standardize(df, rules)
    assert list(clean.columns)[:3] == ["satis_tarihi", "sube_adi", "tutar_tl"]
    assert clean["tutar_tl"].iloc[0] == 1234.5
    assert pd.api.types.is_datetime64_any_dtype(clean["satis_tarihi"])
    assert clean["sube_adi"].iloc[0] == "Kadıköy"                     # boşluklar temizlendi
    assert any("okunamadı" in line for line in log)                    # 'bilinmiyor' ve 32.02 raporlandı
    assert any("tekrar eden" in line for line in log)                  # aynı satır iki kez


def test_drop_duplicates_and_empty_rows_are_optional():
    df = pd.DataFrame({"a": [1, 1, np.nan], "b": [2, 2, np.nan]})
    clean, _ = standardize(df, StandardRules(drop_empty_rows=False, drop_duplicates=False))
    assert len(clean) == 3
    clean2, _ = standardize(df, StandardRules())
    assert len(clean2) == 1


def test_rules_roundtrip_through_json_and_apply_to_new_data():
    rules = propose_rules(_messy())
    rules.computed = {"toplam": "tutar_tl * adet"}
    again = StandardRules.from_json(rules.to_json())
    new = _messy().iloc[:3].copy()
    clean, log = standardize(new, again)
    assert "toplam" in clean.columns
    assert clean["toplam"].iloc[0] == 1234.5 * 2
    assert any("Hesaplanan kolon" in line for line in log)


def test_bad_computed_expression_is_logged_not_fatal():
    df = pd.DataFrame({"a": [1.0, 2.0]})
    clean, log = standardize(df, StandardRules(computed={"x": "a * ("}))
    assert "x" not in clean.columns
    assert any("hesaplanamadı" in line for line in log)
