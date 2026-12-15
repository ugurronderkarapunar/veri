"""1. sekme: standartlaştırma kuralları ve işlem günlüğü."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from mlkit.standardize import StandardRules, normalize_name, propose_rules
from mlkit.template import template_from_json

from . import state
from .helpers import exclusions_text, parse_computed, parse_exclusions
from .sidebar import cached_standardize


def _rules_inputs(raw: pd.DataFrame, ns: str):
    """Kural dosyası yüklemesi: (temel kurallar, şablondaki dashboard ayarı, imza)."""
    proposal = propose_rules(raw)
    rules_file = st.file_uploader("Kayıtlı kural ya da şablon dosyası (.json, isteğe bağlı)", type=["json"],
                                  key=f"rf_{ns}")
    if rules_file is None:
        return proposal, None, None
    sig = (rules_file.name, rules_file.size)
    try:
        base, tpl_dash = template_from_json(rules_file.getvalue().decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        st.error(f"Dosya okunamadı: {exc}")
        return proposal, None, None
    st.success("Kurallar yüklendi." + (" Şablonun dashboard ayarı da uygulanacak." if tpl_dash else ""))
    return base, tpl_dash, sig


def _seed_widgets(raw: pd.DataFrame, base: StandardRules, ns: str, force: bool) -> None:
    cols = list(raw.columns)
    for i, c in enumerate(cols):
        state.seed(f"rn_{ns}_{i}", base.rename.get(c, ""), force)
        state.seed(f"ds_{ns}_{i}", base.descriptions.get(base.rename.get(c, normalize_name(c)),
                                                         base.descriptions.get(c, "")), force)
    state.seed(f"num_{ns}", [c for c in base.numeric if c in cols], force)
    state.seed(f"dat_{ns}", [c for c in base.dates if c in cols], force)
    state.seed(f"msk_{ns}", [c for c in base.mask if c in cols], force)
    state.seed(f"de_{ns}", base.drop_empty_rows, force)
    state.seed(f"dd_{ns}", base.drop_duplicates, force)
    state.seed(f"cmp_{ns}", "\n".join(f"{k} = {v}" for k, v in base.computed.items()), force)
    state.seed(f"exc_{ns}", exclusions_text(base.exclude), force)


def _edit_expander(cols: list, ns: str) -> tuple[dict, dict]:
    """Kural düzenleme alanı. Döndürür: (yeniden adlandırmalar, açıklamalar)."""
    rename: dict = {}
    descriptions: dict = {}
    with st.expander("Kuralları düzenle", expanded=False):
        st.markdown("**Kolon adları** (boş bırakırsanız otomatik düzeltilir)")
        for i, c in enumerate(cols):
            value = st.text_input(f"'{c}' →", key=f"rn_{ns}_{i}", placeholder=str(c))
            if value.strip():
                rename[c] = value.strip()
        st.multiselect("Metin olarak gelen SAYI kolonları", cols, key=f"num_{ns}")
        st.multiselect("Metin olarak gelen TARİH kolonları", cols, key=f"dat_{ns}")
        st.multiselect("KVKK maskesi (değerler takma adla değişir)", cols, key=f"msk_{ns}")
        c1, c2 = st.columns(2)
        c1.checkbox("Tamamen boş satırları sil", key=f"de_{ns}")
        c2.checkbox("Tekrar eden satırları sil", key=f"dd_{ns}")
        st.text_area("Hesaplanan kolonlar (her satır: ad = ifade)", key=f"cmp_{ns}",
                     placeholder="net_tutar = tutar_tl * 0.8",
                     help="İfadelerde standartlaştırılmış kolon adlarını kullanın.")
        st.text_area("Satır hariç tutma (her satır: kolon | işlem | değer)", key=f"exc_{ns}",
                     placeholder="Devam durumu | içerir | Raporlu",
                     help="Kolon adı orijinal ya da düzeltilmiş ad olabilir. İşlemler: eşittir, eşit değil, içerir, "
                          "içermez. Bu koşulu sağlayan satırlar çıkarılır. Büyük/küçük harf ve boşluk yok sayılır.")
        st.markdown("**Veri sözlüğü** (her kolonun iş anlamı; rapor ve Excel'e eklenir)")
        for i, c in enumerate(cols):
            new = rename.get(c, normalize_name(c))
            text = st.text_input(f"{new}", key=f"ds_{ns}_{i}", placeholder="örn. fatura tutarı, KDV dahil")
            if text.strip():
                descriptions[new] = text.strip()
    return rename, descriptions


def section_standardize(raw: pd.DataFrame, ns: str):
    """Döndürür: (temiz veri, işlem günlüğü, istatistikler, kurallar)."""
    st.header("1. Standartlaştırma")
    st.caption("Sistem önerileri uyguladı. Değiştirmek istediğiniz yeri düzenleyin. Kurallar ve dashboard ayarı "
               "bir şablon olarak indirilip sonraki verilerde tek adımda uygulanabilir.")
    cols = list(raw.columns)
    base, tpl_dash, sig = _rules_inputs(raw, ns)
    force = st.session_state.get("_rules_sig") != sig
    if force:
        st.session_state["_rules_sig"] = sig
        if tpl_dash:
            st.session_state["_pending_dash"] = tpl_dash
    _seed_widgets(raw, base, ns, force)
    rename, descriptions = _edit_expander(cols, ns)

    rules = StandardRules(
        rename=rename,
        numeric=tuple(st.session_state.get(f"num_{ns}", ())),
        dates=tuple(st.session_state.get(f"dat_{ns}", ())),
        drop_empty_rows=bool(st.session_state.get(f"de_{ns}", True)),
        drop_duplicates=bool(st.session_state.get(f"dd_{ns}", True)),
        computed=parse_computed(st.session_state.get(f"cmp_{ns}", "")),
        mask=tuple(st.session_state.get(f"msk_{ns}", ())),
        descriptions=descriptions,
        exclude=parse_exclusions(st.session_state.get(f"exc_{ns}", "")))
    clean, log, stats = cached_standardize(raw, rules.to_json())
    with st.expander(f"İşlem günlüğü ({len(log)} madde)", expanded=True):
        for line in log or ["Değişiklik yapılmadı."]:
            st.markdown(f"- {line}")
    st.download_button("Kuralları indir (JSON)", rules.to_json().encode("utf-8"), file_name="kurallar.json",
                       mime="application/json", key=f"rules_dl_{ns}")
    return clean, log, stats, rules
