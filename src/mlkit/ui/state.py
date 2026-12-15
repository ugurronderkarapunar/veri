"""Oturum durumu tek yerden yönetilir.

Kurallar:
- Kaynak (dosya, sayfa ya da örnek veri) değişince bütün dashboard ayarları sıfırlanır; eski ayar yeni veriye
  taşınmaz.
- Kaynağa özel anahtarlar (kurallar, formül, hedef) kaynağın kısa kimliğiyle (ns) adlandırılır.
- Kayıtlı ayar ya da şablon, widget'lar oluşturulmadan önce uygulanır (Streamlit kuralı)."""
from __future__ import annotations

import hashlib

import streamlit as st

GLOBAL_PREFIXES = ("dash_", "flt_", "pv_", "_cfg_applied", "_rules_sig", "_pending_dash")
DASH_WIDGETS = (("measure", "dash_measure"), ("agg", "dash_agg"), ("date_col", "dash_date"),
                ("period", "dash_period"), ("top_n", "dash_topn"))


def begin_source(source: str) -> str:
    """Kaynak değiştiyse dashboard durumunu temizler; kaynağın kısa kimliğini döndürür."""
    if st.session_state.get("source") != source:
        for key in [k for k in st.session_state.keys() if str(k).startswith(GLOBAL_PREFIXES)]:
            del st.session_state[key]
        st.session_state["source"] = source
    return hashlib.md5(source.encode("utf-8")).hexdigest()[:8]


def seed(key: str, value, force: bool = False) -> None:
    """Widget değerini oturuma yazar. force=True ise (yeni kural dosyası yüklendiğinde) üzerine yazar."""
    if force or key not in st.session_state:
        st.session_state[key] = value


def select(label: str, options: list, key: str, default_index: int = 0):
    """Seçim kutusu. Oturumda geçerli bir değer varsa onu kullanır."""
    if key in st.session_state and st.session_state[key] in options:
        return st.selectbox(label, options, key=key)
    return st.selectbox(label, options, index=min(default_index, len(options) - 1), key=key)


def multi(label: str, options: list, key: str, default=()):
    """Çoklu seçim. Seçenek dışı değerleri atar."""
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]
        return st.multiselect(label, options, key=key)
    return st.multiselect(label, options, default=[v for v in default if v in options], key=key)


def take_pending_config() -> dict | None:
    """Şablondan gelen, henüz uygulanmamış dashboard ayarını alır ve kuyruktan çıkarır."""
    return st.session_state.pop("_pending_dash", None)


def apply_dash_config(cfg: dict, cats: list[str], ns: str) -> None:
    """Kayıtlı ayarı (ya da şablondaki dashboard ayarını) widget oturum değerlerine yazar."""
    for field, widget_key in DASH_WIDGETS:
        if cfg.get(field) is not None:
            st.session_state[widget_key] = cfg[field]
    if cfg.get("dims") is not None:
        st.session_state["dash_dims"] = [c for c in cfg["dims"] if c in cats]
    if cfg.get("filter_cols") is not None:
        st.session_state["dash_filter_cols"] = [c for c in cfg["filter_cols"] if c in cats]
    if cfg.get("formulas") is not None:
        st.session_state[f"kpif_{ns}"] = "\n".join(f"{k} = {v}" for k, v in cfg["formulas"].items())
    if cfg.get("targets") is not None:
        st.session_state[f"tgt_{ns}"] = "\n".join(f"{k} = {v}" for k, v in cfg["targets"].items())
