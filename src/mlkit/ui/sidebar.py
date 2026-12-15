"""Kenar çubuğu: kaynak seçimi ve önbellekli dosya okuma."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from mlkit.loading import TableLoadError, is_excel, list_sheets, read_table
from mlkit.sample import make_sales_sample
from mlkit.standardize import StandardRules, standardize_full

from .helpers import UPLOAD_TYPES


@dataclass
class Choice:
    use_sample: bool
    upload: object | None
    sheet: str | None
    upload2: object | None

    @property
    def source(self) -> str | None:
        if self.use_sample:
            return "sample"
        if self.upload is not None:
            return f"{self.upload.name}:{self.upload.size}:{self.sheet}"
        return None


@st.cache_data(show_spinner=False)
def cached_read(name: str, data: bytes, sheet: str | None) -> pd.DataFrame:
    return read_table(name, data, sheet)


@st.cache_data(show_spinner=False)
def cached_standardize(raw: pd.DataFrame, rules_json: str):
    return standardize_full(raw, StandardRules.from_json(rules_json))


def render_sidebar() -> Choice:
    with st.sidebar:
        st.header("Veri")
        use_sample = st.checkbox("Örnek satış verisi kullan")
        upload = st.file_uploader("CSV veya Excel", type=UPLOAD_TYPES)
        sheet = None
        if upload is not None and is_excel(upload.name):
            try:
                sheets = list_sheets(upload.name, upload.getvalue())
            except TableLoadError:
                sheets = []
            if len(sheets) > 1:
                sheet = st.selectbox("Sayfa", sheets)
            elif sheets:
                sheet = sheets[0]
        upload2 = st.file_uploader("Karşılaştırma dosyası (isteğe bağlı)", type=UPLOAD_TYPES, key="cmp_upload",
                                   help="İkinci bir dönem dosyası (örn. Ekim). Aynı kuralla standartlaştırılır.")
    return Choice(use_sample, upload, sheet, upload2)


def load_source(choice: Choice) -> pd.DataFrame | None:
    """Seçilen kaynağı okur. Hata varsa kullanıcıya gösterir ve None döner."""
    if choice.use_sample:
        return make_sales_sample()
    if choice.upload is None:
        return None
    try:
        return cached_read(choice.upload.name, choice.upload.getvalue(), choice.sheet)
    except TableLoadError as exc:
        st.error(str(exc))
        return None
