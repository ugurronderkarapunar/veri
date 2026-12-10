"""mlkit Streamlit arayüzü.  Çalıştırma (proje kökünden):  streamlit run app.py

Akış: veri yükle → hedef ve maliyet ayarla → eğit → sonuçları incele (eşik simülatörü) → tek kayıt tahmini.
Her kullanıcının verisi ve modeli yalnızca kendi oturumunda (st.session_state) tutulur.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

# Paketi her çalışma dizininden bulmak için src/ klasörünü öne al (bkz. src layout).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlkit import CustomFeature, PipelineConfig, run
from mlkit.costs import choose_threshold, cost_curve
from mlkit.models import AVAILABLE_MODELS
from mlkit.sample import make_sample_data

NO_TIME = "(yok)"
AUTO = "(otomatik)"
LEVEL_UI = {"KRİTİK": st.error, "UYARI": st.warning}


# ---------- yardımcılar ----------

@st.cache_data(show_spinner=False)
def read_upload(name: str, data: bytes) -> pd.DataFrame:
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    for enc in ("utf-8-sig", "cp1254"):  # Türkçe Excel'den çıkan CSV'ler çoğunlukla cp1254
        try:
            return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Kodlama tanınmadı")


def _coerce(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_labels(text: str) -> tuple:
    """'0=Geç kalmadı, 1=Geç kaldı' → ((0, 'Geç kalmadı'), (1, 'Geç kaldı'))"""
    pairs = []
    for part in text.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip() and v.strip():
                pairs.append((_coerce(k.strip()), v.strip()))
    return tuple(pairs)


def parse_features(text: str) -> tuple:
    """Her satır 'ad = ifade' → CustomFeature. Örn: oran = x1 / x2"""
    feats = []
    for line in text.splitlines():
        if "=" in line:
            name, expr = line.split("=", 1)
            if name.strip() and expr.strip():
                feats.append(CustomFeature(name.strip(), expr.strip()))
    return tuple(feats)


def fmt(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


# ---------- bölümler ----------

def config_form(df: pd.DataFrame):
    """Ayar formu. Gönderilince (submitted=True) PipelineConfig döner."""
    st.header("2. Hedef ve ayarlar")
    with st.form("config_form"):
        c1, c2, c3 = st.columns(3)
        target = c1.selectbox("Tahmin edilecek kolon", list(df.columns),
                             index=len(df.columns) - 1,
                             help="Varsayılan: son kolon. Sürekli sayılar sınıflandırma için uygun değildir.")
        drop_cols = c2.multiselect("Modele girmeyecek kolonlar", list(df.columns))
        time_col = c3.selectbox("Zaman kolonu (varsa)", [NO_TIME, *df.columns])

        values = sorted(pd.unique(df[target].dropna()).tolist(), key=str)
        pos = c1.selectbox("Yakalanmak istenen (pozitif) sınıf", [AUTO, *values],
                           format_func=lambda v: v if v == AUTO else str(v),
                           help="İkili hedefte recall, precision ve eşik bu sınıfa göre hesaplanır.")
        labels_text = c2.text_input("Sınıf adları", placeholder="0=Geç kalmadı, 1=Geç kaldı")
        locale = c3.selectbox("Sayı biçimi", ["tr", "en"],
                              format_func=lambda v: "Türkçe (1.234 = bin)" if v == "tr"
                              else "İngilizce (1,234 = bin)")

        fn_cost = c1.number_input("Kaçırma maliyeti (FN)", min_value=0.0, value=1.0,
                                  help="Gerçekte pozitif olanı kaçırmanın iş maliyeti.")
        fp_cost = c2.number_input("Yanlış alarm maliyeti (FP)", min_value=0.0, value=1.0)
        metric = c3.selectbox("Model seçim metriği", ["f1", "roc_auc", "pr_auc", "accuracy"])

        models = st.multiselect("Aday modeller", list(AVAILABLE_MODELS),
                                default=["logistic", "random_forest", "hist_gb"])
        s1, s2, s3 = st.columns(3)
        test_size = s1.slider("Test oranı", 0.1, 0.4, 0.2, 0.05)
        cv_folds = s2.slider("CV kat sayısı", 3, 10, 5)
        search_iter = s3.slider("Arama denemesi (model başına)", 2, 50, 10)
        features_text = st.text_area("Kendi değişkenleriniz (her satır: ad = ifade)",
                                     placeholder="oran = x1 / x2\nlog_x = log1p(x1)")
        submitted = st.form_submit_button("Modeli eğit", type="primary")

    if not submitted:
        return None
    try:
        return PipelineConfig(
            target=target, drop_cols=tuple(drop_cols),
            positive_class=None if pos == AUTO else pos,
            target_labels=parse_labels(labels_text),
            time_col=None if time_col == NO_TIME else time_col,
            locale=locale, fn_cost=fn_cost, fp_cost=fp_cost, selection_metric=metric,
            models=tuple(models), test_size=test_size, cv_folds=cv_folds,
            search_iter=search_iter, custom_features=parse_features(features_text))
    except ValueError as exc:
        st.error(f"Ayarlar geçersiz: {exc}")
        return None


def render_results(res):
    st.header("3. Sonuçlar")

    with st.expander("Veri sağlık kontrolü", expanded=True):
        for f in res.findings:
            text = f"**{f.title}**: {f.detail} {f.advice}".strip()
            LEVEL_UI.get(f.level, st.info)(text)

    m = res.test_metrics
    if res.problem_type == "binary":
        c = st.columns(5)
        c[0].metric("En iyi model", res.best_model)
        c[1].metric("F1 (test)", fmt(m["f1"]))
        c[2].metric("Recall (test)", fmt(m["recall"]))
        c[3].metric("Precision (test)", fmt(m["precision"]))
        c[4].metric("Maliyet (test)", fmt(m["expected_cost"]))
    else:
        c = st.columns(3)
        c[0].metric("En iyi model", res.best_model)
        c[1].metric("Accuracy (test)", fmt(m["accuracy"]))
        c[2].metric("F1 macro (test)", fmt(m["f1_macro"]))

    cap = f"Eğitim: {res.n_train} satır · Test: {res.n_test} satır · Bölme: {res.split_info['method']}"
    if res.split_info["method"] == "zaman":
        cap += f" · Eğitim sonu: {res.split_info['train_end']} · Test başı: {res.split_info['test_start']}"
    st.caption(cap)

    st.subheader("Model karşılaştırması (yalnızca eğitim CV skoru)")
    st.dataframe(res.cv_table, hide_index=True)

    if res.problem_type == "binary":
        render_threshold(res)

    st.subheader("Karışıklık matrisi (test)")
    names = [res.display_name(c) for c in res.classes]
    fig = go.Figure(go.Heatmap(
        z=res.confusion, x=[f"Tahmin: {n}" for n in names], y=[f"Gerçek: {n}" for n in names],
        text=res.confusion, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)


def render_threshold(res):
    st.subheader("Maliyet ve eşik simülatörü")
    st.caption(
        f"Pozitif sınıf: **{res.display_name(res.positive_label)}**. Eşik, eğitim verisinin çapraz "
        "doğrulama tahminlerinden seçildi. Aşağıdaki maliyetleri değiştirmek yalnızca eşiği yeniden "
        "seçer, modeli yeniden eğitmez. Test sonuçları eğitimdeki eşikle hesaplandı.")
    c1, c2 = st.columns(2)
    fn = c1.number_input("Kaçırma maliyeti (FN) — simülatör", min_value=0.0,
                         value=float(res.config.fn_cost), key="sim_fn")
    fp = c2.number_input("Yanlış alarm maliyeti (FP) — simülatör", min_value=0.0,
                         value=float(res.config.fp_cost), key="sim_fp")

    choice = choose_threshold(res.oof_y, res.oof_proba, fn, fp)
    table = cost_curve(res.oof_y, res.oof_proba, fn, fp)
    k = st.columns(4)
    k[0].metric("Seçilen eşik", f"{choice.threshold:.2f}")
    k[1].metric("Kaçırılan (FN)", choice.false_negatives)
    k[2].metric("Yanlış alarm (FP)", choice.false_positives)
    k[3].metric("Toplam maliyet", f"{choice.expected_cost:g}")

    fig = go.Figure()
    fig.add_scatter(x=table["threshold"], y=table["cost"], mode="lines", name="Toplam maliyet")
    fig.add_vline(x=choice.threshold, line_dash="dash")
    fig.update_layout(xaxis_title="Eşik", yaxis_title="Maliyet (iş birimi)",
                      height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)


def render_predict(res, df: pd.DataFrame):
    st.header("4. Tek kayıt tahmini")
    cfg = res.config
    feats = [c for c in df.columns if c != cfg.target and c not in cfg.drop_cols]
    values = {}
    with st.form("predict_form"):
        cols = st.columns(3)
        for i, col in enumerate(feats):
            s, slot, key = df[col], cols[i % 3], f"in_{col}"
            if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > 2:
                default = float(s.median()) if s.notna().any() else 0.0
                values[col] = slot.number_input(col, value=default, key=key)
            else:
                uniq = list(pd.unique(s.dropna()))
                if 0 < len(uniq) <= 30:
                    values[col] = slot.selectbox(col, uniq, key=key, format_func=str)
                else:
                    values[col] = slot.text_input(col, value=str(uniq[0]) if uniq else "", key=key)
        go_btn = st.form_submit_button("Tahmin et", type="primary")
    if not go_btn:
        return

    row = pd.DataFrame([{k: (np.nan if isinstance(v, str) and v == "" else v)
                         for k, v in values.items()}])
    proba = res.pipeline.predict_proba(row)[0]
    if res.problem_type == "binary":
        p = float(proba[1])
        pos_name = res.display_name(res.positive_label)
        neg_name = res.display_name(res.classes[0])
        c1, c2 = st.columns(2)
        c1.metric("Tahmin", pos_name if p >= res.threshold.threshold else neg_name)
        c2.metric(f"{pos_name} olasılığı", f"%{p * 100:.1f}")
        st.caption(f"Karar eşiği: {res.threshold.threshold:.2f} (maliyet tabanlı)")
    else:
        idx = int(np.argmax(proba))
        st.metric("Tahmin", res.display_name(res.classes[idx]))
        st.dataframe(pd.DataFrame({"sınıf": [res.display_name(c) for c in res.classes],
                                   "olasılık": proba}), hide_index=True)


# ---------- ana akış ----------

def main():
    st.set_page_config(page_title="mlkit", layout="wide")
    st.title("mlkit")
    st.caption("Kod yazmadan: veri → hedef ve maliyet → model → eşik → tahmin.")

    with st.sidebar:
        st.header("1. Veri")
        use_sample = st.checkbox("Örnek veri kullan")
        upload = st.file_uploader("CSV veya Excel", type=["csv", "xlsx", "xls"])

    source = "sample" if use_sample else (f"{upload.name}:{upload.size}" if upload else None)
    if st.session_state.get("source") != source:  # veri değişince eski sonuç geçersiz
        st.session_state["source"] = source
        st.session_state.pop("result", None)
    if source is None:
        st.info("Soldan bir dosya yükleyin ya da örnek veriyi açın.")
        return

    try:
        df = make_sample_data() if use_sample else read_upload(upload.name, upload.getvalue())
    except Exception as exc:
        st.error(f"Dosya okunamadı: {exc}")
        return
    with st.expander(f"Veri önizleme ({df.shape[0]} satır × {df.shape[1]} kolon)"):
        st.dataframe(df.head(20))

    new_cfg = config_form(df)
    if new_cfg is not None:
        try:
            with st.spinner("Modeller karşılaştırılıyor..."):
                st.session_state["result"] = run(new_cfg, df)
        except ValueError as exc:
            st.session_state.pop("result", None)
            st.error(f"Eğitim başlatılamadı: {exc}")

    res = st.session_state.get("result")
    if res is not None:
        render_results(res)
        render_predict(res, df)


main()
