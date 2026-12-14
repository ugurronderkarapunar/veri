"""mlkit Streamlit arayüzü.  Çalıştırma (proje kökünden):  streamlit run app.py

Akış: veri → sözlük → ayarlar → eğit → sonuçlar ve güvenilirlik → ileri analizler → tahmin.
Her kullanıcının verisi ve sonuçları yalnızca kendi oturumunda tutulur.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mlkit import CustomFeature, PipelineConfig, run
from mlkit.advanced import backtest, class_weight_experiment, feature_stability, label_noise_test, nested_cv
from mlkit.auto import auto_plan
from mlkit.costs import choose_threshold, cost_curve
from mlkit.coverage import coverage_summary
from mlkit.evaluation import drift_table, local_effects, partial_dependence_table, subgroup_table
from mlkit.forecast import ForecastConfig, auto_forecast, run_forecast, run_forecast_by_group, walk_forward
from mlkit.gates import data_gate, forecast_gate
from mlkit.guide import GLOSSARY, WIZARD_STEPS, wizard_step
from mlkit.inputs import parse_matrix
from mlkit.lags import add_lags
from mlkit.leak import leak_candidates
from mlkit.loading import TableLoadError, is_excel, list_sheets, read_table
from mlkit.models import AVAILABLE_MODELS
from mlkit.persist import load_model, save_model
from mlkit.predict import predict_table
from mlkit.privacy import pii_findings
from mlkit.regression import (
    REG_MODELS,
    RegressionConfig,
    regression_subgroup_table,
    run_regression,
    target_transform_experiment,
)
from mlkit.report import experiment_record, model_card, to_excel_bytes, to_markdown
from mlkit.sample import make_sample_data
from mlkit.suggest import (
    RULE_EXPLANATIONS,
    baseline_verdict,
    decision_summary,
    next_steps,
    prep_suggestions,
    skill_verdict,
)

NO_TIME, NO_GROUP, AUTO = "(yok)", "(yok)", "(otomatik)"
CACHE_SIZE = 3
APP_VERSION = "2026-12-10-b"
UPLOAD_TYPES = ["csv", "xlsx", "xlsm", "xls"]
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CAL_LABELS = {"none": "Yok", "isotonic": "Isotonic (esnek)", "sigmoid": "Platt (sigmoid)"}
ENC_LABELS = {"onehot": "One-hot (en fazla 20 kategori)", "target": "Hedef kodlama (çok kategorili için)"}
OUT_LABELS = {"none": "Olduğu gibi", "winsorize": "Uçları kırp (%1-%99, train sınırına göre)"}
LEVEL_UI = {"KRİTİK": st.error, "UYARI": st.warning}


# ---------- ayrıştırma yardımcıları ----------

def _coerce(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_labels(text: str) -> tuple:
    pairs = []
    for part in text.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            if k.strip() and v.strip():
                pairs.append((_coerce(k.strip()), v.strip()))
    return tuple(pairs)


def parse_features(text: str) -> tuple:
    feats = []
    for line in text.splitlines():
        if "=" in line:
            name, expr = line.split("=", 1)
            if name.strip() and expr.strip():
                feats.append(CustomFeature(name.strip(), expr.strip()))
    return tuple(feats)


def parse_rules(text: str) -> tuple:
    return tuple(line.strip() for line in text.splitlines() if line.strip())


def fmt(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


# ---------- bölümler ----------

def column_notes(df: pd.DataFrame, source: str) -> dict:
    with st.expander("Veri sözlüğü (kolon açıklamaları, isteğe bağlı)"):
        base = pd.DataFrame({"kolon": [str(c) for c in df.columns],
                             "açıklama": [""] * len(df.columns)})
        edited = st.data_editor(base, hide_index=True, disabled=["kolon"], key=f"notes_{source}")
    return dict(zip(edited["kolon"], edited["açıklama"], strict=True))


def config_form(df: pd.DataFrame):
    st.header("2. Hedef ve ayarlar")
    with st.form("config_form"):
        st.caption("Temel ayarlar yeterlidir. Gelişmiş ayarlar varsayılan değerlerle çalışır.")
        c1, c2, c3 = st.columns(3)
        target = c1.selectbox("Tahmin edilecek kolon", list(df.columns),
                              index=len(df.columns) - 1,
                              help="Varsayılan: son kolon. Sürekli sayılar sınıflandırma için uygun değildir.")
        time_col = c2.selectbox("Zaman kolonu (varsa)", [NO_TIME, *df.columns])
        group = c3.selectbox("Grup kolonu (varsa)", [NO_GROUP, *df.columns],
                             help="Aynı kişi, ürün ya da cihaza ait satırlar. Bir grubun satırları ya hep eğitimde ya hep testte olur.")
        values = sorted(pd.unique(df[target].dropna()).tolist(), key=str)
        pos = c1.selectbox("Yakalanmak istenen (pozitif) sınıf", [AUTO, *values],
                           format_func=lambda v: v if v == AUTO else str(v))
        labels_text = c2.text_input("Sınıf adları", placeholder="0=Geç kalmadı, 1=Geç kaldı")
        locale = c3.selectbox("Sayı biçimi", ["tr", "en"],
                              format_func=lambda v: "Türkçe (1.234 = bin)" if v == "tr" else "İngilizce (1,234 = bin)")
        fn_cost = c1.number_input(
            "Kaçırma maliyeti (FN)", min_value=0.0, value=1.0,
            help="Gerçek olanı kaçırmanın bedeli (ör. kaçan müşteri başına kayıp TL). "
                 "1 ve 1 bırakılırsa iki hata eşit kabul edilir; gerçek iş maliyetini girmeniz önerilir.")
        fp_cost = c2.number_input(
            "Yanlış alarm maliyeti (FP)", min_value=0.0, value=1.0,
            help="Olmayanı var sanmanın bedeli (ör. gereksiz inceleme süresi). "
                 "Eşit değilse eşik, pahalı hataya göre kayar. Maliyet nasıl tahmin edilir: docs/VERI_BILIMI_REHBERI.md, Bölüm 0.")
        metric = c3.selectbox("Model seçim metriği", ["f1", "roc_auc", "pr_auc", "accuracy"])
        models = st.multiselect("Aday modeller", list(AVAILABLE_MODELS),
                                default=["logistic", "random_forest", "hist_gb"])
        test_size = st.slider("Test oranı", 0.1, 0.4, 0.2, 0.05)

        with st.expander("Gelişmiş ayarlar (isteğe bağlı)"):
            a1, a2, a3 = st.columns(3)
            drop_cols = a1.multiselect("Modele girmeyecek kolonlar", list(df.columns))
            cal = a2.selectbox("Olasılık kalibrasyonu", list(CAL_LABELS), format_func=CAL_LABELS.get,
                               help="Olasılıkları gerçeğe yaklaştırır. Maliyet eşiği olasılığa dayandığı için önemlidir.")
            enc = a3.selectbox("Kategorik kodlama", list(ENC_LABELS), format_func=ENC_LABELS.get)
            outlier = a1.selectbox("Aşırı değerler", list(OUT_LABELS), format_func=OUT_LABELS.get)
            cyc = a2.checkbox("Tarihlerde döngüsel özellikler (sin/cos)", value=False)
            fsel = a3.checkbox("Özellik seçimi kararlılık analizini aç", value=False,
                               help="Eğitimi değiştirmez. Açıkken 'İleri analizler' bölümünde özellik seçimi kararlılığı düğmesi çıkar.")
            cost_text = a1.text_input("Çok sınıflı maliyet matrisi", placeholder="0 1 5 | 1 0 2 | 4 1 0",
                                      help="Satır = gerçek sınıf, sütun = tahmin. Değerler boşlukla, satırlar '|' ile ayrılır. Sınıflar küçükten büyüğe sıralanır.")
            rules_text = st.text_area("Mantık kuralları (her satır bir kural)",
                                      placeholder="yas >= 0\nteslim >= siparis", height=80)
            features_text = st.text_area("Kendi değişkenleriniz (her satır: ad = ifade)",
                                         placeholder="oran = x1 / x2")
            s2, s3 = st.columns(2)
            cv_folds = s2.slider("CV kat sayısı", 3, 10, 5)
            search_iter = s3.slider("Arama denemesi (model başına)", 2, 50, 10)
        submitted = st.form_submit_button("Modeli eğit", type="primary")

    if not submitted:
        return None
    try:
        return PipelineConfig(
            target=target, drop_cols=tuple(drop_cols),
            positive_class=None if pos == AUTO else pos,
            target_labels=parse_labels(labels_text),
            time_col=None if time_col == NO_TIME else time_col,
            group_col=None if group == NO_GROUP else group,
            locale=locale, fn_cost=fn_cost, fp_cost=fp_cost, selection_metric=metric,
            cost_matrix=parse_matrix(cost_text), rules=parse_rules(rules_text),
            calibration=cal, categorical_encoding=enc, outlier=outlier, cyclic_dates=cyc,
            feature_selection=fsel,
            models=tuple(models), test_size=test_size, cv_folds=cv_folds,
            search_iter=search_iter, custom_features=parse_features(features_text))
    except (ValueError, TypeError) as exc:
        st.error(f"Ayarlar geçersiz: {exc}")
        return None


def train_and_store(cfg: PipelineConfig, df: pd.DataFrame):
    if len(df) > cfg.max_rows:
        st.info(f"Veri {len(df)} satır. Eğitim için {cfg.max_rows} satıra örnekleme uygulanacak.")
    fingerprint = int(pd.util.hash_pandas_object(df, index=True).sum())
    key = (repr(cfg), fingerprint)
    cache = st.session_state.setdefault("cache", {})
    if key in cache:
        st.session_state["result"] = cache[key]
        st.success("Aynı veri ve ayarlarla daha önce eğitildi, sonuç önbellekten yüklendi.")
        return
    try:
        with st.status("Modeller eğitiliyor...", expanded=True) as status:
            res = run(cfg, df, progress=status.write)
            status.update(label="Eğitim tamamlandı", state="complete")
    except ValueError as exc:
        st.session_state.pop("result", None)
        st.error(f"Eğitim başlatılamadı: {exc}")
        return
    if len(cache) >= CACHE_SIZE:
        cache.pop(next(iter(cache)))
    cache[key] = res
    st.session_state["result"] = res
    st.session_state.setdefault("history", []).append(experiment_record(res, fingerprint))


GATE_TITLES = {
    "tamam": "Veri kapısı açık: bu veriyle eğitime başlanabilir.",
    "dikkat": "Veri kapısı dikkatle açık: sonuçları yorumlarken dikkatli olun.",
    "kapalı": "Veri kapısı kapalı: bu veriyle güvenilir bir sonuç çıkmaz, eğitim yapılmayacak.",
}
GATE_ICON = {"tamam": "✅", "dikkat": "⚠️", "kapalı": "⛔"}


def render_gate(gate: dict) -> bool:
    """Veri kapısını gösterir. Kapalıysa False döner ve eğitim yapılmaz."""
    show = {"tamam": st.success, "dikkat": st.warning, "kapalı": st.error}[gate["durum"]]
    show(GATE_TITLES[gate["durum"]])
    with st.expander("Veri kapısı kontrolleri", expanded=gate["durum"] != "tamam"):
        for c in gate["kontroller"]:
            st.markdown(f"{GATE_ICON[c['durum']]} **{c['kontrol']}:** {c['açıklama']}")
    ok = gate["durum"] != "kapalı"
    st.session_state["gate_ok"] = ok
    return ok


def render_leak_gate(df: pd.DataFrame, target: str, key: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Sızıntı kapısı. Şüpheli kolonları gösterir, kullanıcı her biri için kararını verir.

    Dönen: (modelden çıkarılacaklar, bilerek dahil edilecekler). Varsayılan karar: çıkar.
    """
    cands = leak_candidates(df, target)
    if not cands:
        return (), ()
    st.warning("Sızıntı şüphesi: aşağıdaki kolonlar hedefi tek başına neredeyse kusursuz ayırıyor. "
               "Bu, kolonun tahmin anından sonra oluşmuş olabileceği anlamına gelir. Varsayılan karar: çıkar.")
    removed, kept = [], []
    for col, auc in cands:
        choice = st.radio(f"**{col}** (tek başına AUC {auc:.3f})",
                          ["Modelden çıkar (önerilen)", "Bilerek dahil et (tahmin anında biliniyor)"],
                          key=f"{key}_{col}", horizontal=True)
        (kept if choice.startswith("Bilerek") else removed).append(col)
    if kept:
        st.caption("Bilerek dahil edilen kolonlar, sonuçlar gerçekte olduğundan iyi görünebilir.")
    return tuple(removed), tuple(kept)


def render_skill(verdict: dict):
    show = {"iyi": st.success, "benzer": st.warning, "kotu": st.error}[verdict["level"]]
    show(f"**{verdict['title']}.** {verdict['body']}")


def render_next_steps(level: str):
    with st.expander("Şimdi ne yapmalıyım?", expanded=True):
        for s_ in next_steps(level):
            st.markdown(f"- {s_}")


def render_verdict(res):
    """İlk kapı: model basit kurallardan iyi mi? Teknik olmayan kullanıcı için en önemli karar cümlesi."""
    if res.problem_type != "binary" or res.baseline is None:
        return
    v = baseline_verdict(res.baseline)
    show = {"iyi": st.success, "benzer": st.warning, "kotu": st.error}[v["level"]]
    show(f"**{v['title']}.** {v['body']}")
    render_next_steps(v["level"])
    with st.expander("Bu karşılaştırma nasıl yapıldı? (3 basit yöntem)"):
        st.markdown("Her yöntem aynı test verisinde, aynı maliyet kuralıyla denendi:")
        for _, row in res.baseline.iterrows():
            st.markdown(f"- **{row['yöntem']}**: {RULE_EXPLANATIONS.get(row['yöntem'], '')} "
                        f"Kaçırılan: {int(row['kaçırılan'])}, yanlış alarm: {int(row['yanlış alarm'])}, "
                        f"toplam maliyet: {row['toplam maliyet']:.1f}.")
        st.caption("Toplam maliyet = kaçırılan × kaçırma maliyeti + yanlış alarm × yanlış alarm maliyeti. "
                   "Düşük maliyet daha iyidir.")


def render_results(res, notes: dict):
    st.header("3. Sonuçlar")
    render_verdict(res)
    lines = decision_summary(res)
    if lines:
        with st.container(border=True):
            st.subheader("Karar özeti")
            for line in lines:
                st.markdown(f"- {line}")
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

    d1, d2, d3 = st.columns(3)
    d1.download_button("Markdown raporu", to_markdown(res, notes),
                       file_name="mlkit_rapor.md", mime="text/markdown")
    d2.download_button("Excel raporu", to_excel_bytes(res),
                       file_name="mlkit_rapor.xlsx", mime=XLSX_MIME)
    d3.download_button("Model kartı", model_card(res),
                       file_name="model_karti.md", mime="text/markdown")

    st.subheader("Model karşılaştırması (yalnızca eğitim CV skoru)")
    st.dataframe(res.cv_table, hide_index=True)
    if res.problem_type == "binary":
        render_threshold(res)
        if res.capacity is not None:
            st.subheader("Kapasiteye göre performans (test)")
            st.caption("En riskli X% satır incelenirse, gerçek pozitiflerin ne kadarı yakalanır? "
                       "Kapasite sınırlıysa eşikten çok bu tablo karar verir.")
            st.dataframe(res.capacity, hide_index=True)
        if getattr(res, "brier_raw", None) is not None:
            st.info(f"Kalibrasyon etkisi (Brier, düşük = iyi): kalibrasyon öncesi {res.brier_raw:.4f}, "
                    f"sonrası {res.brier:.4f}.")
    render_reliability(res)

    st.subheader("Karışıklık matrisi (test)")
    names = [res.display_name(c) for c in res.classes]
    fig = go.Figure(go.Heatmap(
        z=res.confusion, x=[f"Tahmin: {n}" for n in names], y=[f"Gerçek: {n}" for n in names],
        text=res.confusion, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)

    with st.expander("Deney geçmişi (bu oturumda)"):
        hist = st.session_state.get("history", [])
        if hist:
            st.dataframe(pd.DataFrame(hist).drop(columns=["ayarlar"]), hide_index=True)
            st.download_button("Deney kaydını indir (JSON)", json.dumps(hist, ensure_ascii=False, indent=2),
                               file_name="deney_kaydi.json", mime="application/json")
    st.download_button("Eğitilmiş modeli indir (.joblib)", save_model(res),
                       file_name="mlkit_model.joblib", mime="application/octet-stream",
                       help="Sonradan tahmin için kullanılabilir. Yalnızca kendi dosyalarınızı yükleyin.")


def render_threshold(res):
    st.subheader("Maliyet ve eşik simülatörü")
    st.caption(
        f"Pozitif sınıf: **{res.display_name(res.positive_label)}**. Eşik, eğitim verisinin çapraz "
        "doğrulama tahminlerinden seçildi. Maliyetleri değiştirmek yalnızca eşiği yeniden seçer, "
        "modeli yeniden eğitmez. Test sonuçları eğitimdeki eşikle hesaplandı.")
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


def render_reliability(res):
    st.subheader("Güvenilirlik")
    if res.problem_type == "binary":
        st.caption("Dar aralık = kararlı sonuç. Model, basit referanslardan düşük maliyetli olmalı.")
        st.markdown("**Belirsizlik aralıkları (%95)**")
        st.dataframe(res.ci_table, hide_index=True)
        st.markdown("**Basit referanslarla maliyet karşılaştırması**")
        st.dataframe(res.baseline.round(2), hide_index=True)
        c1, c2 = st.columns(2)
        c1.metric("Brier skoru (düşük = iyi)", f"{res.brier:.3f}")
        fig = go.Figure()
        fig.add_scatter(x=res.calibration["tahmin ortalaması"], y=res.calibration["gerçek oran"],
                        mode="lines+markers", name="Model")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Mükemmel", line=dict(dash="dash"))
        fig.update_layout(xaxis_title="Tahmin edilen olasılık", yaxis_title="Gerçekte görülen oran",
                          height=320, margin=dict(l=10, r=10, t=10, b=10))
        c2.plotly_chart(fig)
    st.markdown("**Değişken önemi (test üzerinde, ilk 15)**")
    top = res.importance.head(15)
    fig = go.Figure(go.Bar(x=top["önem"], y=top["kolon"], orientation="h",
                           error_x=dict(array=top["değişkenlik"])))
    fig.update_layout(yaxis=dict(autorange="reversed"), height=380,
                      margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Skor düşüşü")
    st.plotly_chart(fig)
    if res.suspects is not None and len(res.suspects):
        with st.expander(f"Şüpheli etiketler ({len(res.suspects)} satır, insan incelemesi)"):
            st.caption("Model çapraz doğrulamada bu satırların etiketine güçlü biçimde karşı çıktı. "
                       "Etiket yanlış olabilir; otomatik değiştirilmez.")
            st.dataframe(res.suspects, hide_index=True)


def render_advanced(res, df: pd.DataFrame):
    st.header("4. İleri analizler")
    tabs = st.tabs(["Alt gruplar", "Tek kayıt açıklaması", "Kısmi bağımlılık", "Kayma (yeni veri)", "Doğrulama (ağır)"])

    with tabs[0]:
        if res.problem_type != "binary":
            st.info("Alt grup analizi ikili hedef için.")
        else:
            cats = [c for c in res.test_X.columns if not pd.api.types.is_numeric_dtype(res.test_X[c])]
            if not cats:
                st.info("Kategorik kolon yok.")
            else:
                col = st.selectbox("Gruplama kolonu", cats, key="sg_col")
                sg = subgroup_table(res.test_X, res.test_y, res.test_proba[:, 1],
                                    res.threshold.threshold, col)
                st.dataframe(sg, hide_index=True)

    with tabs[1]:
        n = len(res.test_X)
        idx = st.number_input("Test satırı numarası", min_value=0, max_value=max(n - 1, 0), value=0, step=1)
        row = res.test_X.iloc[[int(idx)]]
        st.write("Kayıt:")
        st.dataframe(row.T.rename(columns={row.index[0]: "değer"}))
        eff = local_effects(res.pipeline, row[res.feature_columns], res.reference)
        st.dataframe(eff, hide_index=True)
        st.caption("Pozitif etki = bu değer riski yukarı itiyor. Yaklaşım: her kolon tipik değerle değiştirilip "
                   "olasılık farkına bakılır. Tam SHAP değildir.")

    with tabs[2]:
        nums = [c for c in res.test_X.columns if pd.api.types.is_numeric_dtype(res.test_X[c])]
        if not nums:
            st.info("Sayısal kolon yok.")
        else:
            col = st.selectbox("Sayısal değişken", nums, key="pdp_col")
            pdp = partial_dependence_table(res.pipeline, res.test_X, col)
            fig = go.Figure(go.Scatter(x=pdp[col], y=pdp["ortalama olasılık"], mode="lines+markers"))
            fig.update_layout(xaxis_title=col, yaxis_title="Ortalama olasılık", height=320,
                              margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig)

    with tabs[3]:
        st.caption("Eğitim verisi ile yeni verinin dağılımı karşılaştırılır (batch tahmin sonrası burada da görünür).")
        new = st.session_state.get("batch_df")
        if new is None:
            st.info("Önce 5. bölümde toplu tahmin için bir dosya yükleyin.")
        else:
            st.dataframe(drift_table(res.reference, new[[c for c in res.reference.columns if c in new.columns]]),
                         hide_index=True)

    with tabs[4]:
        st.caption("Bu analizler birkaç kez eğitim yapar, dakikalar sürebilir.")
        if res.problem_type == "binary" and st.button("Etiket gürültüsü testi"):
            with st.spinner("Eğitim etiketleri bilerek bozuluyor ve yeniden ölçülüyor..."):
                try:
                    st.dataframe(label_noise_test(res.config, df), hide_index=True)
                    st.caption("Test etiketleri temiz tutulur. Bozuk eğitim etiketi arttıkça F1 düşmeli; "
                               "düşüş çok yavaşsa model etiket hatalarına dayanıklıdır.")
                except ValueError as exc:
                    st.error(str(exc))
        if res.problem_type == "binary" and st.button("Sınıf ağırlığı deneyi (açık / kapalı)"):
            with st.spinner("İki ayar da eğitiliyor..."):
                st.dataframe(class_weight_experiment(res.config, df), hide_index=True)
        if res.config.feature_selection and st.button("Özellik seçimi kararlılığı"):
            with st.spinner("Farklı bölmelerde seçim tekrarlanıyor..."):
                try:
                    tbl, jac = feature_stability(res.config, df)
                    st.write(f"Ortalama Jaccard benzerliği: {jac:.2f} (1 = her seferinde aynı kolonlar)")
                    st.dataframe(tbl)
                except ValueError as exc:
                    st.error(str(exc))
        if res.config.time_col and st.button("Zaman geri testi çalıştır"):
            with st.spinner("Geri test çalışıyor..."):
                try:
                    st.dataframe(backtest(res.config, df), hide_index=True)
                except ValueError as exc:
                    st.error(str(exc))
        if res.problem_type == "binary" and not res.config.time_col and not res.config.group_col:
            if st.button("İç içe CV çalıştır"):
                with st.spinner("İç içe CV çalışıyor..."):
                    try:
                        nt = nested_cv(res.config, df)
                        st.dataframe(nt, hide_index=True)
                        st.write(f"Ortalama F1: {nt['F1'].mean():.3f} ± {nt['F1'].std():.3f}")
                    except ValueError as exc:
                        st.error(str(exc))


def feature_inputs(df: pd.DataFrame, feats: list[str], prefix: str, clip: bool = False) -> dict:
    """Her özellik için girdi: sayısallar kaydırıcı (eğitim verisinin aralığında), metinler seçim kutusu."""
    values: dict = {}
    cols = st.columns(3)
    for i, col in enumerate(feats):
        s_, slot, key = df[col], cols[i % 3], f"{prefix}{col}"
        if pd.api.types.is_numeric_dtype(s_) and s_.nunique(dropna=True) > 2:
            ser = pd.to_numeric(s_, errors="coerce").dropna()
            if ser.empty:
                values[col] = slot.number_input(col, value=0.0, key=key)
                continue
            lo, hi = (float(ser.quantile(0.01)), float(ser.quantile(0.99))) if clip else (float(ser.min()), float(ser.max()))
            med = float(np.clip(ser.median(), lo, hi))
            is_int = pd.api.types.is_integer_dtype(s_) or bool(np.all(np.mod(ser, 1) == 0))
            if hi <= lo:
                values[col] = slot.number_input(col, value=med, key=key)
            elif is_int:
                values[col] = slot.slider(col, int(np.floor(lo)), int(np.ceil(hi)), int(round(med)), step=1, key=key)
            else:
                values[col] = slot.slider(col, lo, hi, med, step=(hi - lo) / 200, key=key)
        else:
            uniq = list(pd.unique(s_.dropna()))
            if 0 < len(uniq) <= 30:
                values[col] = slot.selectbox(col, uniq, key=key, format_func=str)
            else:
                values[col] = slot.text_input(col, value=str(uniq[0]) if uniq else "", key=key)
    return {k: (np.nan if isinstance(v, str) and v == "" else v) for k, v in values.items()}


def _drivers_chart(importance: pd.DataFrame | None):
    if importance is None or importance.empty:
        return
    top = importance.head(8)
    st.markdown("**Genel olarak en etkili değişkenler (test üzerinde)**")
    fig = go.Figure(go.Bar(x=top["önem"], y=top["kolon"], orientation="h", marker_color="#7c3aed"))
    fig.update_layout(yaxis=dict(autorange="reversed"), height=300, template="plotly_white",
                      margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Skor düşüşü")
    st.plotly_chart(fig, use_container_width=True)


def render_predict(res, df: pd.DataFrame):
    """Tahmin paneli (sınıflandırma): değerleri kaydırın, tahmin ve olasılıklar anında güncellenir."""
    st.header("5. Tahmin paneli")
    st.caption("Değerleri kaydırıcılarla girin. Aralıklar eğitim verisine göre belirlendi; tahmin anında güncellenir.")
    cfg = res.config
    feats = [c for c in res.feature_columns if c not in cfg.drop_cols]
    with st.expander("Girdiler", expanded=True):
        values = feature_inputs(df, feats, "in_", clip=getattr(cfg, "outlier", "none") == "winsorize")
    row = pd.DataFrame([values])
    proba = res.pipeline.predict_proba(row)[0]
    if res.problem_type == "binary":
        p = float(proba[1])
        pos_name = res.display_name(res.positive_label)
        neg_name = res.display_name(res.classes[0])
        thr = float(res.threshold.threshold)
        k1, k2 = st.columns([1, 1])
        k1.metric("Tahmin", pos_name if p >= thr else neg_name)
        k1.caption(f"Karar eşiği: {thr:.2f} (maliyet tabanlı)")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=p * 100,
                                     number={"suffix": "%"}, title={"text": f"{pos_name} olasılığı"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#2563eb"},
                                            "threshold": {"line": {"color": "#dc2626", "width": 4}, "value": thr * 100}}))
        fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10), template="plotly_white")
        k2.plotly_chart(fig, use_container_width=True)
    else:
        idx = int(np.argmax(proba))
        st.metric("Tahmin", res.display_name(res.classes[idx]))
        names = [res.display_name(c) for c in res.classes]
        fig = go.Figure(go.Bar(x=proba * 100, y=names, orientation="h", marker_color="#2563eb"))
        fig.update_layout(height=260, template="plotly_white", xaxis_title="Olasılık (%)",
                          margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)
    _drivers_chart(res.importance)


def render_reg_dashboard(rres, df: pd.DataFrame):
    """Tahmin paneli (regresyon): tahmin, test verisindeki dağılım içindeki yeri ve tipik hata."""
    st.subheader("Tahmin paneli")
    st.caption("Değerleri kaydırıcılarla girin. Sonuç, test verisindeki gerçek değerlerin dağılımı içinde gösterilir.")
    cfg = rres.config
    feats = [c for c in rres.feature_columns if c not in cfg.drop_cols]
    with st.expander("Girdiler", expanded=True):
        values = feature_inputs(df, feats, "rin_", clip=getattr(cfg, "outlier", "none") == "winsorize")
    raw = float(np.asarray(rres.pipeline.predict(pd.DataFrame([values])))[0])
    if cfg.log_target:
        raw = float(np.expm1(raw))
    pred = raw + rres.offset
    ref = np.asarray(rres.test_pred["gerçek"], dtype=float)
    pct = float(np.mean(ref < pred) * 100) if ref.size else float("nan")
    c1, c2, c3 = st.columns(3)
    c1.metric("Tahmin", f"{pred:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
    c2.metric("Test verisinde yeri", f"%{pct:.0f}", help="Gerçek değerlerin yüzde kaçı bu tahminin altında.")
    c3.metric("Tipik hata (MAE)", f"{rres.test_metrics['MAE']:,.2f}")
    fig = go.Figure(go.Histogram(x=ref, nbinsx=30, marker_color="#c4b5fd", name="Gerçek değerler"))
    fig.add_vline(x=pred, line_color="#7c3aed", line_width=3)
    fig.update_layout(height=260, template="plotly_white", margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title=cfg.target, yaxis_title="Adet", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    _drivers_chart(rres.importance)


def render_batch(res):
    st.header("6. Toplu tahmin")
    st.caption("Eğitimdeki kolonları içeren yeni bir dosya yükleyin. Hedef kolon olmak zorunda değil.")
    up = st.file_uploader("Tahmin edilecek veri", type=UPLOAD_TYPES, key="batch_upload")
    if up is None:
        return
    try:
        new_df = read_table(up.name, up.getvalue())
    except TableLoadError as exc:
        st.error(str(exc))
        return
    cfg = res.config
    missing = [c for c in res.feature_columns if c not in new_df.columns and c not in cfg.drop_cols]
    if missing:
        st.error(f"Dosyada eksik kolonlar var: {', '.join(missing)}")
        return
    st.session_state["batch_df"] = new_df
    st.write(f"{len(new_df)} satır okundu.")
    if st.button("Tahminleri hesapla", type="primary"):
        try:
            out = predict_table(res, new_df)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.dataframe(out.head(50))
        st.download_button("Tahminleri CSV olarak indir",
                           out.to_csv(index=False).encode("utf-8-sig"),
                           file_name="tahminler.csv", mime="text/csv")


# ---------- ana akış ----------

def render_regression(df: pd.DataFrame):
    st.header("Regresyon (sayısal hedef)")
    st.caption("Hedef bir sayı (ör. teslimat süresi). Ölçümler: MAE (ortalama hata), RMSE, R² (açıklanan değişim). "
               "Model, 'hep medyan tahmin et' referansını geçmeli.")
    numeric = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9]
    with st.form("reg_form"):
        c1, c2 = st.columns(2)
        target = c1.selectbox("Sayısal hedef", numeric or list(df.columns))
        drop = c2.multiselect("Modele girmeyecek kolonlar", list(df.columns))
        models = st.multiselect("Modeller", list(REG_MODELS), default=list(REG_MODELS))
        test_size = c1.slider("Test oranı", 0.1, 0.4, 0.2, 0.05, key="reg_ts")
        cv_folds = c2.slider("CV kat sayısı", 3, 10, 5, key="reg_cv")
        uc = c1.number_input("Eksik tahmin maliyeti (gerçek > tahmin)", min_value=0.0, value=1.0, key="reg_uc",
                             help="Örn. stok tükenmesi, geç teslimat. Yüksekse model biraz fazla tahmin eder.")
        oc = c2.number_input("Fazla tahmin maliyeti (tahmin > gerçek)", min_value=0.0, value=1.0, key="reg_oc")
        go_btn = st.form_submit_button("Regresyonu eğit", type="primary")
    if go_btn:
        st.session_state["pending_reg"] = dict(target=target, drop=tuple(drop), models=tuple(models),
                                               test_size=test_size, cv_folds=cv_folds, uc=uc, oc=oc)
    pend = st.session_state.get("pending_reg")
    if pend is None or not render_gate(data_gate(df, pend["target"])):
        return
    removed, _kept = render_leak_gate(df, pend["target"], key="reg_leak")
    if not st.button("Onayla ve eğit", type="primary", key="reg_train"):
        return
    try:
        cfg = RegressionConfig(target=pend["target"], drop_cols=tuple(pend["drop"]) + removed,
                               models=pend["models"], test_size=pend["test_size"], cv_folds=pend["cv_folds"],
                               under_cost=pend["uc"], over_cost=pend["oc"])
        with st.status("Modeller eğitiliyor...", expanded=True) as status:
            res = run_regression(cfg, df, progress=status.write)
            status.update(label="Eğitim tamamlandı", state="complete")
    except ValueError as exc:
        st.error(f"Regresyon başlatılamadı: {exc}")
        return
    render_skill(skill_verdict(res.improvement, "basit referans (medyan tahmini)"))
    render_next_steps("iyi" if res.improvement >= 0.10 else "benzer" if res.improvement >= 0 else "kotu")
    m = res.test_metrics
    c = st.columns(5)
    c[0].metric("En iyi model", res.best_model)
    c[1].metric("MAE (test)", fmt(m["MAE"]))
    c[2].metric("RMSE (test)", fmt(m["RMSE"]))
    c[3].metric("R² (test)", fmt(m["R²"]))
    c[4].metric("Basit referansa göre iyileşme", f"%{res.improvement * 100:.1f}")
    st.info(f"Karar payı: tahminlere {res.offset:+.3f} eklendi. Asimetrik maliyet (test): karar payı öncesi {res.cost_plain:.3f}, sonrası {res.cost_adjusted:.3f}. "
            f"Maliyet oranları eksik={res.config.under_cost}, fazla={res.config.over_cost}.")
    st.caption(f"Basit referans (medyan tahmini) MAE: {res.baseline_mae:.3f}. "
               "İyileşme negatifse model basit referanstan kötü demektir.")
    st.subheader("Model karşılaştırması (CV MAE, düşük = iyi)")
    st.dataframe(res.cv_table, hide_index=True)
    st.subheader("Gerçek ve tahmin")
    lo = float(res.test_pred[["gerçek", "tahmin"]].min().min())
    hi = float(res.test_pred[["gerçek", "tahmin"]].max().max())
    fig = go.Figure(go.Scatter(x=res.test_pred["gerçek"], y=res.test_pred["tahmin"], mode="markers"))
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Mükemmel", line=dict(dash="dash"))
    fig.update_layout(xaxis_title="Gerçek", yaxis_title="Tahmin", height=380,
                      margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    st.subheader("Değişken önemi (test üzerinde)")
    top = res.importance.head(15)
    fig = go.Figure(go.Bar(x=top["önem"], y=top["kolon"], orientation="h",
                           error_x=dict(array=top["değişkenlik"])))
    fig.update_layout(yaxis=dict(autorange="reversed"), height=380, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
    cats = [c for c in res.test_X.columns if not pd.api.types.is_numeric_dtype(res.test_X[c])]
    st.subheader("Alt grup analizi")
    if cats:
        col = st.selectbox("Gruplama kolonu", cats, key="reg_sg")
        st.dataframe(regression_subgroup_table(res.test_X, res.test_pred["gerçek"],
                                               res.test_pred["tahmin"], col), hide_index=True)
    else:
        st.info("Kategorik kolon yok.")
    if st.button("Hedef dönüşümü deneyi (ham / log)"):
        with st.spinner("İki hedef ölçeği de eğitiliyor..."):
            try:
                st.dataframe(target_transform_experiment(cfg, df), hide_index=True)
                st.caption("Çarpık hedeflerde log dönüşümü büyük değerlerdeki hataları azaltabilir. "
                           "Sınıf ağırlığı regresyonda yoktur; bunun karşılığı budur.")
            except ValueError as exc:
                st.error(str(exc))
    render_reg_dashboard(res, df)


def render_forecast(df: pd.DataFrame):
    st.header("Zaman serisi tahmini")
    st.caption("Özellikler yalnızca geçmişten gelir; test, zaman sırasına göre son kısımdır. "
               "Model 'son değeri tekrarla' referansını geçmeli. Tahmin aralığı, test hatalarının %90'ını kapsar.")
    cols = list(df.columns)
    with st.form("fc_form"):
        c1, c2, c3 = st.columns(3)
        tcol = c1.selectbox("Zaman kolonu", cols)
        vcol = c2.selectbox("Tahmin edilecek değer", [c for c in cols if c != tcol])
        gcol = c3.selectbox("Seri kolonu (birden çok seri, isteğe bağlı)", [None, *[c for c in cols if c not in (tcol, vcol)]],
                            format_func=lambda c: "(yok)" if c is None else c)
        auto = st.checkbox("Otomatik ayarla (önerilen)", value=True, key="fc_auto",
                           help="Mevsimsellik, gecikmeler ve ufuk sistem tarafından seçilir ve gerekçeleriyle gösterilir.")
        with st.expander("Elle ayarlar (otomatik kapalıyken kullanılır)"):
            e1, e2, e3 = st.columns(3)
            horizon = e1.number_input("Tahmin ufku (adım)", min_value=1, value=1, step=1)
            lags_txt = e2.text_input("Gecikmeler (adım, virgülle)", value="1,2,3,7")
            wins_txt = e3.text_input("Kayan ortalama pencereleri (virgülle)", value="7")
            season_txt = e1.text_input("Mevsim uzunluğu (boş = yok)", value="7")
            uc = e2.number_input("Eksik tahmin maliyeti (ör. stok tükenmesi)", min_value=0.0, value=1.0, key="fc_uc")
            oc = e3.number_input("Fazla tahmin maliyeti (ör. fazla stok)", min_value=0.0, value=1.0, key="fc_oc")
            models = st.multiselect("Modeller", list(REG_MODELS), default=list(REG_MODELS), key="fc_models")
        go_btn = st.form_submit_button("Zaman serisini eğit", type="primary")
    if not go_btn:
        return
    if not render_gate(forecast_gate(df, tcol, vcol)):
        return
    try:
        if auto:
            cfg, decisions = auto_forecast(df, tcol, vcol, under_cost=uc, over_cost=oc, models=tuple(models))
            with st.expander("Sistemin verdiği kararlar", expanded=True):
                for topic, text in decisions:
                    st.markdown(f"**{topic.capitalize()}:** {text}")
        else:
            cfg = ForecastConfig(
                time_col=tcol, value_col=vcol, horizon=int(horizon),
                lags=tuple(int(x) for x in lags_txt.split(",") if x.strip()),
                windows=tuple(int(x) for x in wins_txt.split(",") if x.strip()),
                seasonal_period=int(season_txt) if season_txt.strip() else None,
                models=tuple(models), under_cost=uc, over_cost=oc)
        if gcol:
            with st.status("Seriler tek tek eğitiliyor...", expanded=True) as status:
                table = run_forecast_by_group(cfg, df, gcol)
                status.update(label="Seriler tamamlandı", state="complete")
            st.subheader("Seri bazında sonuçlar")
            st.caption("Her seri ayrı eğitilir. Gözlemi az olan seriler atlanır ve nedeni yazılır.")
            st.dataframe(table, hide_index=True, use_container_width=True)
            return
        with st.status("Model eğitiliyor...", expanded=True) as status:
            res = run_forecast(cfg, df, progress=status.write)
            status.update(label="Eğitim tamamlandı", state="complete")
    except ValueError as exc:
        st.error(f"Zaman serisi başlatılamadı: {exc}")
        return
    tab_ozet, tab_model, tab_kararlilik = st.tabs(["Özet", "Model", "Kararlılık"])
    with tab_ozet:
        render_skill(skill_verdict(res.improvement_vs_naive, "son değeri tekrarlama"))
        render_next_steps("iyi" if res.improvement_vs_naive >= 0.10 else "benzer" if res.improvement_vs_naive >= 0 else "kotu")
        m = res.metrics
        c = st.columns(5)
        c[0].metric("En iyi model", res.best_model)
        c[1].metric("MAE (test)", fmt(m["MAE"]))
        c[2].metric("Naif MAE", fmt(res.naive_mae))
        c[3].metric("Naife göre iyileşme", f"%{res.improvement_vs_naive * 100:.1f}")
        c[4].metric("Sonraki değer tahmini", fmt(res.next_value), help=f"Zaman: {res.next_time}")
        if res.interval:
            st.info(f"Sonraki değer için aralık (%90): {fmt(res.interval[0])} ile {fmt(res.interval[1])} arası. "
                    f"Aralık test hatalarından hesaplandı.")
        st.caption(f"Karar payı: tahminlere {res.offset:+.3f} eklendi. Asimetrik maliyet (test): karar payı öncesi "
                   f"{res.cost_plain:.3f}, sonrası {res.cost_adjusted:.3f}.")
        p = res.predictions
        fig = go.Figure()
        fig.add_scatter(x=p["zaman"], y=p["gerçek"], mode="lines", name="Gerçek")
        fig.add_scatter(x=p["zaman"], y=p["tahmin"], mode="lines", name="Model")
        fig.add_scatter(x=p["zaman"], y=p["naif tahmin"], mode="lines", name="Naif", line=dict(dash="dot"))
        if res.interval:
            fig.add_scatter(x=[res.next_time], y=[res.next_value], mode="markers", name="Sonraki değer",
                            marker=dict(size=12, color="#7c3aed"),
                            error_y=dict(type="data", symmetric=False, array=[res.interval[1] - res.next_value],
                                         arrayminus=[res.next_value - res.interval[0]]))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), template="plotly_white",
                          legend=dict(orientation="h", y=1.08, x=0), hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with tab_model:
        if res.seasonal_mae is not None:
            st.caption(f"Mevsimsel naif MAE: {res.seasonal_mae:.3f}. Model bunun da üstünde olmalı.")
        st.subheader("Model karşılaştırması (CV MAE)")
        st.dataframe(res.cv_table, hide_index=True, use_container_width=True)
    with tab_kararlilik:
        st.caption("Zamanla kayan sınama: her katta o güne kadarki veriyle eğitim, sonraki blokta sınama.")
        st.dataframe(walk_forward(cfg, df), hide_index=True, use_container_width=True)


AUTO = "Otomatik (önerilen)"


def render_auto(df: pd.DataFrame, task: str):
    """Otomatik mod: kullanıcı hedefi ve serbest bıraktığı noktaları seçer, gerisini sistem yapar."""
    st.header("2. Otomatik eğitim")
    st.caption("Ne tahmin etmek istediğinizi seçin. Veri hazırlığı, bölme, model seçimi ve eşik sistem tarafından yapılır. "
               "Verdiği her kararı aşağıda göreceksiniz.")
    with st.form("auto_form"):
        c1, c2 = st.columns(2)
        target = c1.selectbox("Ne tahmin edilsin? (hedef kolon)", list(df.columns), index=len(df.columns) - 1)
        budget = c2.selectbox("Çalışma süresi", ["hızlı", "standart", "kapsamlı"], index=1,
                              help="Hızlı: birkaç model, kısa arama. Kapsamlı: tüm modeller, daha uzun süre.")
        fn_cost = fp_cost = capacity = None
        goal = st.radio("Karar kuralı (isteğe bağlı)", ["Girmeyeceğim (eşit maliyet)", "Hata maliyetleriyle",
                                                     "Kapasiteyle (sınıflandırma)"], horizontal=True,
                        help="Hata maliyetleri: sınıflandırmada FN/FP, sayısal tahminde eksik/fazla tahmin maliyeti.")
        if goal == "Hata maliyetleriyle":
            g1, g2 = st.columns(2)
            fn_cost = g1.number_input("Kaçırma / eksik tahmin maliyeti", min_value=0.0, value=1.0)
            fp_cost = g2.number_input("Yanlış alarm / fazla tahmin maliyeti", min_value=0.0, value=1.0)
        elif goal == "Kapasiteyle (sınıflandırma)":
            capacity = st.slider("İncelenebilecek satır oranı (%)", 1, 50, 10) / 100
        exclude = st.multiselect("Modele girmesin (isteğe bağlı)", [c for c in df.columns if c != target])
        submitted = st.form_submit_button("Otomatik eğit", type="primary")
    if not submitted:
        return
    if not render_gate(data_gate(df, target)):
        return
    removed, kept = render_leak_gate(df, target, key="auto_leak")
    try:
        plan = auto_plan(df, target, fn_cost=fn_cost, fp_cost=fp_cost, capacity=capacity,
                         budget=budget, exclude=tuple(exclude) + removed, keep_leaks=kept)
    except ValueError as exc:
        st.error(str(exc))
        return
    with st.expander("Sistemin verdiği kararlar", expanded=True):
        for topic, text in plan.decisions:
            st.markdown(f"**{topic.capitalize()}:** {text}")
        if plan.dropped:
            st.markdown("**Modelden çıkarılan kolonlar:**")
            st.dataframe(pd.DataFrame({"kolon": list(plan.dropped), "neden": list(plan.dropped.values())}),
                         hide_index=True)
    if plan.task == "regression":
        with st.status("Regresyon modeli eğitiliyor...", expanded=True) as status:
            rres = run_regression(plan.config, df, progress=status.write)
            status.update(label="Eğitim tamamlandı", state="complete")
        render_skill(skill_verdict(rres.improvement, "basit referans (medyan tahmini)"))
        render_next_steps("iyi" if rres.improvement >= 0.10 else "benzer" if rres.improvement >= 0 else "kotu")
        st.subheader("Sonuç (test)")
        st.dataframe(pd.Series(rres.test_metrics, name="değer").to_frame(), use_container_width=True)
        st.dataframe(rres.cv_table, hide_index=True)
        render_reg_dashboard(rres, df)
        return
    with st.status("Otomatik eğitim çalışıyor...", expanded=True) as status:
        res = run(plan.config, df, progress=status.write)
        status.update(label="Eğitim tamamlandı", state="complete")
    st.session_state["result"] = res
    st.session_state.setdefault("history", []).append(experiment_record(res, 0))


def render_saved_model():
    """Eğitim yapmadan, daha önce indirilmiş bir modelle yeni veri üzerinde tahmin."""
    with st.expander("Kayıtlı modelle tahmin (eğitim gerekmez)"):
        st.caption("Daha önce 'Eğitilmiş modeli indir' ile kaydettiğiniz .joblib dosyasını ve tahmin edilecek veriyi yükleyin.")
        m_file = st.file_uploader("Model dosyası (.joblib)", type=["joblib"], key="saved_model")
        d_file = st.file_uploader("Tahmin edilecek veri", type=UPLOAD_TYPES, key="saved_data")
        if m_file is None or d_file is None:
            return
        st.warning("Yalnızca kendi ürettiğiniz model dosyalarını yükleyin. .joblib dosyaları kod içerebilir.")
        try:
            res, warns = load_model(m_file.getvalue())
        except Exception as exc:  # joblib/pickle hataları çeşitlidir; kullanıcıya tek mesaj gösterilir
            st.error(f"Model dosyası okunamadı: {exc}")
            return
        for w in warns:
            st.info(w)
        try:
            X = read_table(d_file.name, d_file.getvalue())
            out = predict_table(res, X)
        except (TableLoadError, ValueError) as exc:
            st.error(str(exc))
            return
        st.success(f"{len(out)} satır için tahmin üretildi. Hedef: {res.config.target}.")
        st.dataframe(out.head(50))
        st.download_button("Tahminleri CSV olarak indir", out.to_csv(index=False).encode("utf-8-sig"),
                           file_name="tahminler.csv", mime="text/csv", key="saved_dl")


APP_CSS = """
<style>
:root { --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --brand:#2563eb; --brand2:#7c3aed; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.015em; color: var(--ink); }
h2, h3 { margin-top: 1.4rem; }
.hero { background: linear-gradient(135deg, #eef2ff 0%, #f5f3ff 45%, #ecfeff 100%);
        border: 1px solid #e0e7ff; border-radius: 24px; padding: 1.8rem 2rem; margin-bottom: 1.2rem; }
.hero .kicker { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: var(--brand); font-weight: 600; }
.hero .title { font-size: 2.3rem; font-weight: 750; color: var(--ink); line-height: 1.15; margin: .25rem 0 .4rem 0; }
.hero .lead { color: var(--muted); font-size: 1.02rem; max-width: 640px; }
.hero .chips { margin-top: .9rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.hero .chip { background: #fff; border: 1px solid var(--line); border-radius: 999px; padding: .25rem .75rem;
              font-size: .82rem; color: var(--ink); }
.pct-card { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 1.2rem 1.4rem;
            box-shadow: 0 1px 2px rgba(15,23,42,.04); text-align: center; }
.pct-card .num { font-size: 2.8rem; font-weight: 750; background: linear-gradient(90deg,var(--brand),var(--brand2));
                 -webkit-background-clip: text; background-clip: text; color: transparent; }
.pct-card .cap { color: var(--muted); font-size: .9rem; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid var(--line); border-radius: 18px;
                              padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(15,23,42,.04); }
div[data-testid="stMetricLabel"] p { color: var(--muted); font-size: .85rem; }
div[data-testid="stMetricValue"] { color: var(--ink); }
div[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 16px !important; background: #fff; }
div[data-testid="stAlert"] { border-radius: 14px; }
div[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 18px; padding: 1rem 1.2rem; background: #fcfdff; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 999px; padding: .45rem 1.3rem; font-weight: 600; border: 1px solid var(--line); }
.stFormSubmitButton > button[kind="primary"], .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, var(--brand), var(--brand2)); border: none; color: #fff; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #f8fafc 0%, #f1f5ff 100%); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] h2 { font-size: 1.05rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--line); }
hr { border-color: var(--line); }
</style>
"""


def main():
    st.set_page_config(page_title="mlkit", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    pct, cov_table = coverage_summary()
    st.markdown(
        "<div class='hero'>"
        "<div class='kicker'>Kod yazmadan veri bilimi</div>"
        "<div class='title'>mlkit</div>"
        "<div class='lead'>Veriyi yükleyin, ne tahmin etmek istediğinizi seçin. Veri kontrolü, sızıntı taraması, "
        "model seçimi ve doğrulama sistem tarafından yapılır; kararları siz verirsiniz.</div>"
        "<div class='chips'><span class='chip'>1 · Veri</span><span class='chip'>2 · Hedef</span>"
        "<span class='chip'>3 · Eğitim</span><span class='chip'>4 · Sonuç</span><span class='chip'>5 · Tahmin</span></div>"
        "</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='pct-card'><div class='cap'>Veri bilimi hamallığının tahmini payı</div>"
        f"<div class='num'>%{pct:.0f}</div>"
        f"<div class='cap'>bu araç tarafından otomatikleştirilmiş (değerlendirme tahmini)</div></div>",
        unsafe_allow_html=True)
    with st.expander("Bu yüzde nasıl hesaplandı?"):
        st.caption("Her iş için tipik projedeki payı (ağırlık) ve aracın o işi ne kadar yaptığı (kapsama) tahmin edildi. "
                   "Yüzde ağırlıklı ortalamadır. Bu bir ölçüm değil, bir değerlendirmedir.")
        st.dataframe(cov_table, hide_index=True)
    st.caption("Kod yazmadan: veri → hedef ve maliyet → model → eşik → güvenilirlik → tahmin.")
    with st.expander("Terimler sözlüğü (kısa açıklamalar)"):
        for term, desc in GLOSSARY.items():
            st.markdown(f"**{term}:** {desc}")

    with st.sidebar:
        st.header("1. Veri")
        use_sample = st.checkbox("Örnek veri kullan")
        task = st.radio("Görev türü", ["Sınıflandırma", "Regresyon", "Zaman serisi"], horizontal=True)
        mode = st.radio("Çalışma modu", [AUTO, "Manuel (tam kontrol)"], horizontal=True,
                        help="Otomatik: sistem veri hazırlığı, bölme, model ve eşik kararlarını verir. Manuel: her ayarı siz seçersiniz.")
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

    if use_sample:
        source = "sample"
    elif upload is not None:
        source = f"{upload.name}:{upload.size}:{sheet}"
    else:
        source = None

    if st.session_state.get("app_version") != APP_VERSION:
        for k in ("result", "cache", "history", "batch_df", "pending_cfg", "pending_reg"):
            st.session_state.pop(k, None)
        st.session_state["app_version"] = APP_VERSION
    if st.session_state.get("source") != source:
        for k in ("result", "cache", "history", "batch_df", "pending_cfg", "pending_reg"):
            st.session_state.pop(k, None)
        st.session_state["source"] = source

    step = wizard_step(source is not None, st.session_state.get("result") is not None,
                       st.session_state.get("gate_ok", False))
    st.progress((step + 1) / len(WIZARD_STEPS), text=f"Adım {step + 1}/{len(WIZARD_STEPS)}: {WIZARD_STEPS[step]}")

    if source is None:
        st.info("Soldan bir dosya yükleyin ya da örnek veriyi açın.")
        render_saved_model()
        return

    if use_sample:
        df = make_sample_data()
    else:
        try:
            df = read_table(upload.name, upload.getvalue(), sheet)
        except TableLoadError as exc:
            st.error(str(exc))
            return

    if task == "Sınıflandırma":
        with st.expander("Gecikme (lag) özellikleri: müşteri/ürün geçmişinden (isteğe bağlı)"):
            st.caption("Her satır için yalnızca O SATIRDAN ÖNCEKİ değerler kullanılır (gelecek sızmaz).")
            e1, e2, e3 = st.columns(3)
            ent = e1.selectbox("Kimlik kolonu (müşteri/ürün)", [None, *df.columns], key="lag_ent")
            tim = e2.selectbox("Zaman kolonu", [None, *df.columns], key="lag_tim")
            vals = e3.multiselect("Değer kolonları", [c for c in df.columns if c not in (ent, tim)], key="lag_vals")
            lags_txt = st.text_input("Gecikmeler (adım, virgülle)", value="1", key="lag_k")
            wins_txt = st.text_input("Kayan ortalama pencereleri (virgülle, isteğe bağlı)", value="", key="lag_w")
            if st.button("Gecikme özelliklerini ekle"):
                try:
                    lags = tuple(int(x) for x in lags_txt.split(",") if x.strip())
                    wins = tuple(int(x) for x in wins_txt.split(",") if x.strip())
                    st.session_state["lag_params"] = dict(entity_col=ent, time_col=tim, value_cols=vals,
                                                          lags=lags, windows=wins)
                except ValueError:
                    st.error("Gecikme ve pencere değerleri tam sayı olmalı.")
            lp = st.session_state.get("lag_params")
            if lp and lp.get("entity_col") and lp.get("time_col") and lp.get("value_cols"):
                try:
                    df = add_lags(df.reset_index(drop=True), **lp)
                    st.success(f"Eklendi: {len(df.columns)} kolon. Eğitim bu veriyle yapılacak.")
                except ValueError as exc:
                    st.error(str(exc))
    with st.expander(f"Veri önizleme ({df.shape[0]} satır × {df.shape[1]} kolon)"):
        st.dataframe(df.head(20))
    pii = pii_findings(df)
    if pii:
        st.warning("Kişisel veri (KVKK) olabilecek kolonlar bulundu. Modele girmeden önce kaldırmanız önerilir: "
                   + "; ".join(f"**{c}** ({why})" for c, why in pii))
    with st.expander("Veri hazırlık önerileri", expanded=True):
        for level, text in prep_suggestions(df):
            (st.warning if level == "dikkat" else st.info)(text)
    render_saved_model()
    if task == "Regresyon":
        if mode == AUTO:
            render_auto(df, task)
        else:
            render_regression(df)
        return
    if task == "Zaman serisi":
        render_forecast(df)
        return
    notes = column_notes(df, source)
    if mode == AUTO:
        render_auto(df, task)
        res = st.session_state.get("result")
        if res is not None:
            render_results(res, notes)
            render_advanced(res, df)
            render_predict(res, df)
            render_batch(res)
        return

    cfg = config_form(df)
    if cfg is not None:
        st.session_state["pending_cfg"] = cfg
    pending = st.session_state.get("pending_cfg")
    if pending is not None and render_gate(data_gate(df, pending.target)):
        removed, _kept = render_leak_gate(df, pending.target, key="manual_leak")
        if st.button("Onayla ve eğit", type="primary", key="manual_train"):
            train_and_store(replace(pending, drop_cols=tuple(pending.drop_cols) + removed), df)

    res = st.session_state.get("result")
    if res is not None:
        render_results(res, notes)
        render_advanced(res, df)
        render_predict(res, df)
        render_batch(res)


main()
