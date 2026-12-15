"""Yanıltmayan analizler: dönem karşılaştırma, hedef gerçekleşme, eksik son dönem, veri doğrulama,
yönetici özeti ve kırılım detayı. Saf fonksiyonlar; grafik ve HTML burada değil."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dashboard import AGGS, breakdown, is_additive

_PERIOD_END_FREQ = {"gün": "D", "hafta": "W-SUN", "ay": "M", "çeyrek": "Q", "yıl": "Y"}
_MEASURE_WORDS = ("tutar", "adet", "fiyat", "miktar", "ciro", "satış", "satis", "gelir", "toplam")


def _keys(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), "(boş)").astype(str)


def _group(df: pd.DataFrame, dim: str, measure: str, agg: str) -> pd.Series:
    vals = pd.to_numeric(df[measure], errors="coerce")
    g = vals.groupby(_keys(df[dim]))
    return g.count() if agg == "adet" else g.agg(AGGS[agg])


def compare_periods(prev: pd.DataFrame, cur: pd.DataFrame, dim: str, measure: str,
                    agg: str = "toplam", top: int = 20) -> pd.DataFrame:
    """İki veri setini kategori bazında karşılaştırır (örn. Ekim ve Kasım).

    Kategori bir tarafta yoksa toplanabilir ölçüde 0 kabul edilir; ortalamada 'yok' kalır.
    Önceki değer 0 ya da yoksa değişim yüzdesi hesaplanmaz (sonsuz artış yanıltıcı olur)."""
    a = _group(prev, dim, measure, agg)
    b = _group(cur, dim, measure, agg)
    table = pd.DataFrame({"önceki": a, "şimdiki": b}).reset_index()
    table.columns = [dim, "önceki", "şimdiki"]
    if is_additive(agg):  # bir tarafta hiç olmayan kategori toplanabilir ölçüde 0'dır
        table[["önceki", "şimdiki"]] = table[["önceki", "şimdiki"]].fillna(0)
    table["fark"] = table["şimdiki"] - table["önceki"]
    base = table["önceki"]
    table["değişim %"] = np.where(base.fillna(0) != 0, table["fark"] / base.abs() * 100, np.nan)

    def status(row):
        if pd.isna(row["önceki"]) or row["önceki"] == 0:
            return "yeni" if row["şimdiki"] not in (0, None) and not pd.isna(row["şimdiki"]) else "değişmedi"
        if pd.isna(row["şimdiki"]) or row["şimdiki"] == 0:
            return "kayboldu"
        return "değişti" if row["fark"] != 0 else "aynı"

    table["durum"] = table.apply(status, axis=1)
    table = table.reindex(table["fark"].abs().sort_values(ascending=False).index)
    return table.head(top).reset_index(drop=True)


def target_table(df: pd.DataFrame, dim: str, measure: str, agg: str, targets: dict[str, float]) -> pd.DataFrame:
    """Hedef ve gerçekleşen. Hedefi olmayan kategoriler 'hedef' boş kalır; gerçekleşme % yalnızca hedef > 0 ise."""
    actual = _group(df, dim, measure, agg)
    rows = []
    for cat in sorted(set(actual.index) | set(targets)):
        act = float(actual.get(cat, np.nan)) if cat in actual.index else (0.0 if is_additive(agg) else np.nan)
        tgt = targets.get(cat)
        pct = (act / tgt * 100) if (tgt is not None and tgt > 0 and not pd.isna(act)) else np.nan
        rows.append({dim: cat, "gerçekleşen": act, "hedef": tgt, "gerçekleşme %": pct})
    out = pd.DataFrame(rows)
    return out.sort_values("gerçekleşen", ascending=False, na_position="last").reset_index(drop=True)


def last_period_partial(df: pd.DataFrame, date_col: str, period: str) -> bool:
    """Son dönem eksik mi? (örn. veri 18 Kasım'da bitiyorsa Kasım ayı eksiktir)."""
    if period not in _PERIOD_END_FREQ or period == "gün":
        return False
    dates = pd.to_datetime(df[date_col], errors="coerce").dropna()
    if dates.empty:
        return False
    last = dates.max()
    end = last.to_period(_PERIOD_END_FREQ[period]).end_time.normalize()
    return last.normalize() < end


def drop_partial_last(trend_df: pd.DataFrame, df: pd.DataFrame, date_col: str, period: str) -> pd.DataFrame:
    """Eksik son dönem varsa trend tablosundan çıkarır; değişim gibi karşılaştırmalar tam dönemlerle yapılsın."""
    if trend_df is None or trend_df.empty or not last_period_partial(df, date_col, period):
        return trend_df
    return trend_df.iloc[:-1].reset_index(drop=True)


def validation_findings(df: pd.DataFrame, measure_cols: list[str]) -> list[tuple[str, str]]:
    """Veri doğrulama: (düzey, mesaj). Düzey 'uyarı' ya da 'bilgi'."""
    out: list[tuple[str, str]] = []
    for col in measure_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        if any(w in col.lower() for w in _MEASURE_WORDS):
            neg = int((s < 0).sum())
            if neg:
                out.append(("uyarı", f"'{col}' içinde {neg} negatif değer var. İade/düzeltme kaydı olabilir; "
                                     "toplamları bu yüzden yorumlarken dikkat edin."))
        valid = s.dropna()
        if len(valid) >= 20 and (valid == 0).mean() > 0.3:
            out.append(("bilgi", f"'{col}' değerlerinin %{(valid == 0).mean() * 100:.0f}'i sıfır. "
                                 "Ortalamalar sıfırlardan etkilenmiş olabilir."))
    for col in df.columns:
        share_empty = df[col].isna().mean()
        if share_empty > 0.2:
            out.append(("uyarı", f"'{col}' kolonunun %{share_empty * 100:.0f}'i boş."))
        if df[col].nunique(dropna=True) == 1 and len(df) > 1:
            out.append(("bilgi", f"'{col}' kolonunda tek bir değer var; kırılım için anlamsız."))
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) and df[col].notna().any():
            future = int((df[col] > pd.Timestamp.now().normalize()).sum())
            if future:
                out.append(("uyarı", f"'{col}' içinde bugünden sonraki {future} tarih var. Yanlış girilmiş olabilir."))
    return out


def executive_summary(measure: str, agg: str, kpi_total: float, fmt, change: tuple | None,
                      top_cat: tuple[str, float] | None, partial: bool, dim: str | None) -> str:
    """Kısa Türkçe özet. Her cümle tek bir gerçeğe dayanır; eksik dönem ve toplanamayan ölçüler belirtilir."""
    parts = [f"{measure} için {agg} {fmt(kpi_total)}."]
    if change is not None:
        last, prev, pct = change
        if pd.isna(pct):
            parts.append("Önceki döneme göre değişim, önceki dönem sıfır olduğu için hesaplanamadı.")
        else:
            direction = "arttı" if pct >= 0 else "azaldı"
            parts.append(f"Son tam döneme göre %{abs(pct):.1f} {direction}.")
    if partial:
        parts.append("Son dönem eksik olduğu için karşılaştırmaya dahil edilmedi.")
    if top_cat is not None and is_additive(agg):
        name, share = top_cat
        parts.append(f"En büyük {dim or 'kategori'} {name}; toplamın %{share:.0f}'ini oluşturuyor.")
    elif top_cat is not None and dim:
        parts.append(f"Kategoriler arasında {dim} bazında pay hesaplanmadı; {agg} toplanamayan bir ölçüdür.")
    return " ".join(parts)


def drill_detail(df: pd.DataFrame, dims: list[str], measure: str, agg: str = "toplam", top: int = 10) -> dict:
    """Her kırılımın kategorisine tıklayınca bir sonraki kırılımın dağılımını verir (ham veri gömülmez).
    Döner: {dim: {"sub": sonraki_kırılım, "rows": {kategori: [kayıt, ...]}}}."""
    out: dict = {}
    for i, dim in enumerate(dims[:-1]):
        sub = dims[i + 1]
        rows = {}
        top_cats = breakdown(df, dim, measure, agg=agg, top=top)[dim].tolist()
        keys = _keys(df[dim])
        for cat in top_cats:
            part = df[keys == cat]
            rows[cat] = breakdown(part, sub, measure, agg=agg, top=top).to_dict(orient="records")
        out[dim] = {"sub": sub, "rows": rows}
    return out


MIN_RECORDS = 5  # bundan az kaydı olan kategorilerde yüzde ve ortalama güvenilir değildir


def thin_categories(df: pd.DataFrame, dim: str, min_n: int = MIN_RECORDS) -> list[str]:
    """Kayıt sayısı min_n'den az olan kategoriler (boş değerler sayılmaz)."""
    if df.empty or dim not in df.columns:
        return []
    counts = df[dim].dropna().astype(str).value_counts()
    return [str(name) for name, n in counts.items() if n < min_n]


def applied_notes(*, excluded: int = 0, filters: dict | None = None, partial: bool = False,
                  additive: bool = True, agg: str = "toplam", compare_name: str | None = None,
                  targets: int = 0, thin: list[str] | None = None, min_n: int = MIN_RECORDS) -> list[str]:
    """Dashboard'da ve raporda gösterilen 'neler uygulandı' ve uyarı satırları.
    Yanıltmaması için her kural etkisini açıkça yazar."""
    notes: list[str] = []
    if excluded:
        notes.append(f"Hariç tutma kuralları {excluded} satırı çıkardı; bu satırlar hiçbir hesapta yok.")
    if filters:
        notes.append("Filtre uygulandı: " + "; ".join(f"{col} ({len(vals)} değer)" for col, vals in filters.items()))
    if partial:
        notes.append("Son dönem eksik; değişim ve özet bu dönemi dışarıda bırakır.")
    if compare_name:
        notes.append(f"Dönem karşılaştırması: {compare_name} ile kategori bazında fark gösterilir.")
    if targets:
        notes.append(f"{targets} kategori için hedef tanımlı; hedefi olmayanlar 'hedef yok' olarak görünür.")
    if not additive:
        notes.append(f"'{agg}' toplanamaz bir ölçü: kategori payı ve Pareto gösterilmez.")
    if thin:
        shown = ", ".join(thin[:8]) + (" ..." if len(thin) > 8 else "")
        notes.append(f"Şu kategorilerde {min_n} kayıttan az veri var; yüzde ve ortalama güvenilir olmayabilir: {shown}")
    return notes
