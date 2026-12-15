"""Veri standartlaştırma: kolon adları, sayılar, tarihler, boş satırlar ve tekrarlar.

Her işlem bir günlük (log) satırı üretir; böylece kullanıcı neyin değiştiğini görür.
Kurallar (StandardRules) JSON olarak saklanabilir; aynı kurallar bir sonraki veriye de uygulanır."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .parsing import looks_date, looks_numeric_text, parse_dates, parse_number
from .safe_expr import eval_expression

_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def normalize_name(name) -> str:
    """'Satış Tutarı (TL)' → 'satis_tutari_tl'. Türkçe harfler sadeleşir."""
    s = str(name).strip().translate(_TR).lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "kolon"


@dataclass
class StandardRules:
    rename: dict = field(default_factory=dict)          # orijinal ad -> yeni ad
    numeric: tuple = ()                                  # metin olarak gelen sayı kolonları
    dates: tuple = ()                                    # metin olarak gelen tarih kolonları
    drop_empty_rows: bool = True
    drop_duplicates: bool = True
    computed: dict = field(default_factory=dict)         # yeni kolon adı -> ifade, ör. "net = brut - indirim"
    mask: tuple = ()                                     # KVKK: bu kolonların değerleri takma adla değiştirilir
    descriptions: dict = field(default_factory=dict)     # kolon -> iş anlamı (veri sözlüğü)
    exclude: list = field(default_factory=list)          # hariç tutma: [{"column","op","value"}], op: eq|neq|contains|not_contains

    def to_json(self) -> str:
        d = asdict(self)
        d["numeric"], d["dates"], d["mask"] = list(self.numeric), list(self.dates), list(self.mask)
        return json.dumps(d, ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "StandardRules":
        """Kural dosyasını doğrular. Bilinmeyen alan ya da yanlış tür varsa açık hata verir."""
        try:
            d = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Kural dosyası geçerli JSON değil: {exc.msg}") from exc
        if not isinstance(d, dict):
            raise ValueError("Kural dosyasının kökü bir nesne (sözlük) olmalı.")
        known = set(asdict(cls()).keys())
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Bilinmeyen kural alanları: {', '.join(unknown)}")
        str_map = ("rename", "computed", "descriptions")
        str_list = ("numeric", "dates", "mask")
        for key in str_map:
            if key in d and not (isinstance(d[key], dict) and all(isinstance(v, str) for v in d[key].values())):
                raise ValueError(f"'{key}' metin-metin bir sözlük olmalı.")
        for key in str_list:
            if key in d and not (isinstance(d[key], list) and all(isinstance(v, str) for v in d[key])):
                raise ValueError(f"'{key}' metinlerden oluşan bir liste olmalı.")
        if "exclude" in d:
            _validate_exclude(d["exclude"])
        for key in ("drop_empty_rows", "drop_duplicates"):
            if key in d and not isinstance(d[key], bool):
                raise ValueError(f"'{key}' true ya da false olmalı.")
        return cls(rename=dict(d.get("rename", {})), numeric=tuple(d.get("numeric", ())),
                   dates=tuple(d.get("dates", ())), drop_empty_rows=bool(d.get("drop_empty_rows", True)),
                   drop_duplicates=bool(d.get("drop_duplicates", True)),
                   computed=dict(d.get("computed", {})), mask=tuple(d.get("mask", ())),
                   descriptions=dict(d.get("descriptions", {})), exclude=list(d.get("exclude", [])))


def propose_rules(df: pd.DataFrame) -> StandardRules:
    """Veriye bakarak öneri kurallar: ad düzeltme, metin sayı ve metin tarih kolonları."""
    rename, numeric, dates = {}, [], []
    for col in df.columns:
        new = normalize_name(col)
        if new != col:
            rename[col] = new
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        # Öneride eşik gevşek (%60): birkaç bozuk değer kolonu sayı olmaktan çıkarmasın; kayıplar günlükte görünür.
        if looks_date(df[col], min_share=0.6):
            dates.append(col)
        elif looks_numeric_text(df[col], min_share=0.6):
            numeric.append(col)
    return StandardRules(rename=rename, numeric=tuple(numeric), dates=tuple(dates))


def _map_unique(series: pd.Series, func) -> pd.Series:
    """Her farklı değeri yalnızca bir kez çevirir (satır satır çevirmekten çok daha hızlı)."""
    uniq = pd.Series(series.dropna().unique(), dtype=object)
    if uniq.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    converted = func(uniq) if func is parse_dates else uniq.map(func)
    mapping = dict(zip(uniq, converted, strict=True))
    return series.map(mapping)


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        if n in seen:
            seen[n] += 1
            out.append(f"{n}_{seen[n]}")
        else:
            seen[n] = 1
            out.append(n)
    return out


EXCLUDE_OPS = ("eq", "neq", "contains", "not_contains")


def _validate_exclude(rules) -> None:
    """Hariç tutma kuralları: her biri {'column': metin, 'op': EXCLUDE_OPS'tan, 'value': metin}."""
    if not isinstance(rules, list):
        raise ValueError("'exclude' bir liste olmalı.")
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {"column", "op", "value"}:
            raise ValueError("Her hariç tutma kuralı 'column', 'op' ve 'value' alanlarını içermeli.")
        if not all(isinstance(rule[k], str) for k in ("column", "op", "value")):
            raise ValueError("Hariç tutma kuralının alanları metin olmalı.")
        if rule["op"] not in EXCLUDE_OPS:
            raise ValueError(f"Bilinmeyen hariç tutma işlemi: {rule['op']} (geçerli: {', '.join(EXCLUDE_OPS)})")


def _exclusion_mask(series: pd.Series, op: str, value: str) -> pd.Series:
    """Hangi satırların çıkarılacağını döndürür. Büyük/küçük harf ve baştaki-sondaki boşluk yok sayılır."""
    text = series.map(lambda v: "" if pd.isna(v) else str(v).strip().lower())
    target = value.strip().lower()
    if op == "eq":
        return text == target
    if op == "neq":
        return text != target
    if op == "contains":
        return text.str.contains(target, regex=False)
    return ~text.str.contains(target, regex=False)  # not_contains


def standardize(df: pd.DataFrame, rules: StandardRules) -> tuple[pd.DataFrame, list[str]]:
    """Kuralları uygular. Döner: (temiz tablo, işlem günlüğü)."""
    clean, log, _ = standardize_full(df, rules)
    return clean, log


def standardize_full(df: pd.DataFrame, rules: StandardRules) -> tuple[pd.DataFrame, list[str], dict]:
    """Kalite puanı ve raporlar için sayılarla birlikte standartlaştırma. stats: total, dropped, unparsed, masked."""
    log: list[str] = []
    stats = {"total": len(df), "dropped": 0, "unparsed": 0, "masked": 0, "excluded": 0}
    out = df.copy()
    if rules.drop_empty_rows:
        before = len(out)
        out = out.dropna(how="all")
        stats["dropped"] += before - len(out)
        if len(out) != before:
            log.append(f"{before - len(out)} tamamen boş satır silindi.")
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    for col in rules.numeric:
        if col not in out.columns:
            continue
        parsed = _map_unique(out[col], parse_number)
        lost = int((out[col].notna() & parsed.isna()).sum())
        stats["unparsed"] += lost
        out[col] = parsed.astype(float)
        msg = f"'{col}' metin sayıdan sayıya çevrildi."
        if lost:
            msg += f" {lost} değer okunamadı (boş bırakıldı)."
        log.append(msg)
    for col in rules.dates:
        if col not in out.columns:
            continue
        parsed = _map_unique(out[col], parse_dates)
        lost = int((out[col].notna() & parsed.isna()).sum())
        stats["unparsed"] += lost
        out[col] = parsed
        msg = f"'{col}' tarih olarak okundu."
        if lost:
            msg += f" {lost} tarih okunamadı (boş bırakıldı)."
        log.append(msg)
    if rules.drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        stats["dropped"] += before - len(out)
        if len(out) != before:
            log.append(f"{before - len(out)} tekrar eden satır silindi.")
    mapping = {c: rules.rename.get(c, normalize_name(c)) for c in out.columns}
    new_names = _unique_names([mapping[c] for c in out.columns])
    renamed = dict(zip(out.columns, new_names, strict=True))
    out = out.rename(columns=renamed)
    if any(k != v for k, v in renamed.items()):
        log.append("Kolon adları düzenlendi: " + ", ".join(f"{k} → {v}" for k, v in renamed.items() if k != v))
    for rule in rules.exclude:
        col = renamed.get(rule["column"], rule["column"])  # orijinal ad da yazılabilir
        if col not in out.columns:
            log.append(f"Hariç tutma kuralında '{col}' kolonu bulunamadı; kural atlandı.")
            continue
        drop = _exclusion_mask(out[col], rule["op"], rule["value"])
        removed = int(drop.sum())
        out = out[~drop]
        stats["excluded"] += removed
        log.append(f"Hariç tutma: '{col}' {rule['op']} '{rule['value']}' → {removed} satır çıkarıldı.")
    mask_cols = [renamed.get(c, c) for c in rules.mask if c in renamed]
    for col in mask_cols:
        out[col] = out[col].map(lambda v: "" if pd.isna(v) else "M-" + hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:8])
        stats["masked"] += 1
    if mask_cols:
        log.append("KVKK maskesi uygulandı (takma ad): " + ", ".join(mask_cols))
    for name, expr in rules.computed.items():
        try:
            out[name] = eval_expression(expr, out)
            log.append(f"Hesaplanan kolon eklendi: {name} = {expr}")
        except Exception as exc:  # ifade hatası kullanıcıya gösterilir, veri bozulmaz
            log.append(f"'{name}' hesaplanamadı: {exc}")
    return out, log, stats
