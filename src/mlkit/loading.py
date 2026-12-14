"""Dosya okuma. Hatalar kullanıcıya gösterilecek Türkçe mesajlarla TableLoadError olarak gelir."""
from __future__ import annotations

import io

import pandas as pd

EXCEL_EXT = (".xlsx", ".xlsm", ".xls")
CSV_ENCODINGS = ("utf-8-sig", "cp1254", "latin-1")


class TableLoadError(RuntimeError):
    """Kullanıcıya doğrudan gösterilebilecek yükleme hatası."""


def is_excel(name: str) -> bool:
    return name.lower().endswith(EXCEL_EXT)


def _engine_message(name: str) -> str:
    engine = "xlrd" if name.lower().endswith(".xls") else "openpyxl"
    return (f"Excel okuma paketi eksik: {engine}. requirements.txt dosyasına "
            f"'{engine}' ekleyip uygulamayı yeniden başlatın.")


def list_sheets(name: str, data: bytes) -> list[str]:
    """Excel dosyasındaki sayfa adları. Excel değilse boş liste."""
    if not is_excel(name):
        return []
    try:
        return pd.ExcelFile(io.BytesIO(data)).sheet_names
    except ImportError as exc:
        raise TableLoadError(_engine_message(name)) from exc
    except Exception as exc:
        raise TableLoadError(f"Excel dosyası okunamadı: {exc}") from exc


def read_table(name: str, data: bytes, sheet: str | None = None) -> pd.DataFrame:
    """CSV veya Excel'i DataFrame'e çevirir. CSV kodlaması UTF-8, Türkçe Windows (cp1254) sırasıyla denenir."""
    if is_excel(name):
        try:
            return pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0)
        except ImportError as exc:
            raise TableLoadError(_engine_message(name)) from exc
        except Exception as exc:
            raise TableLoadError(f"Excel dosyası okunamadı: {exc}") from exc
    if b"\x00" in data[:4096]:
        raise TableLoadError("Bu dosya bir CSV ya da Excel tablosu gibi görünmüyor (ikili içerik bulundu).")
    for enc in CSV_ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
            if df.empty:
                raise TableLoadError("Dosyada veri satırı bulunamadı.")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise TableLoadError(f"CSV okunamadı: {exc}") from exc
    raise TableLoadError("CSV kodlaması tanınamadı. Dosyayı UTF-8 olarak kaydedip tekrar yükleyin.")
