"""Arayüzden gelen serbest metin girdilerinin ayrıştırıcıları. Hatalar Türkçe ValueError olarak gelir."""
from __future__ import annotations

import re


def parse_matrix(text: str) -> tuple:
    """Maliyet matrisi. Satırlar '|' veya yeni satırla, değerler boşlukla ya da ';' ile ayrılır.

    '0 1 5 | 1 0 2 | 4 1 0' → ((0.0,1.0,5.0),(1.0,0.0,2.0),(4.0,1.0,0.0))
    Ondalık sayı virgülle de yazılabilir (0,5), çünkü virgül değer ayırıcı değildir.
    """
    rows = []
    for line in re.split(r"[|\n]", text):
        if not line.strip():
            continue
        values = []
        for token in re.split(r"[;\s]+", line.strip()):
            if not token:
                continue
            try:
                values.append(float(token.replace(",", ".")))
            except ValueError as exc:
                raise ValueError(f"Maliyet matrisinde sayı okunamadı: '{token}'. "
                                 "Değerleri boşlukla ayırın, satırları '|' ile ayırın (ör. 0 1 5 | 1 0 2 | 4 1 0).") from exc
        rows.append(tuple(values))
    if rows and any(len(r) != len(rows) for r in rows):
        raise ValueError("Maliyet matrisi kare olmalı: her satırda satır sayısı kadar değer olmalı.")
    return tuple(rows)
