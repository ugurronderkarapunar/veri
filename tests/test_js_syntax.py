"""Dışa aktarılan HTML'in betiği çalışır olmalı. Tek bir JavaScript sözdizimi hatası tüm grafikleri bozar."""
import re
import shutil
import subprocess

import pandas as pd
import pytest

from mlkit.export import to_dashboard_html


def _script(html: str) -> str:
    return re.findall(r"<script>(.*?)</script>", html, re.S)[-1]


@pytest.mark.skipif(shutil.which("node") is None, reason="node yok")
def test_full_dashboard_script_parses(tmp_path):
    bd = pd.DataFrame({"şube": ["A'nın şubesi", "B"], "değer": [1.0, 2.0], "pay %": [33.3, 66.7]})
    pareto = bd.assign(**{"kümülatif %": [33.3, 100.0]})
    trend = pd.DataFrame({"dönem": pd.to_datetime(["2026-01-01", "2026-02-01"]), "değer": [1.0, 2.0]})
    html = to_dashboard_html(
        "t", measure="m", agg="toplam", kpis={"x": "1"}, insights=["i"], summary="s",
        notes=["Son dönem eksik; 'tırnak' ve </script> içerebilir"], trend=trend, partial_last=True,
        sections=[{"dim": "şube", "breakdown": bd, "pareto": pareto, "drill": None}],
        embed_plotly=False)
    path = tmp_path / "script.js"
    path.write_text(_script(html), encoding="utf-8")
    result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_partial_last_flag_reaches_the_page():
    trend = pd.DataFrame({"dönem": pd.to_datetime(["2026-01-01"]), "değer": [1.0]})
    html = to_dashboard_html("t", measure="m", agg="toplam", kpis={}, insights=[], trend=trend,
                             partial_last=True, embed_plotly=False)
    assert '"partial_last": true' in html
