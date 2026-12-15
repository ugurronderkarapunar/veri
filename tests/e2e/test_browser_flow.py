"""Tarayıcıda gerçek kullanıcı akışı (Playwright + Chrome).

Çalıştırma:  python -m pytest tests/e2e -q
Playwright ya da Chrome yoksa testler atlanır. Chrome yolu MLKIT_CHROME ile verilebilir.
Bu testler AppTest'in göremediği şeyleri denetler: gerçek DOM, indirme, sekmeler ve HTML'in tarayıcıdaki hâli."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app.py"

sync_api = pytest.importorskip("playwright.sync_api", reason="playwright kurulu değil")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
         "--server.port", str(port), "--browser.gatherUsageStats", "false"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.skip("Streamlit sunucusu başlatılamadı")
    yield url
    proc.terminate()
    proc.wait(timeout=20)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(executable_path=os.environ.get("MLKIT_CHROME") or None,
                                  args=["--no-sandbox"])
        except Exception as exc:  # tarayıcı kurulu değil
            pytest.skip(f"Chrome başlatılamadı: {str(exc)[:120]}")
        yield b
        b.close()


@pytest.fixture()
def page(browser, server):
    pg = browser.new_page(viewport={"width": 1366, "height": 900})
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.goto(server, wait_until="networkidle")
    pg.get_by_text("Örnek satış verisi kullan").click()
    pg.get_by_role("heading", name="1. Standartlaştırma").wait_for(timeout=60000)
    yield pg
    pg.close()


def test_sample_loads_and_every_section_is_reachable(page):
    assert page.get_by_role("heading", name="1. Standartlaştırma").is_visible()
    checks = [("2 · Kalite", "2. Veri kalitesi"), ("3 · Dashboard", "3. Dashboard"),
              ("4 · İçgörü ve dışa aktarma", "4. İçgörüler")]
    for tab, heading in checks:
        page.get_by_role("tab", name=tab).click()
        page.get_by_role("heading", name=heading).wait_for(timeout=60000)
    page.get_by_role("heading", name="5. Dışa aktarma").wait_for(timeout=60000)
    assert page.errors == []


def test_quality_tab_shows_score(page):
    page.get_by_role("tab", name="2 · Kalite").click()
    page.get_by_role("heading", name="2. Veri kalitesi").wait_for(timeout=30000)
    assert page.get_by_text("Veri kalite puanı").first.is_visible()


def test_exclusion_rule_is_applied_and_logged(page):
    page.get_by_text("Kuralları düzenle").click()
    box = page.locator("textarea[aria-label='Satır hariç tutma (her satır: kolon | işlem | değer)']")
    box.fill("Şube Adı | eşittir | Ankara")
    box.press("Tab")
    page.get_by_text("satır çıkarıldı").first.wait_for(timeout=60000)
    assert page.errors == []


def test_dashboard_applied_rules_box_reports_exclusion(page):
    page.get_by_text("Kuralları düzenle").click()
    box = page.locator("textarea[aria-label='Satır hariç tutma (her satır: kolon | işlem | değer)']")
    box.fill("Şube Adı | eşittir | Ankara")
    box.press("Tab")
    page.get_by_role("tab", name="3 · Dashboard").click()
    page.get_by_text("Neler uygulandı").first.wait_for(timeout=60000)
    assert page.get_by_text("Hariç tutma kuralları").count() >= 1


def test_dashboard_html_downloads_and_renders_without_errors(page, tmp_path):
    page.get_by_role("tab", name="4 · İçgörü ve dışa aktarma").click()
    page.get_by_role("heading", name="5. Dışa aktarma").wait_for(timeout=60000)
    with page.expect_download(timeout=120000) as info:
        page.get_by_role("button", name="Dashboard (HTML)").click()
    path = tmp_path / "dashboard.html"
    info.value.save_as(path)
    html = path.read_text(encoding="utf-8")
    assert "<html" in html and "Plotly" in html

    report = page.context.browser.new_page()
    report.errors = []
    report.on("pageerror", lambda e: report.errors.append(str(e)))
    report.goto(path.as_uri())
    report.wait_for_timeout(1500)
    assert report.errors == []
    assert report.evaluate("document.querySelectorAll('.js-plotly-plot').length") >= 1
    report.close()


def test_dashboard_html_is_readable_in_dark_mode_and_prints(browser, tmp_path, server):
    # Açık tema zorunlu: koyu işletim sistemi temasında da metin okunur kalmalı.
    dark = browser.new_context(color_scheme="dark").new_page()
    dark.errors = []
    dark.on("pageerror", lambda e: dark.errors.append(str(e)))
    html = tmp_path / "rapor.html"
    html.write_text(_sample_report(), encoding="utf-8")
    dark.goto(html.as_uri())
    dark.wait_for_timeout(1500)
    assert dark.errors == []
    assert dark.evaluate("getComputedStyle(document.body).colorScheme") in ("light", "normal")
    dark.emulate_media(media="print")
    pdf = dark.pdf(format="A4")
    assert pdf[:4] == b"%PDF"
    dark.close()


def _sample_report() -> str:
    import pandas as pd

    from mlkit.export import to_dashboard_html

    trend = pd.DataFrame({"dönem": pd.to_datetime(["2026-01-01", "2026-02-01"]), "değer": [10.0, 20.0]})
    return to_dashboard_html("Test", measure="tutar", agg="toplam", kpis={"Toplam": "30"}, insights=["ok"],
                             summary="özet", notes=["uyarı"], trend=trend, partial_last=True, embed_plotly=True)
