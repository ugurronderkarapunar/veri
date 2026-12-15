"""Sayfa stili. Renkler sabit beyaz/koyu zemin yerine tema metin rengini (currentColor) ve saydam
katmanları kullanır; böylece açık ve koyu Streamlit temasında da okunur."""

THEME_CSS = """
<style>
:root { --brand:#2563eb; --brand2:#7c3aed; --ok:#059669; --warn:#d97706; --bad:#dc2626; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h2, h3 { letter-spacing: -0.015em; margin-top: 1.4rem; }
.hero { background: linear-gradient(135deg, rgba(37,99,235,.10), rgba(124,58,237,.08), rgba(8,145,178,.08));
        border: 1px solid rgba(37,99,235,.22); border-radius: 24px; padding: 1.6rem 2rem; margin-bottom: 1.2rem; }
.hero .kicker { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: var(--brand); font-weight: 600; }
.hero .title { font-size: 2.1rem; font-weight: 750; line-height: 1.15; margin: .25rem 0 .4rem 0; }
.hero .lead { opacity: .8; font-size: 1.02rem; max-width: 640px; }
.hero .chips { margin-top: .9rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.chip { border: 1px solid color-mix(in srgb, currentColor 18%, transparent); border-radius: 999px;
        padding: .25rem .75rem; font-size: .82rem; }
.strip { display: flex; gap: .75rem; flex-wrap: wrap; align-items: center; padding: .7rem 1rem;
         border: 1px solid rgba(37,99,235,.22); border-radius: 16px; margin-bottom: 1rem;
         background: linear-gradient(90deg, rgba(37,99,235,.08), rgba(124,58,237,.06)); }
.strip .name { font-weight: 650; }
.strip .meta { opacity: .75; font-size: .9rem; }
.strip .badge { margin-left: auto; border-radius: 999px; padding: .2rem .7rem; font-weight: 650; font-size: .85rem;
                border: 1px solid currentColor; }
.pct-card { border: 1px solid color-mix(in srgb, currentColor 14%, transparent); border-radius: 20px;
            padding: 1.2rem 1.4rem; text-align: center; }
.pct-card .cap { opacity: .75; font-size: .9rem; }
div[data-testid="stMetric"] { border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
                              border-radius: 18px; padding: 1rem 1.1rem; }
div[data-testid="stMetricLabel"] p { opacity: .75; font-size: .85rem; }
div[data-testid="stExpander"] { border: 1px solid color-mix(in srgb, currentColor 14%, transparent) !important;
                                border-radius: 16px !important; }
div[data-testid="stAlert"] { border-radius: 14px; }
div[data-testid="stForm"] { border: 1px solid color-mix(in srgb, currentColor 14%, transparent);
                            border-radius: 18px; padding: 1rem 1.2rem; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  border-radius: 999px; padding: .45rem 1.3rem; font-weight: 600; }
.stFormSubmitButton > button[kind="primary"], .stButton > button[kind="primary"] {
  background: linear-gradient(90deg, var(--brand), var(--brand2)); border: none; color: #fff; }
section[data-testid="stSidebar"] h2 { font-size: 1.05rem; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden;
                                 border: 1px solid color-mix(in srgb, currentColor 14%, transparent); }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; font-size: 0.95rem; }
div[data-testid="stTabs"] div[role="tablist"] { gap: 0.6rem; }
.score { font-size: 2.6rem; font-weight: 750; line-height: 1; }
.score-good { color: var(--ok); } .score-mid { color: var(--warn); } .score-bad { color: var(--bad); }
/* Yükleyici metinleri Türkçe: İngilizce metinler gizlenir, yerine Türkçe içerik eklenir. */
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { font-size: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after {
  content: "Dosyayı buraya sürükleyin"; font-size: 1rem; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > small { font-size: 0; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > small::after {
  content: "En fazla 50 MB · CSV, XLSX, XLSM, XLS"; font-size: .8rem; opacity: .75; }
[data-testid="stFileUploaderDropzone"] button { font-size: 0; }
[data-testid="stFileUploaderDropzone"] button::after { content: "Dosya seç"; font-size: .9rem; }
.stAppDeployButton { display: none; }
</style>
"""
