"""Dışa aktarma: Excel (çoklu sayfa) ve bağımsız HTML rapor."""
from __future__ import annotations

import html
import io

import pandas as pd


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Her tablo ayrı bir sayfaya yazılır (Excel sayfa adı en çok 31 karakter). Kırılım ve yıllık
    karşılaştırma sayfalarına Excel'in kendi grafikleri eklenir."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=str(name)[:31], index=False)
    return _add_excel_charts(buf.getvalue(), sheets)


def _add_excel_charts(xlsx: bytes, sheets: dict[str, pd.DataFrame]) -> bytes:
    from openpyxl import load_workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.utils import get_column_letter

    wb = load_workbook(io.BytesIO(xlsx))
    for name, table in sheets.items():
        title = str(name)[:31]
        if title not in wb.sheetnames or table.empty or len(table.columns) < 2:
            continue
        cols = [str(c) for c in table.columns]
        if title.startswith("Kırılım-") and "değer" in cols:
            value_cols, horizontal = [cols.index("değer")], True
        elif title.startswith("Yıllık") and {"geçen yıl", "bu yıl"} <= set(cols):
            value_cols, horizontal = [cols.index("geçen yıl"), cols.index("bu yıl")], False
        else:
            continue
        ws = wb[title]
        chart = BarChart()
        chart.type = "bar" if horizontal else "col"
        chart.title = title
        chart.style = 10
        chart.height, chart.width = 9, 16
        for idx in value_cols:
            chart.add_data(Reference(ws, min_col=idx + 1, min_row=1, max_row=len(table) + 1), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=2, max_row=len(table) + 1))
        ws.add_chart(chart, f"{get_column_letter(len(cols) + 2)}2")
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def to_html_report(title: str, kpis: dict[str, str], insights: list[str], tables: dict[str, pd.DataFrame]) -> str:
    """Tek dosyalık, internet bağlantısı gerektirmeyen rapor. Tüm metinler kaçışlanır."""
    e = html.escape
    parts = [f"<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'><title>{e(title)}</title>",
             "<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#0f172a}"
             "table{border-collapse:collapse;margin:.5rem 0 1.5rem}td,th{border:1px solid #e2e8f0;padding:.35rem .6rem}"
             "th{background:#f1f5f9;text-align:left}.kpi{display:inline-block;margin:.4rem 1rem .4rem 0;"
             "padding:.6rem 1rem;border:1px solid #e2e8f0;border-radius:12px}</style></head><body>",
             f"<h1>{e(title)}</h1>", "<div>"]
    for k, v in kpis.items():
        parts.append(f"<span class='kpi'><small>{e(k)}</small><br><b>{e(v)}</b></span>")
    parts.append("</div><h2>İçgörüler</h2><ul>")
    parts.extend(f"<li>{e(i)}</li>" for i in insights)
    parts.append("</ul>")
    for name, table in tables.items():
        parts.append(f"<h2>{e(name)}</h2>{table.to_html(index=False, escape=True)}")
    parts.append("</body></html>")
    return "".join(parts)


PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"


def to_interactive_html(title: str, monthly: pd.DataFrame, measure: str, dim: str | None,
                        insights: list[str], embed_plotly: bool = True) -> str:
    """Tek dosya, çevrimdışı çalışan etkileşimli rapor (Plotly gömülü).
    Kategori seçimi, Toplam/Ortalama geçişi ve çubuğa tıklayarak filtreleme vardır.
    Veri ay × kategori toplamı olarak gömülür (ham veri gömülmez).
    embed_plotly=False: Plotly CDN'den yüklenir (dosya küçük, internet gerekir)."""
    import json

    from plotly.offline import get_plotlyjs

    records = monthly.to_dict(orient="records")
    payload = json.dumps({"measure": measure, "dim": dim or "", "rows": records, "insights": insights},
                         ensure_ascii=False)
    payload = payload.replace("</", "<\\/")  # </script> kaçışı: veri HTML'i bozamaz
    e = html.escape
    plotly_tag = f"<script>{get_plotlyjs()}</script>" if embed_plotly else f"<script src='{PLOTLY_CDN}'></script>"
    return (
        "<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{e(title)}</title><style>{_REPORT_CSS}</style></head><body>"
        "<header><div class='kicker'>Etkileşimli rapor</div>"
        f"<h1>{e(title)}</h1><p class='sub'>Kategori seçin, çubuğa tıklayın, Toplam ile Ortalama arasında geçin.</p>"
        "</header><main>"
        "<section class='controls'><label>Kategori <select id='cat'></select></label>"
        "<div class='seg' id='agg'><button data-v='toplam' class='on'>Toplam</button>"
        "<button data-v='ortalama'>Ortalama</button></div></section>"
        "<section class='kpis' id='kpis'></section>"
        "<section class='grid'><div class='card'><div id='trend'></div></div>"
        "<div class='card'><div id='bars'></div></div></section>"
        "<section class='card'><h2>İçgörüler <small class='sub'>(tüm veri, kategori seçiminden bağımsız)</small></h2><ul id='ins'></ul></section>"
        "</main>"
        f"{plotly_tag}"
        f"<script id='data' type='application/json'>{payload}</script>"
        f"<script>{_REPORT_JS}</script></body></html>"
    )


_REPORT_CSS = """
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--brand:#2563eb;--brand2:#7c3aed}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);
background:linear-gradient(180deg,#f8fafc,#eef2ff 60%,#f8fafc);min-height:100vh}
header{padding:2rem 2.5rem 1rem}.kicker{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--brand);font-weight:700}
h1{margin:.2rem 0;font-size:2rem;letter-spacing:-.02em}.sub{color:var(--muted);margin:0}
main{padding:0 2.5rem 3rem;max-width:1200px}
.controls{display:flex;gap:1rem;align-items:center;flex-wrap:wrap;margin:1rem 0}
select{padding:.5rem .8rem;border-radius:12px;border:1px solid var(--line);background:#fff;font:inherit}
.seg{display:inline-flex;background:#fff;border:1px solid var(--line);border-radius:999px;padding:3px}
.seg button{border:0;background:none;padding:.45rem 1rem;border-radius:999px;font:inherit;cursor:pointer;color:var(--muted)}
.seg button.on{background:linear-gradient(90deg,var(--brand),var(--brand2));color:#fff;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;margin:1rem 0}
.kpi,.card{background:#fff;border:1px solid var(--line);border-radius:20px;padding:1.1rem 1.25rem;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.kpi small{color:var(--muted);font-size:.8rem}.kpi b{display:block;font-size:1.6rem;margin-top:.25rem}
.up{color:#059669}.down{color:#dc2626}
.grid{display:grid;grid-template-columns:3fr 2fr;gap:1rem;margin-bottom:1rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
h2{font-size:1.05rem;margin:0 0 .5rem}ul{margin:.3rem 0 0 1.1rem;padding:0;line-height:1.6}
@media(max-width:600px){header,main{padding-left:1rem;padding-right:1rem}h1{font-size:1.5rem}}
@media(prefers-color-scheme:dark){:root{--ink:#e2e8f0;--muted:#94a3b8;--line:#334155}
body{background:#0b1120}.kpi,.card,select,.seg{background:#111827}.seg button{color:#94a3b8}}
"""

_REPORT_JS = """
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const esc=t=>String(t).replace(/[<&>]/g,ch=>({'<':'&lt;','&':'&amp;','>':'&gt;'}[ch]));
const fmt=v=>Number(v).toLocaleString('tr-TR',{maximumFractionDigits:2});
const rows=D.rows;
const months=[...new Set(rows.map(r=>r.dönem))].sort();
const cats=[...new Set(rows.map(r=>r.kategori))].sort();
const sel=document.getElementById('cat');
sel.innerHTML='<option value="">Tümü</option>'+cats.map(c=>`<option value="${esc(c)}">${esc(c)}</option>`).join('');
if(!D.dim) sel.disabled=true;
let agg='toplam', cat='';

function monthSeries(){
  const m={}; months.forEach(k=>m[k]={t:0,n:0});
  rows.filter(r=>!cat||r.kategori===cat).forEach(r=>{m[r.dönem].t+=r.toplam; m[r.dönem].n+=r.adet;});
  const val=k=>agg==='toplam'?m[k].t:(m[k].n?m[k].t/m[k].n:0);
  return months.map(k=>{const [y,mo]=k.split('-'); const pk=(parseInt(y)-1)+'-'+mo;
    return {d:k,t:m[k].t,n:m[k].n,v:val(k),p:(pk in m)?val(pk):null};});
}
function renderKpis(s){
  const T=s.reduce((a,b)=>a+b.t,0), N=s.reduce((a,b)=>a+b.n,0);
  const last=s[s.length-1], prev=s[s.length-2];
  let ch='—', cls='';
  if(last&&prev&&prev.t){const c=(last.t-prev.t)/Math.abs(prev.t)*100; ch=(c>=0?'+':'')+c.toFixed(1)+'%'; cls=c>=0?'up':'down';}
  const card=(l,v,c='')=>`<div class='kpi'><small>${esc(l)}</small><b class='${c}'>${v}</b></div>`;
  document.getElementById('kpis').innerHTML=
    card('Toplam '+D.measure,fmt(T))+card('Ortalama',N?fmt(T/N):'—')+card('Dolu kayıt',fmt(N))+card('Son ay değişimi',ch,cls);
}
function renderTrend(s){
  const c=agg==='toplam'?'#2563eb':'#7c3aed';
  const hasPrev=s.some(r=>r.p!==null);
  const traces=[{x:s.map(r=>r.d),y:s.map(r=>r.v),type:'scatter',mode:'lines+markers',name:'Bu yıl',
    line:{color:c,width:3,shape:'spline'},marker:{size:7,color:c},fill:'tozeroy',fillcolor:'rgba(37,99,235,.08)',
    hovertemplate:'%{x}<br>%{y:,.2f}<extra></extra>'}];
  if(hasPrev) traces.push({x:s.map(r=>r.d),y:s.map(r=>r.p),type:'scatter',mode:'lines',name:'Geçen yıl',
    line:{color:'#94a3b8',width:2,dash:'dot'},hovertemplate:'geçen yıl %{x}<br>%{y:,.2f}<extra></extra>'});
  Plotly.react('trend',traces,
    {title:{text:D.measure+' · '+(agg==='toplam'?'toplam':'ortalama')+' (aylık)',font:{size:15}},height:340,showlegend:hasPrev,legend:{orientation:'h',y:1.12},
     margin:{l:60,r:30,t:50,b:40},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',template:'plotly_white'},
    {responsive:true,displayModeBar:false});
}
function categoryTotals(){
  return cats.map(c=>{const r=rows.filter(x=>x.kategori===c);
    const T=r.reduce((a,b)=>a+b.toplam,0), N=r.reduce((a,b)=>a+b.adet,0);
    return {c, v: agg==='toplam'?T:(N?T/N:0)};}).sort((a,b)=>b.v-a.v);
}
function renderBars(){
  const box=document.getElementById('bars');
  if(!D.dim){box.innerHTML='<p class="sub">Kırılım için kategori kolonu seçilmedi.</p>';return;}
  const t=categoryTotals();
  const colors=t.map(x=>x.c===cat?'#7c3aed':'#93c5fd');
  Plotly.react('bars',[{x:t.map(x=>x.v),y:t.map(x=>x.c),type:'bar',orientation:'h',marker:{color:colors},
    hovertemplate:'%{y}: %{x:,.2f}<extra></extra>'}],
    {title:{text:D.dim+' kırılımı (tıklayın)',font:{size:15}},height:Math.max(260,28*t.length+90),
     margin:{l:130,r:30,t:50,b:30},yaxis:{autorange:'reversed',automargin:true},paper_bgcolor:'rgba(0,0,0,0)',
     plot_bgcolor:'rgba(0,0,0,0)',template:'plotly_white'},{responsive:true,displayModeBar:false});
  if(!box._bound){
    box.on('plotly_click',ev=>{const c=ev.points[0].y; cat=(cat===c?'':c); sel.value=cat; render();});
    box._bound=true;
  }
}
function render(){ const s=monthSeries(); renderKpis(s); renderTrend(s); renderBars(); }
sel.onchange=()=>{cat=sel.value; render();};
document.querySelectorAll('#agg button').forEach(b=>b.onclick=()=>{
  agg=b.dataset.v; document.querySelectorAll('#agg button').forEach(x=>x.classList.toggle('on',x===b)); render();});
document.getElementById('ins').innerHTML=D.insights.map(i=>`<li>${esc(i)}</li>`).join('');
render();
})();
"""


def _records(df: pd.DataFrame | None) -> list[dict] | None:
    """Tabloyu JSON'a uygun kayıtlara çevirir (tarihler metin olur). None ise None döner."""
    if df is None or df.empty:
        return None
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%d")
    return out.astype(object).where(out.notna(), None).to_dict(orient="records")




def to_dashboard_html(title: str, *, measure: str, agg: str, kpis: dict[str, str], insights: list[str],
                      summary: str = "", notes: list[str] | None = None,
                      trend: pd.DataFrame | None = None, yoy: pd.DataFrame | None = None,
                      histogram: pd.DataFrame | None = None, sections: list[dict] | None = None,
                      compare: dict | None = None, targets: dict | None = None,
                      embed_plotly: bool = True, partial_last: bool = False) -> str:
    """Tek dosyalık, grafikli dashboard. Ham veri gömülmez; yalnızca hazır özet tablolar gömülür.

    sections: her kırılım için {'dim', 'breakdown' (değer, pay %), 'pareto' (değer, kümülatif %) veya None,
              'drill' ({'sub', 'rows'}) veya None}. Çubuğa tıklanınca alt kırılım açılır.
    compare:  {'dim', 'prev_label', 'cur_label', 'table'} (analysis.compare_periods çıktısı).
    targets:  {'dim', 'table'} (analysis.target_table çıktısı).
    notes:    yanıltmayı önleyen uyarılar (hariç tutmalar, eksik son dönem, toplanamayan ölçüler).
    partial_last: son dönem eksikse grafikte o nokta içi boş gösterilir."""
    import json

    from plotly.offline import get_plotlyjs

    sections = sections or []
    payload = {
        "measure": measure, "agg": agg, "kpis": list(kpis.items()), "insights": insights,
        "summary": summary, "notes": notes or [],
        "trend": _records(trend), "partial_last": bool(partial_last),
        "yoy": _records(yoy), "histogram": _records(histogram),
        "sections": [{"dim": str(sec["dim"]), "breakdown": _records(sec.get("breakdown")),
                      "pareto": _records(sec.get("pareto")), "drill": sec.get("drill")} for sec in sections],
        "compare": ({"dim": compare["dim"], "prev_label": compare["prev_label"], "cur_label": compare["cur_label"],
                     "rows": _records(compare["table"])} if compare and compare.get("table") is not None
                    and not compare["table"].empty else None),
        "targets": ({"dim": targets["dim"], "rows": _records(targets["table"])}
                    if targets and targets.get("table") is not None and not targets["table"].empty else None),
    }
    data_json = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    e = html.escape
    sec_html = []
    for i, sec in enumerate(sections):
        table = sec.get("breakdown")
        table_html = (table.round(2).to_html(index=False, escape=True, classes="pv")
                      if table is not None and not table.empty else "")
        sec_html.append(
            f"<section class='card sec' id='sec{i}'>"
            f"<div class='sec-head'><h2>{e(str(sec['dim']))} kırılımı</h2>"
            "<span class='hint'>Bir çubuğa tıklayın: alt kırılım açılır</span></div>"
            "<div class='grid2'>"
            f"<div class='panel'><div id='bars{i}'></div></div>"
            f"<div class='panel'><div id='pareto{i}'></div></div></div>"
            f"<div class='panel drill' id='drill{i}' style='display:none'></div>"
            f"<details class='tblwrap'><summary>Tabloyu göster</summary><div class='tbl'>{table_html}</div></details>"
            "</section>")
    plotly_tag = f"<script>{get_plotlyjs()}</script>" if embed_plotly else f"<script src='{PLOTLY_CDN}'></script>"
    return (
        "<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='color-scheme' content='light'>"
        f"<title>{e(title)}</title><style>{_DASH_CSS}</style></head><body>"
        "<header><div class='kicker'>Dashboard</div>"
        f"<h1>{e(title)}</h1><p class='summary' id='summary'></p>"
        "<ul class='notes' id='notes'></ul></header><main>"
        "<section class='kpis' id='kpis'></section>"
        "<section class='grid2'><div class='card'><div id='trend'></div></div>"
        "<div class='card'><h2>İçgörüler</h2><ul class='list' id='ins'></ul></div></section>"
        "<section class='grid2' id='rowYoy'><div class='card'><div id='yoy'></div></div>"
        "<div class='card'><div id='hist'></div></div></section>"
        + "".join(sec_html) +
        "<section class='card' id='cmp'><h2>Dönem karşılaştırması</h2><div id='cmpChart'></div>"
        "<div class='tbl' id='cmpTbl'></div></section>"
        "<section class='card' id='tgt'><h2>Hedef ve gerçekleşme</h2><div id='tgtChart'></div>"
        "<div class='tbl' id='tgtTbl'></div></section>"
        "</main>"
        f"{plotly_tag}"
        f"<script id='data' type='application/json'>{data_json}</script>"
        f"<script>{_DASH_JS}</script></body></html>"
    )


_DASH_CSS = """
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--brand:#2563eb;--brand2:#7c3aed;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;font-family:Inter,system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);
background:linear-gradient(180deg,#f8fafc,#eef2ff 55%,#f8fafc);min-height:100vh;line-height:1.5}
header{padding:2.2rem 2.5rem 1.2rem;background:linear-gradient(135deg,#1e3a8a,#2563eb 60%,#7c3aed);color:#fff}
.kicker{font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;opacity:.8;font-weight:700}
h1{margin:.25rem 0 .4rem;font-size:2rem;letter-spacing:-.02em}
.summary{margin:0;max-width:880px;font-size:1rem;opacity:.95}
.notes{margin:.9rem 0 0;padding:0;list-style:none;display:flex;flex-wrap:wrap;gap:.45rem}
.notes li{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.3);border-radius:999px;padding:.25rem .7rem;font-size:.8rem}
.notes:empty{display:none}
main{padding:1.2rem 2.5rem 3rem;max-width:1220px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;margin:0 0 1rem}
.kpi,.card,.panel{background:#fff;border:1px solid var(--line);border-radius:18px;padding:1.1rem 1.25rem;box-shadow:0 1px 3px rgba(15,23,42,.05)}
.kpi small{color:var(--muted);font-size:.78rem;text-transform:uppercase;letter-spacing:.06em;font-weight:600}
.kpi b{display:block;font-size:1.7rem;margin-top:.2rem;letter-spacing:-.01em}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:1rem;margin-bottom:1rem}
.grid2 .card,.grid2 .panel{min-width:0}
.sec{margin-bottom:1rem}.sec-head{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;flex-wrap:wrap}
.sec>.grid2{margin-top:.6rem}
.panel{padding:.9rem 1rem;box-shadow:none;background:#fcfdff}
.drill{margin-top:.8rem}
.hint{font-size:.8rem;color:var(--muted)}
h2{font-size:1.05rem;margin:0 0 .5rem}
.list{margin:.2rem 0 0 1.1rem;padding:0;line-height:1.7}
.tblwrap{margin-top:.6rem}.tblwrap summary{cursor:pointer;color:var(--brand);font-size:.9rem}
.tbl{overflow:auto}
table.pv,table.t{border-collapse:collapse;font-size:.9rem;margin-top:.5rem}
table.pv td,table.pv th,table.t td,table.t th{border-bottom:1px solid var(--line);padding:.42rem .7rem;white-space:nowrap;text-align:left}
table.pv th,table.t th{color:var(--muted);font-weight:600}
.num{text-align:right}
.badge{display:inline-block;border-radius:999px;padding:.05rem .5rem;font-size:.75rem;font-weight:600}
.b-yeni{background:#dcfce7;color:#166534}.b-kayboldu{background:#fee2e2;color:#991b1b}
.b-degisti{background:#e0e7ff;color:#3730a3}.b-aynı,.b-degismedi{background:#f1f5f9;color:#475569}
.ok{color:#059669;font-weight:600}.warn{color:#b45309;font-weight:600}
@media(max-width:860px){.grid2{grid-template-columns:1fr}}
@media(max-width:600px){header,main{padding-left:1rem;padding-right:1rem}h1{font-size:1.45rem}}
@media print{
  body{background:#fff}header{background:#1e3a8a!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}
  .card,.kpi,.panel{box-shadow:none;break-inside:avoid}
  section{break-inside:avoid}.tblwrap summary{display:none}.tblwrap{display:block}
  main{padding:.5rem}
}
"""

_DASH_JS = """
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const esc=t=>String(t).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
const nf=new Intl.NumberFormat('tr-TR',{maximumFractionDigits:2});
const isNum=v=>v!==null&&v!==undefined&&!Number.isNaN(Number(v));
const fmt=v=>isNum(v)?nf.format(Number(v)):'—';
const pct=v=>isNum(v)?'%'+nf.format(Number(v)):'—';
const PAL=['#2563eb','#7c3aed','#0891b2','#db2777','#d97706','#059669','#64748b','#0ea5e9'];
const TXT='#0f172a',MUTED='#64748b',GRID='#eef2f7';
const BASE={font:{family:'Inter, system-ui, -apple-system, Segoe UI, sans-serif',size:13,color:TXT},
  paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',margin:{l:12,r:24,t:44,b:36},
  hoverlabel:{bgcolor:'#fff',bordercolor:'#e2e8f0',font:{color:TXT,size:13}},
  xaxis:{gridcolor:GRID,zerolinecolor:'#cbd5e1',tickfont:{color:MUTED},automargin:true},
  yaxis:{gridcolor:GRID,zerolinecolor:'#cbd5e1',tickfont:{color:MUTED},automargin:true},
  legend:{orientation:'h',y:1.12,font:{color:MUTED}}};
const merge=o=>{const x=o.xaxis||{},y=o.yaxis||{};
  return Object.assign({},BASE,o,{xaxis:Object.assign({},BASE.xaxis,x),yaxis:Object.assign({},BASE.yaxis,y)});};
const cfg={responsive:true,displayModeBar:false};
// Yazdırmadan önce ve pencere boyu değişince bütün grafikler yeni genişliğe göre çizilir.
function resizeAllCharts(){document.querySelectorAll('.js-plotly-plot').forEach(g=>{try{Plotly.Plots.resize(g);}catch(e){}});}
window.addEventListener('beforeprint',resizeAllCharts);
window.addEventListener('resize',resizeAllCharts);
const ttl=t=>({text:t,font:{size:15,color:TXT},x:0,xanchor:'left'});
const hide=id=>{const el=document.getElementById(id); const c=el&&el.closest('.card,.panel'); if(c) c.style.display='none';};
const badge=d=>{const map={'yeni':'b-yeni','kayboldu':'b-kayboldu','değişti':'b-degisti','aynı':'b-aynı','değişmedi':'b-degismedi'};
  return `<span class='badge ${map[d]||'b-aynı'}'>${esc(d)}</span>`;};

document.getElementById('kpis').innerHTML=D.kpis.map(([l,v])=>`<div class='kpi'><small>${esc(l)}</small><b>${esc(v)}</b></div>`).join('');
document.getElementById('summary').textContent=D.summary||'';
document.getElementById('notes').innerHTML=(D.notes||[]).map(n=>`<li>${esc(n)}</li>`).join('');
document.getElementById('ins').innerHTML=(D.insights||[]).map(i=>`<li>${esc(i)}</li>`).join('')||'<li>İçgörü yok.</li>';

if(D.trend&&D.trend.length){
  Plotly.newPlot('trend',[{x:D.trend.map(r=>r['dönem']),y:D.trend.map(r=>r['değer']),type:'scatter',mode:'lines+markers',
    line:{color:PAL[0],width:3,shape:'spline',smoothing:0.5},
    marker:{size:9,color:D.trend.map((r,i)=>(D.partial_last&&i===D.trend.length-1)?'#f1f5f9':'#fff'),
      line:{color:D.trend.map((r,i)=>(D.partial_last&&i===D.trend.length-1)?'#94a3b8':PAL[0]),width:2.5}},
    fill:'tozeroy',fillcolor:'rgba(37,99,235,.08)',hovertemplate:'%{x|%d.%m.%Y}<br><b>%{y:,.2f}</b><extra></extra>'}],
    merge({title:ttl(D.measure+' · '+D.agg+' (dönem)'),height:330}),cfg);
} else { hide('trend'); }

if(D.yoy&&D.yoy.some(r=>isNum(r['geçen yıl']))){
  Plotly.newPlot('yoy',[{x:D.yoy.map(r=>r.ay),y:D.yoy.map(r=>r['geçen yıl']),type:'bar',name:'Geçen yıl',marker:{color:'#cbd5e1'}},
    {x:D.yoy.map(r=>r.ay),y:D.yoy.map(r=>r['bu yıl']),type:'bar',name:'Bu yıl',marker:{color:PAL[1]}}],
    merge({title:ttl('Yıllık karşılaştırma (aynı ay)'),barmode:'group',height:320,showlegend:true}),cfg);
} else { hide('yoy'); }

if(D.histogram&&D.histogram.length){
  Plotly.newPlot('hist',[{x:D.histogram.map(r=>r['aralık']),y:D.histogram.map(r=>r['adet']),type:'bar',marker:{color:PAL[1]},
    hovertemplate:'%{x}<br>%{y} kayıt<extra></extra>'}],
    merge({title:ttl(D.measure+' dağılımı'),height:320,xaxis:{tickangle:-30},yaxis:{title:{text:'kayıt sayısı',font:{color:MUTED}}}}),cfg);
} else { hide('hist'); }
const rowYoy=document.getElementById('rowYoy');
if(rowYoy&&!rowYoy.querySelector('.card:not([style*="none"])')) rowYoy.style.display='none';

function showDrill(i,key,cat){
  const el=document.getElementById('drill'+i);
  const d=D.sections[i].drill;
  if(!d||!d.rows||!Object.prototype.hasOwnProperty.call(d.rows,cat)){ el.style.display='none'; return; }
  const rows=d.rows[cat];
  el.style.display='';
  el.innerHTML=`<h2>${esc(cat)} → ${esc(d.sub)} kırılımı</h2><p class='hint'>${esc(key)} = ${esc(cat)} olan kayıtların ${esc(d.sub)} dağılımı.</p><div id='drillChart${i}'></div>`;
  Plotly.newPlot('drillChart'+i,[{type:'bar',orientation:'h',x:rows.map(r=>r['değer']),y:rows.map(r=>String(r[d.sub])),
    marker:{color:PAL[1]},text:rows.map(r=>fmt(r['değer'])+(isNum(r['pay %'])?'  ('+pct(r['pay %'])+')':'')),
    textposition:'outside',cliponaxis:false,hovertemplate:'%{y}<br>%{x:,.2f}<extra></extra>'}],
    merge({height:Math.max(200,34*rows.length+80),margin:{l:10,r:100,t:20,b:30},yaxis:{autorange:'reversed',automargin:true}}),cfg);
  el.scrollIntoView({behavior:'smooth',block:'nearest'});
}

D.sections.forEach((s,i)=>{
  const key=s.dim,b=s.breakdown,p=s.pareto;
  if(b&&b.length){
    const gd=document.getElementById('bars'+i);
    Plotly.newPlot(gd,[{type:'bar',orientation:'h',x:b.map(r=>r['değer']),y:b.map(r=>String(r[key])),
      marker:{color:b.map(r=>String(r[key]).startsWith('Diğer')?'#cbd5e1':PAL[0])},
      text:b.map(r=>fmt(r['değer'])+(isNum(r['pay %'])?'  ('+pct(r['pay %'])+')':'')),
      textposition:'outside',cliponaxis:false,textfont:{color:TXT,size:12},
      hovertemplate:'%{y}<br>%{x:,.2f}<extra></extra>'}],
      merge({title:ttl(key+' · '+D.measure),height:Math.max(260,34*b.length+90),margin:{l:10,r:110,t:44,b:30},
        yaxis:{autorange:'reversed',automargin:true,tickfont:{color:TXT}},xaxis:{rangemode:'tozero'}}),cfg)
      .then(()=>{gd.on('plotly_click',ev=>showDrill(i,key,String(ev.points[0].y)));});
  } else { hide('bars'+i); }
  if(p&&p.length){
    Plotly.newPlot('pareto'+i,[{type:'bar',x:p.map(r=>String(r[key])),y:p.map(r=>r['değer']),name:'Değer',marker:{color:PAL[0]}},
      {type:'scatter',mode:'lines+markers',x:p.map(r=>String(r[key])),y:p.map(r=>r['kümülatif %']),name:'Kümülatif %',
       yaxis:'y2',line:{color:PAL[3],width:3},marker:{size:6}}],
      merge({title:ttl('Pareto (kümülatif pay, %80 çizgisi)'),height:340,showlegend:true,xaxis:{tickangle:-30},
        yaxis2:{overlaying:'y',side:'right',range:[0,105],ticksuffix:'%',showgrid:false,tickfont:{color:MUTED}},
        shapes:[{type:'line',xref:'paper',x0:0,x1:1,yref:'y2',y0:80,y1:80,line:{color:'#94a3b8',dash:'dot',width:1.5}}]}),cfg);
  } else { hide('pareto'+i); }
});

if(D.compare){
  const c=D.compare, key=c.dim, rows=c.rows;
  Plotly.newPlot('cmpChart',[{type:'bar',orientation:'h',y:rows.map(r=>String(r[key])),x:rows.map(r=>isNum(r['fark'])?r['fark']:0),
    marker:{color:rows.map(r=>(r['fark']||0)>=0?'#059669':'#dc2626')},
    text:rows.map(r=>isNum(r['değişim %'])?((r['değişim %']>0?'+':'')+nf.format(r['değişim %'])+'%'):r['durum']),
    textposition:'outside',cliponaxis:false,hovertemplate:'%{y}<br>fark: %{x:,.2f}<extra></extra>'}],
    merge({title:ttl('Fark: '+c.cur_label+' − '+c.prev_label),height:Math.max(260,34*rows.length+90),
      margin:{l:10,r:90,t:44,b:30},yaxis:{autorange:'reversed',automargin:true},xaxis:{zeroline:true,zerolinewidth:1.5}}),cfg);
  document.getElementById('cmpTbl').innerHTML=`<table class='t'><tr><th>${esc(key)}</th><th class='num'>${esc(c.prev_label)}</th>`+
    `<th class='num'>${esc(c.cur_label)}</th><th class='num'>fark</th><th class='num'>değişim</th><th>durum</th></tr>`+
    rows.map(r=>`<tr><td>${esc(r[key])}</td><td class='num'>${fmt(r['önceki'])}</td><td class='num'>${fmt(r['şimdiki'])}</td>`+
      `<td class='num'>${fmt(r['fark'])}</td><td class='num'>${isNum(r['değişim %'])?pct(r['değişim %']):'—'}</td><td>${badge(r['durum'])}</td></tr>`).join('')+'</table>';
} else { hide('cmp'); }

if(D.targets){
  const t=D.targets, key=t.dim, rows=t.rows, hit=rows.filter(r=>isNum(r['hedef']));
  Plotly.newPlot('tgtChart',[{type:'bar',orientation:'h',y:rows.map(r=>String(r[key])),x:rows.map(r=>r['gerçekleşen']),
      name:'Gerçekleşen',marker:{color:PAL[0]},hovertemplate:'%{y}<br>%{x:,.2f}<extra></extra>'},
    {type:'scatter',mode:'markers',y:hit.map(r=>String(r[key])),x:hit.map(r=>r['hedef']),name:'Hedef',
      marker:{symbol:'line-ew',size:26,color:'#dc2626',line:{width:3,color:'#dc2626'}},hovertemplate:'hedef: %{x:,.2f}<extra></extra>'}],
    merge({title:ttl('Gerçekleşen ve hedef'),height:Math.max(260,34*rows.length+90),margin:{l:10,r:90,t:44,b:30},
      yaxis:{autorange:'reversed',automargin:true},xaxis:{rangemode:'tozero'},barmode:'overlay'}),cfg);
  document.getElementById('tgtTbl').innerHTML=`<table class='t'><tr><th>${esc(key)}</th><th class='num'>gerçekleşen</th>`+
    `<th class='num'>hedef</th><th class='num'>gerçekleşme</th></tr>`+
    rows.map(r=>{const p=r['gerçekleşme %'];const cls=isNum(p)?(p>=100?'ok':'warn'):'';
      return `<tr><td>${esc(r[key])}</td><td class='num'>${fmt(r['gerçekleşen'])}</td><td class='num'>${fmt(r['hedef'])}</td>`+
        `<td class='num ${cls}'>${isNum(p)?pct(p):'hedef yok'}</td></tr>`;}).join('')+'</table>';
} else { hide('tgt'); }
})();
"""
