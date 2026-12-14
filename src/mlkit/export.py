"""Dışa aktarma: Excel (çoklu sayfa) ve bağımsız HTML rapor."""
from __future__ import annotations

import html
import io

import pandas as pd


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    """Her tablo ayrı bir sayfaya yazılır. Excel sayfa adı en çok 31 karakter olabilir."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=str(name)[:31], index=False)
    return buf.getvalue()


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
                      trend: pd.DataFrame | None = None, yoy: pd.DataFrame | None = None,
                      histogram: pd.DataFrame | None = None, sections: list[dict] | None = None,
                      embed_plotly: bool = True) -> str:
    """Tek dosyalık, grafikli dashboard. Ham veri gömülmez; yalnızca hazır özet tablolar gömülür.

    trend: 'dönem','değer' · yoy: 'ay','geçen yıl','bu yıl' · histogram: 'aralık','adet'
    sections: her kırılım için {'dim': kolon adı, 'breakdown': 'değer','pay %' tablosu,
              'pareto': 'değer','kümülatif %' tablosu (ikisi de None olabilir)}.
    Sayfa her zaman açık temadır: işletim sistemi koyu tema olsa bile yazılar okunur."""
    import json

    from plotly.offline import get_plotlyjs

    sections = sections or []
    payload = {"measure": measure, "agg": agg, "kpis": list(kpis.items()), "insights": insights,
               "trend": _records(trend), "yoy": _records(yoy), "histogram": _records(histogram),
               "sections": [{"dim": str(sec["dim"]), "breakdown": _records(sec.get("breakdown")),
                             "pareto": _records(sec.get("pareto"))} for sec in sections]}
    data_json = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    e = html.escape
    sec_html = []
    for i, sec in enumerate(sections):
        table = sec.get("breakdown")
        table_html = (table.round(2).to_html(index=False, escape=True, classes="pv")
                      if table is not None and not table.empty else "")
        sec_html.append(
            f"<section class='card sec' id='sec{i}'><h2>{e(str(sec['dim']))} kırılımı</h2>"
            "<div class='grid2'>"
            f"<div class='card'><div id='bars{i}'></div></div>"
            f"<div class='card'><div id='pareto{i}'></div></div></div>"
            f"<div class='tbl'>{table_html}</div></section>")
    plotly_tag = f"<script>{get_plotlyjs()}</script>" if embed_plotly else f"<script src='{PLOTLY_CDN}'></script>"
    return (
        "<!DOCTYPE html><html lang='tr'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='color-scheme' content='light'>"
        f"<title>{e(title)}</title><style>{_DASH_CSS}</style></head><body>"
        "<header><div class='kicker'>Dashboard</div>"
        f"<h1>{e(title)}</h1></header><main>"
        "<section class='kpis' id='kpis'></section>"
        "<section class='grid2'><div class='card'><div id='trend'></div></div>"
        "<div class='card'><h2>İçgörüler</h2><ul id='ins'></ul></div></section>"
        "<section class='grid2' id='rowYoy'><div class='card'><div id='yoy'></div></div>"
        "<div class='card'><div id='hist'></div></div></section>"
        + "".join(sec_html) +
        "</main>"
        f"{plotly_tag}"
        f"<script id='data' type='application/json'>{data_json}</script>"
        f"<script>{_DASH_JS}</script></body></html>"
    )


_DASH_CSS = """
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--brand:#2563eb;--brand2:#7c3aed;color-scheme:light}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;color:var(--ink);
background:linear-gradient(180deg,#f8fafc,#eef2ff 60%,#f8fafc);min-height:100vh}
header{padding:2rem 2.5rem 0}.kicker{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--brand);font-weight:700}
h1{margin:.2rem 0 0;font-size:2rem;letter-spacing:-.02em}
main{padding:1rem 2.5rem 3rem;max-width:1200px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;margin:.5rem 0 1rem}
.kpi,.card{background:#fff;color:var(--ink);border:1px solid var(--line);border-radius:20px;padding:1.1rem 1.25rem;
box-shadow:0 1px 2px rgba(15,23,42,.04)}
.kpi small{color:var(--muted);font-size:.8rem}.kpi b{display:block;font-size:1.5rem;margin-top:.25rem}
.grid2{display:grid;grid-template-columns:3fr 2fr;gap:1rem;margin-bottom:1rem}
.grid2 .card{min-width:0}
.sec{margin-bottom:1rem}.sec>.grid2{margin-top:.5rem}
@media(max-width:820px){.grid2{grid-template-columns:1fr}}
@media(max-width:600px){header,main{padding-left:1rem;padding-right:1rem}h1{font-size:1.5rem}}
h2{font-size:1.05rem;margin:0 0 .6rem}ul{margin:.2rem 0 0 1.1rem;padding:0;line-height:1.6}
.tbl{overflow:auto}table.pv{border-collapse:collapse;font-size:.9rem;margin-top:.5rem}
table.pv td,table.pv th{border-bottom:1px solid var(--line);padding:.4rem .7rem;white-space:nowrap}
table.pv th{text-align:left;color:var(--muted);font-weight:600}
"""

_DASH_JS = """
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const esc=t=>String(t).replace(/[<&>]/g,ch=>({'<':'&lt;','&':'&amp;','>':'&gt;'}[ch]));
const fmt=v=>Number(v).toLocaleString('tr-TR',{maximumFractionDigits:2});
const LAY={font:{color:'#0f172a',family:'system-ui,-apple-system,Segoe UI,sans-serif',size:13},
  paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',template:'plotly_white',margin:{l:60,r:30,t:50,b:40}};
const C=['#2563eb','#7c3aed','#0891b2','#db2777','#d97706','#059669','#64748b'];
const cfg={responsive:true,displayModeBar:false};
const off=id=>{const el=document.getElementById(id); const c=el&&el.closest('.card'); if(c) c.style.display='none';};
document.getElementById('kpis').innerHTML=D.kpis.map(([l,v])=>`<div class='kpi'><small>${esc(l)}</small><b>${esc(v)}</b></div>`).join('');
document.getElementById('ins').innerHTML=D.insights.map(i=>`<li>${esc(i)}</li>`).join('')||'<li>İçgörü yok.</li>';

if(D.trend&&D.trend.length){
  Plotly.newPlot('trend',[{x:D.trend.map(r=>r.dönem),y:D.trend.map(r=>r.değer),type:'scatter',mode:'lines+markers',
    name:'Değer',line:{color:C[0],width:3,shape:'spline'},marker:{size:7},fill:'tozeroy',fillcolor:'rgba(37,99,235,.08)'}],
    Object.assign({},LAY,{title:{text:D.measure+' · '+D.agg+' (dönem)',font:{size:15}},height:340}),cfg);
} else { off('trend'); }

if(D.yoy&&D.yoy.some(r=>r['geçen yıl']!==null)){
  Plotly.newPlot('yoy',[{x:D.yoy.map(r=>r.ay),y:D.yoy.map(r=>r['geçen yıl']),type:'bar',name:'Geçen yıl',marker:{color:'#cbd5e1'}},
    {x:D.yoy.map(r=>r.ay),y:D.yoy.map(r=>r['bu yıl']),type:'bar',name:'Bu yıl',marker:{color:C[1]}}],
    Object.assign({},LAY,{title:{text:'Yıllık karşılaştırma',font:{size:15}},barmode:'group',height:320,
      showlegend:true,legend:{orientation:'h',y:1.12}}),cfg);
} else { off('yoy'); }

if(D.histogram&&D.histogram.length){
  Plotly.newPlot('hist',[{x:D.histogram.map(r=>r.aralık),y:D.histogram.map(r=>r.adet),type:'bar',marker:{color:C[1]}}],
    Object.assign({},LAY,{title:{text:D.measure+' dağılımı',font:{size:15}},height:320,xaxis:{tickangle:-30}}),cfg);
} else { off('hist'); }

const rowYoy=document.getElementById('rowYoy');
if(rowYoy&&!rowYoy.querySelector('.card:not([style*="none"])')) rowYoy.style.display='none';

D.sections.forEach((s,i)=>{
  const key=s.dim, b=s.breakdown, p=s.pareto;
  if(b&&b.length){
    Plotly.newPlot('bars'+i,[{x:b.map(r=>r['değer']),y:b.map(r=>r[key]),type:'bar',orientation:'h',marker:{color:C[0]},
      text:b.map(r=>'%'+Number(r['pay %']).toFixed(0)),textposition:'outside',cliponaxis:false,
      hovertemplate:'%{y}: %{x:,.2f}<extra></extra>'}],
      Object.assign({},LAY,{title:{text:key+' · '+D.measure,font:{size:15}},height:Math.max(260,30*b.length+80),
        margin:{l:150,r:60,t:50,b:30},yaxis:{autorange:'reversed',automargin:true}}),cfg);
  } else { off('bars'+i); }
  if(p&&p.length){
    Plotly.newPlot('pareto'+i,[{x:p.map(r=>r[key]),y:p.map(r=>r['değer']),type:'bar',name:'Değer',marker:{color:C[0]}},
      {x:p.map(r=>r[key]),y:p.map(r=>r['kümülatif %']),type:'scatter',mode:'lines+markers',name:'Kümülatif %',
       yaxis:'y2',line:{color:C[3],width:3}}],
      Object.assign({},LAY,{title:{text:'Pareto',font:{size:15}},height:340,showlegend:true,
        legend:{orientation:'h',y:1.12},yaxis2:{overlaying:'y',side:'right',range:[0,105],title:'%'},
        xaxis:{tickangle:-30}}),cfg);
  } else { off('pareto'+i); }
  if(!(b&&b.length)&&!(p&&p.length)) document.getElementById('sec'+i).style.display='none';
});
})();
"""
