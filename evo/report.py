"""Writes runs/<name>/report.html: progress chart, population, hall of fame, family tree, graveyard."""
from __future__ import annotations

import json
from html import escape as esc


def _ancestry(lab, gid: str, depth: int = 12) -> list[str]:
    by = {x["id"]: x for x in lab.lineage}
    out, cur = [], gid
    for _ in range(depth):
        x = by.get(cur)
        if not x:
            out.append(f"{cur} (founder or older)")
            break
        out.append(f"{x['id']} [{x['origin']}, gen {x['gen']}] {x['note']}")
        if not x["parents"]:
            break
        cur = x["parents"][0]
    return out


def _per_market(h: dict) -> str:
    return "<br>".join(f"{esc(k)} {v['fitness']:+.1f}" for k, v in h.get("per_market", {}).items())


def _verdict(h: dict) -> str:
    v = h.get("verdict")
    if not v:
        return "-"
    return (f"{'Beats all' if v['beats_all'] else 'Below'} ({v['margin']:+.2f})<br>"
            f"<span class=sub>best: {esc(v['best_benchmark'])} {v['best_benchmark_fitness']:+.2f}</span>")


def write_report(lab, cfg: dict, status: str = "") -> None:
    H = lab.history
    series = {
        "gens": [h["gen"] for h in H],
        "best": [round(h["best_fitness"], 2) for h in H],
        "median": [round(h["median_fitness"], 2) for h in H],
        "leader": [round(h["best_selection"], 2) for h in H],
        "names": [h["leader"] for h in H],
        "bench": [h.get("best_bench") for h in H],
    }
    pop_rows = "".join(
        f"<tr><td>{esc(g.name)}</td><td>{esc(g.origin)}</td><td>{g.born}</td><td>{len(g.scores)}</td>"
        + (f"<td class=n>{g.selection_score:+.2f}</td><td class=n>{g.last.get('return_pct', 0):+.2f}%</td>"
           f"<td class=n>{g.last.get('max_dd_pct', 0):.2f}%</td><td class=n>{g.last.get('trades', 0)}</td>"
           if g.scores else "<td class=n>new</td><td class=n>-</td><td class=n>-</td><td class=n>-</td>")
        + f"<td>{g.params['max_risk_pct']:.2f}% / every {g.params['decide_every']} / {g.params['lookback']} bars</td>"
        f"<td><details><summary>playbook</summary><p>{esc(g.playbook)}</p>"
        f"<p><b>Lessons</b><br>{'<br>'.join(esc(s) for s in g.lessons) or 'none'}</p>"
        f"<p><b>Change</b>: {esc(g.change_note)}</p></details></td></tr>"
        for g in sorted(lab.population, key=lambda g: g.selection_score, reverse=True))
    hall_rows = "".join(
        f"<tr><td>{esc(h['genome']['name'])}</td><td>{h['gen']}</td><td class=n>{h['val_fitness']:+.2f}</td>"
        f"<td class=n>{h['val_metrics']['return_pct']:+.2f}%</td><td class=n>{h['val_metrics']['max_dd_pct']:.2f}%</td>"
        f"<td class=n>{h['val_metrics']['trades']}</td>"
        f"<td>{_per_market(h)}</td><td>{_verdict(h)}</td>"
        f"<td><details><summary>playbook</summary><p>{esc(h['genome']['playbook'])}</p></details></td></tr>"
        for h in lab.hall) or "<tr><td colspan=7>No validation yet (runs every %d generations).</td></tr>" % cfg["validate_every"]
    hist_rows = "".join(
        f"<tr><td>{h['gen']}</td><td>{esc(h.get('market', ''))}</td><td class=n>{h['best_fitness']:+.2f}</td><td class=n>{h['median_fitness']:+.2f}</td>"
        f"<td>{esc(h['leader'])}</td><td class=n>{h['best_selection']:+.2f}</td><td class=n>{(h.get('best_bench') if h.get('best_bench') is not None else 0):+.2f}</td><td class=n>${h['cost']:.3f}</td>"
        f"<td>{'bold' if h['bold'] else 'small'}</td></tr>" for h in reversed(H))
    grave = "".join(f"<li><b>{esc(x['name'])}</b> (gen {x['gen']}): {esc(x['lesson'])}</li>" for x in lab.graveyard[-15:][::-1])
    notes = "".join(f"<li><b>Gen {n['gen']}</b>: {esc(n['notes'])}</li>" for n in lab.breeder_notes[-6:][::-1])
    champ = ""
    if lab.hall:
        c = lab.hall[0]["genome"]
        tree = "".join(f"<li>{esc(x)}</li>" for x in _ancestry(lab, c["id"]))
        champ = f"<h2>Champion family tree: {esc(c['name'])}</h2><ol class=tree>{tree}</ol>"
    leader = H[-1]["leader"] if H else "-"
    champ_fit = f"{lab.hall[0]['val_fitness']:+.2f}" if lab.hall else "-"
    b = lab.budget
    data_json = json.dumps(series).replace("</", "<\\/")

    html = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Evo Trader - {esc(cfg['run_name'])}</title>
<style>
.viz-root{{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;--grid:#e6e6e6;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600}}
@media (prefers-color-scheme: dark){{:root:where(:not([data-theme="light"])) .viz-root{{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05}}}}
:root[data-theme="dark"] .viz-root{{color-scheme:dark;--surface-1:#191919;--surface-2:#222221;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05}}
body{{margin:0}} .viz-root{{background:var(--surface-1);color:var(--text-primary);font:14px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;min-height:100vh}}
main{{max-width:1100px;margin:0 auto;padding:24px}} h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 8px}}
.sub{{color:var(--text-secondary)}} .tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0}}
.tile{{background:var(--surface-2);border-radius:10px;padding:12px 14px}} .tile .k{{color:var(--text-secondary);font-size:12px}} .tile .v{{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}}
th{{color:var(--text-secondary);font-weight:500}} td.n{{text-align:right;font-variant-numeric:tabular-nums}} details p{{max-width:520px;margin:6px 0}}
.chart{{position:relative;background:var(--surface-1)}} .legend{{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin:4px 0 6px}}
.legend i{{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:6px}}
.tip{{position:absolute;pointer-events:none;background:var(--surface-2);border:1px solid var(--grid);border-radius:8px;padding:8px 10px;font-size:12px;display:none;white-space:nowrap}}
.warn{{background:var(--surface-2);border-left:3px solid var(--text-secondary);padding:10px 14px;border-radius:6px;color:var(--text-secondary)}}
ul,ol{{padding-left:20px}} li{{margin:4px 0}}
</style></head><body><div class=viz-root><main>
<h1>Evo Trader: {esc(cfg['run_name'])}</h1>
<div class=sub>Markets: {esc(', '.join(mk.name for mk in lab.markets))}. {esc(status)} {'(MOCK MODE: pretend brain, pretend costs)' if cfg.get('mock') else ''}</div>
<div class=tiles>
<div class=tile><div class=k>Generations</div><div class=v>{lab.gen}</div></div>
<div class=tile><div class=k>Spent / cap</div><div class=v>${b.spent:.2f} / ${b.cap:.2f}</div></div>
<div class=tile><div class=k>Claude calls</div><div class=v>{b.calls:,}</div></div>
<div class=tile><div class=k>Current leader</div><div class=v style="font-size:15px">{esc(leader)}</div></div>
<div class=tile><div class=k>Champion validation fitness</div><div class=v>{champ_fit}</div></div>
</div>
<h2>Fitness per generation</h2>
<div class=legend><span><i style="background:var(--series-1)"></i>Best this season</span><span><i style="background:var(--series-2)"></i>Median this season</span><span><i style="background:var(--series-3)"></i>Leader's multi-season score</span><span><i style="background:repeating-linear-gradient(90deg,var(--series-4) 0 4px,transparent 4px 7px)"></i>Best benchmark (no AI)</span></div>
<div class=chart id=chart></div>
<p class=sub>Each season is a different random slice of the training data, so single-season numbers jump around. The leader's multi-season score (average over every season it survived) is the steadier signal.</p>
<h2>Breeder's notes (Claude)</h2><ul>{notes or '<li>none yet</li>'}</ul>
<h2>Current population</h2>
<table><tr><th>Name</th><th>Origin</th><th>Born</th><th>Seasons</th><th>Score</th><th>Last return</th><th>Last DD</th><th>Trades</th><th>Risk / cadence / lookback</th><th></th></tr>{pop_rows}</table>
<h2>Hall of fame (tested on unseen validation data)</h2>
<table><tr><th>Name</th><th>Gen</th><th>Val fitness</th><th>Avg return</th><th>Avg max DD</th><th>Trades</th><th>Per market</th><th>Vs benchmarks</th><th></th></tr>{hall_rows}</table>
{champ}
<h2>Graveyard warnings</h2><ul>{grave or '<li>none yet</li>'}</ul>
<h2>Generation history</h2>
<table><tr><th>Gen</th><th>Market</th><th>Best</th><th>Median</th><th>Leader</th><th>Leader score</th><th>Best benchmark</th><th>Cost</th><th>Mutation</th></tr>{hist_rows}</table>
<p class=warn>Backtest results on historical data, even unseen validation data, often fail in live markets. Paper trade any champion on a demo account for weeks before risking money. This is a research tool, not financial advice.</p>
</main></div>
<script>
const D={data_json};
const E=s=>String(s).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
(function(){{
 const el=document.getElementById('chart'); if(!D.gens.length){{el.innerHTML='<p class=sub>No generations yet.</p>';return;}}
 const W=Math.min(1052,el.clientWidth||1052),Hh=300,m={{l:44,r:150,t:12,b:28}},w=W-m.l-m.r,h=Hh-m.t-m.b;
 const all=[...D.best,...D.median,...D.leader,...D.bench.filter(v=>v!=null),0];let lo=Math.min(...all),hi=Math.max(...all);if(hi-lo<1){{hi+=.5;lo-=.5}}const pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const n=D.gens.length,x=i=>m.l+(n<2?w/2:i*w/(n-1)),y=v=>m.t+(hi-v)/(hi-lo)*h;
 const ticks=[];const step=Math.pow(10,Math.floor(Math.log10((hi-lo)/4)));const s=[1,2,5,10].map(k=>k*step).find(k=>(hi-lo)/k<=6);for(let v=Math.ceil(lo/s)*s;v<=hi;v+=s)ticks.push(+v.toFixed(6));
 let svg=`<svg width="${{W}}" height="${{Hh}}" role="img" aria-label="Fitness per generation">`;
 ticks.forEach(v=>{{svg+=`<line x1="${{m.l}}" x2="${{m.l+w}}" y1="${{y(v)}}" y2="${{y(v)}}" stroke="var(--grid)" stroke-width="${{v===0?1.5:1}}"/><text x="${{m.l-6}}" y="${{y(v)+4}}" text-anchor="end" font-size="11" fill="var(--text-secondary)">${{v}}</text>`}});
 const lt=Math.max(1,Math.ceil(n/10));D.gens.forEach((g,i)=>{{if(i%lt===0||i===n-1)svg+=`<text x="${{x(i)}}" y="${{Hh-8}}" text-anchor="middle" font-size="11" fill="var(--text-secondary)">${{g}}</text>`}});
 const S=[['best','var(--series-1)','Best'],['median','var(--series-2)','Median'],['leader','var(--series-3)','Leader score']];
 if(D.bench.some(v=>v!=null)){{const bp=D.bench.map((v,i)=>v==null?null:`${{x(i)}},${{y(v)}}`).filter(Boolean).join(' ');svg+=`<polyline points="${{bp}}" fill="none" stroke="var(--series-4)" stroke-width="2" stroke-dasharray="5 4"/>`;}}
 const ends=S.map(([k])=>y(D[k][n-1]));const lab=ends.map((v,i)=>({{v,i}})).sort((a,b)=>a.v-b.v);for(let j=1;j<lab.length;j++)if(lab[j].v-lab[j-1].v<14)lab[j].v=lab[j-1].v+14;
 S.forEach(([k,c,name],si)=>{{const pts=D[k].map((v,i)=>`${{x(i)}},${{y(v)}}`).join(' ');svg+=`<polyline points="${{pts}}" fill="none" stroke="${{c}}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  if(n===1)svg+=`<circle cx="${{x(0)}}" cy="${{y(D[k][0])}}" r="4" fill="${{c}}"/>`;
  const ly=lab.find(o=>o.i===si).v;svg+=`<text x="${{x(n-1)+8}}" y="${{ly+4}}" font-size="11" fill="var(--text-primary)">${{name}} ${{D[k][n-1]>=0?'+':''}}${{D[k][n-1]}}</text>`}});
 svg+=`<line id="xh" y1="${{m.t}}" y2="${{m.t+h}}" stroke="var(--text-secondary)" stroke-width="1" visibility="hidden"/><rect x="${{m.l}}" y="${{m.t}}" width="${{w}}" height="${{h}}" fill="transparent" id="hit"/></svg><div class=tip id=tip></div>`;
 el.innerHTML=svg;const tip=document.getElementById('tip'),xh=document.getElementById('xh');
 document.getElementById('hit').addEventListener('mousemove',e=>{{const r=el.getBoundingClientRect();const px=e.clientX-r.left;const i=Math.max(0,Math.min(n-1,Math.round(n<2?0:(px-m.l)/w*(n-1))));
  xh.setAttribute('x1',x(i));xh.setAttribute('x2',x(i));xh.setAttribute('visibility','visible');
  tip.innerHTML=`<b>Generation ${{D.gens[i]}}</b><br>Best ${{D.best[i]}}<br>Median ${{D.median[i]}}<br>Leader score ${{D.leader[i]}}<br>Best benchmark ${{D.bench[i]==null?'-':D.bench[i]}}<br><span style="color:var(--text-secondary)">${{E(D.names[i])}}</span>`;
  tip.style.display='block';tip.style.left=Math.min(px+14,W-170)+'px';tip.style.top='20px'}});
 document.getElementById('hit').addEventListener('mouseleave',()=>{{tip.style.display='none';xh.setAttribute('visibility','hidden')}});
}})();
</script></body></html>"""
    (lab.dir / "report.html").write_text(html, encoding="utf-8")
