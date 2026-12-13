"""Write an offline, self-contained station inspector for a fresh controlled FEM fan."""
import base64
import json
from pathlib import Path

import numpy as np


def generate(fan, destination):
    """Include only complete opposite pairs, with exact states at the native stations."""
    with np.load(Path(fan) / "native-planes.npz", allow_pickle=False) as data:
        t, p = data["tags"], data["phase"]
        ok, passed = data["arrived"], data["passed"]
        z, names = data["z_mm"], data["names"].tolist()
        if len(t) % 2 != 1 or t[-1, 2] != -1 or names[-1] != "specimen":
            raise ValueError("Expected adjacent launch pairs plus the on-axis reference")
        np.testing.assert_array_equal(p[1:-1:2], p[:-1:2] * [-1, -1, 1, -1, -1, 1])
        ids = 2 * np.flatnonzero(ok[:-1:2] & ok[1:-1:2])
        if not len(ids) or np.any(ok & ~passed):
            raise ValueError("Inconsistent C2 or specimen population")
        pair = np.column_stack((ids, ids + 1))
        rows = data["states"][pair, :, :4].astype("<f8", order="C")
        if not np.isfinite(rows).all() or not np.all(np.diff(z) > 0):
            raise ValueError("Incomplete or unordered station records")
        # Preserve the metre coordinates at full precision until after pair sums.
        payload = dict(
            xyz=base64.b64encode(rows.tobytes()).decode("ascii"),
            tags=t[ids].tolist(), phase=p[pair].tolist(), ids=ids.tolist(),
            z=z.tolist(), names=names, field=str(data["field"])[:12],
            launched=len(ok), arrived=int(ok.sum()), passed=int(passed.sum()),
            single=int((ok[:-1:2] != ok[1:-1:2]).sum()),
            ref=int(ok[-1]),
        )
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with Path(destination).open("x", encoding="utf-8") as stream:
        stream.write(_HTML.replace("__FAN__", text))


_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>单电子轨迹 · 180° 对称发射</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#173042;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1250px;margin:auto;padding:28px 26px}header,.line,nav,.legend{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header,.line{justify-content:space-between}header{margin-bottom:17px}h1,h2,p{margin:0}h1{font-size:clamp(21px,3vw,30px);letter-spacing:.02em}h2{font-size:17px}
.kicker{font-weight:700;color:#007663;font-size:12px;letter-spacing:1.4px}.muted,small{color:#526b78;font-size:13px}
section,article{border:1px solid #dce5e9;border-radius:14px;background:white;min-width:0;padding:18px;margin-bottom:14px}
.controls,.panes,.metrics{display:grid;gap:14px}.controls{grid-template-columns:1.1fr 1.1fr 1fr 1.3fr}.panes{grid-template-columns:1fr 1.1fr}
select,button{font:inherit;color:#173042;background:white;border:1px solid #c5d3da;border-radius:7px;cursor:pointer;padding:6px 10px}
select{display:block;width:100%;margin-top:4px;height:40px}label{font-size:13px;font-weight:600}button{padding:5px 11px;font-size:13px}
button:hover,select:hover{border-color:#007763}button.active{color:#fff;background:#096a60;border-color:#096a60}
nav{margin-top:14px;gap:7px}.legend{justify-content:center;gap:16px;font-size:13px}
.a{color:#125db8}.b{color:#b84313}.m{color:#007161}svg{display:block;width:100%;max-height:485px;margin:2px auto}
.metrics{grid-template-columns:1fr 1fr;margin:14px 0}.metric{background:#eaf7f3;padding:12px 14px;border-radius:10px}
.metric:nth-child(2){background:#eef3fb}.metric strong{display:block;font-size:clamp(18px,2vw,24px);letter-spacing:-.4px}
table{border-collapse:separate;border-spacing:0;text-align:right;font:13px/1.6 Consolas,monospace;width:100%;white-space:nowrap}
th,td{border-bottom:1px solid #e5ecef;padding:7px 9px}th{font-weight:500;color:#4c6273;font-family:"Segoe UI","Microsoft YaHei",sans-serif;background:#f5f8fa}
td:first-child,th:first-child{text-align:left}tbody tr:last-child td{border:0}.scroll{overflow:auto;margin-top:10px}
#stations{max-height:430px}#stations th{position:sticky;top:0;z-index:1}#stations tr.sel{background:#e0f4ed;font-weight:bold}
#stations tbody tr{cursor:pointer}#stations tbody tr:hover{background:#ecf5fc}#stations button{padding:0;border:0;background:transparent;color:#006c61;font-family:inherit}
.sub{margin:17px 0 2px;border-top:1px solid #e1e9ed;padding-top:14px}footer{padding:0 4px 12px}.note{margin:10px 0 0}
@media(max-width:950px){.panes{grid-template-columns:1fr;gap:0}.controls{grid-template-columns:1fr 1fr}main{padding:16px 12px}article,section{padding:14px}}
@media(max-width:480px){.controls{grid-template-columns:1fr}.metric{padding:9px}.metrics{gap:6px}.metric strong{font-size:16px}.legend{gap:9px}}
</style></head><body><main>
<header><div><div class="kicker">HARD-EDGE LENS FEM　/　NANOPROBE NORMAL</div>
<h1>单电子轨迹 · 180° 对称发射</h1></div><div><b id="count"></b><p class="muted">后台导出　·　受控单电子扫描　·　无电流权重</p></div></header>
<section>
<div class="controls">
<label>发射半径与初始能量<select id="group"></select></label>
<label>发射环与局部极角<select id="ring"></select></label>
<label>绕光轴旋转角 A / B<select id="phi"></select></label>
<label>观察面与轴向位置<select id="plane"></select></label>
</div><nav id="shortcuts" aria-label="观察面快捷选择"></nav></section>
<div class="panes">
<article><div class="line"><h2 id="chartTitle"></h2><span class="muted" id="z"></span></div>
<svg id="plot" role="img" aria-label="相同轴向位置的横向坐标，X 向右，Y 向上" viewBox="0 0 450 424"></svg>
<div class="legend"><b class="a">● 电子 A</b><b class="b">■ 电子 B</b><b class="m">◆ 中点</b><span>＋ 机械轴</span></div>
<p class="muted note">横纵坐标等比例，切换时自动缩放。浅灰点为同一发射环上其余完整配对的落点。虚线仅连接同一截面上的 A、B 两点。</p>
</article>
<article><div class="line"><h2 id="pair"></h2><span id="ringCount" class="muted"></span></div>
<div class="metrics"><div class="metric"><small>中点偏离机械轴 · nm</small><strong class="m" id="mid"></strong></div>
<div class="metric"><small>反向后方向夹角 · mrad</small><strong class="a" id="angle"></strong></div></div>
<div class="scroll"><table><thead><tr><th>当前截面</th><th>X (nm)</th><th>Y (nm)</th></tr></thead><tbody id="coords"></tbody></table></div>
<p class="muted note">对称发射时，两条轨迹若在该截面保持中心对称，中点就位于机械轴上。方向夹角比较 A 绕光轴旋转 180° 后的方向与 B 的方向。</p>
<h2 class="sub">初始发射状态</h2><p class="muted" id="launch"></p>
<div class="scroll"><table><thead><tr><th>实验室坐标系</th><th class="a">A</th><th class="b">B</th></tr></thead><tbody id="params"></tbody></table></div>
<p class="muted note">动量按电子静质量与光速之积归一化。局部极角以针尖表面法线为基准。旋转角描述整组初始条件的旋转，离轴时可与动量方位角不同。</p>
</article></div>
<section><div class="line"><h2>沿镜柱逐站核对</h2><small>点击任一行切换观察面，所有坐标均来自实际积分节点。</small></div>
<div class="scroll" id="stations"><table><thead><tr><th>观察面</th><th>Z (mm)</th><th>A · X (nm)</th><th>A · Y (nm)</th><th>B · X (nm)</th><th>B · Y (nm)</th><th>中点偏离 (nm)</th><th>方向差 (mrad)</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<footer class="muted"><p id="ledger"></p>
<p>仅列出双侧都到达样品的电子对。零值表示在记录精度内重合。轨迹的中心对称性无法单独确定各阶像差。</p></footer>
</main><script>
'use strict';
const d=__FAN__, el=id=>document.getElementById(id), txt=(id,value)=>el(id).textContent=value;
const raw=Uint8Array.from(atob(d.xyz),c=>c.charCodeAt(0)), states=new DataView(raw.buffer);
delete d.xyz;
const groups=el('group'), rings=el('ring'), phis=el('phi'), planes=el('plane');
const all=d.ids.map((_,i)=>i), unique=items=>Array.from(new Set(items));
const family=i=>d.tags[i].slice(0,2).join('/'), ring=i=>d.tags[i][2], az=i=>d.tags[i][3];
const safe=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const num=(x,n=6)=>x===0?'0':Math.abs(x)<.001?x.toExponential(3):Number(x.toPrecision(n)).toString();
const deg=v=>num(v,6)+'°', cell=x=>'<td>'+safe(x)+'</td>';
const display=n=>({specimen:'样品上表面',gun_exit:'电子枪出口',C2_exit:'C2 出口',C2_entry:'C2 入口'}[n]||n);
const pick=(sel,items,value)=>{sel.replaceChildren(...items.map(([v,title])=>new Option(title,v)));
 if(items.some(([x])=>String(x)===String(value))) sel.value=value;};
const show=(a,b)=>'<tr>'+[a,...b.map(x=>num(x,9))].map(cell).join('')+'</tr>';
function point(i,k,j){
 const pos=((2*i+k)*d.z.length+j)*32;
 return [0,8,16,24].map(s=>states.getFloat64(pos+s,true));
}
function measure(i,j){
 const a=point(i,0,j), b=point(i,1,j);
 const m=[(a[0]+b[0])*5e8,(a[1]+b[1])*5e8];
 const cross=Math.hypot(a[2]+b[2],a[3]+b[3],a[3]*b[2]-a[2]*b[3]);
 return {a:a.slice(0,2).map(x=>x*1e9),b:b.slice(0,2).map(x=>x*1e9),m,
   distance:Math.hypot(...m),angle:1e3*Math.atan2(cross,1-a[2]*b[2]-a[3]*b[3])};
}
let current=d.ids.indexOf(320), members=[];
if(current<0) current=0;
const shortcuts=['gun_exit','C2_exit','ADL','HP2','TL22','HPC','TL21','HP1','Mini','OL_gap_entry','specimen'];
function chart(q,j){
 const dots=members.filter(i=>i!==current).flatMap(i=>{let r=measure(i,j);return [r.a,r.b]});
 let extent=Math.max(...[...dots,q.a,q.b].flat().map(Math.abs))*1.13 || 1;
 const f=10**Math.floor(Math.log10(extent)), edge=Math.ceil(4*extent/f)*f/4;
 const xy=([x,y])=>[239+165*x/edge,203-165*y/edge];
 let s='<rect x="74" y="38" width="330" height="330" fill="#f7f9fb"/>';
 for(let n=-2;n<=2;n++){
  const v=n/2*edge,[x,y]=xy([v,v]),clr=n?'#dfe8ef':'#95abb9';
  s+='<path d="M'+x+' 38v330 M74 '+y+'h330" stroke="'+clr+'"/>';
  s+='<g fill="#465e70" font-size="12"><text x="'+x+'" y="389" text-anchor="middle">'+num(v)+'</text><text x="65" y="'+(y+4)+'" text-anchor="end">'+num(v)+'</text></g>';
 }
 s+='<g fill="#3b5263" font-size="13"><text x="74" y="21">Y (nm)</text><text x="239" y="414" text-anchor="middle">X (nm)</text></g>';
 for(let p of dots){let [x,y]=xy(p);s+='<circle cx="'+x+'" cy="'+y+'" r="2.9" fill="#bbcad5"/>'}
 const [ax,ay]=xy(q.a),[bx,by]=xy(q.b),[mx,my]=xy(q.m);
 s+='<path d="M'+ax+' '+ay+'L'+bx+' '+by+'" stroke="#698495" stroke-dasharray="4 4"/>';
 s+='<g stroke="white" stroke-width="1.5"><circle cx="'+ax+'" cy="'+ay+'" r="6.4" fill="#125db8"/>';
 s+='<rect x="'+(bx-5.7)+'" y="'+(by-5.7)+'" width="11.4" height="11.4" fill="#b84313"/>';
 s+='<path transform="translate('+mx+' '+my+')" d="M0 -6L6 0 0 6 -6 0Z" fill="#007161"/></g>';
 s+='<path d="M231 203h16 M239 195v16" stroke="#172b3e" stroke-width="1.6"/>';
 el('plot').innerHTML=s;
}
function update(){
 const i=current, j=+planes.value, q=measure(i,j), id=d.ids[i], t=d.tags[i];
 txt('pair','电子对　#'+id+' / #'+(id+1));txt('ringCount','本环 '+members.length+' 对');
 txt('mid',num(q.distance,7));txt('angle',num(q.angle,7));txt('chartTitle',display(d.names[j])+' · XY');
 txt('z','Z = '+Number(d.z[j].toFixed(8))+' mm');
 el('coords').innerHTML=show('A',q.a)+show('B',q.b)+show('中点',q.m);
 txt('launch','半径 '+t[0]+' nm　·　能量 '+t[1].toFixed(2)+' eV　·　局部极角 '+deg(t[4]));
 el('params').innerHTML=['X (nm)','Y (nm)','Z (nm)','p_x / mc','p_y / mc','p_z / mc'].map((n,k)=>
   show(n,d.phase[i].map(p=>p[k]*(k<3?1e9:1)))).join('');
 chart(q,j);
 for(const btn of el('shortcuts').children)btn.classList.toggle('active',+btn.value===j);
 el('rows').innerHTML=d.names.map((name,k)=>{
   const r=measure(i,k);
   return '<tr data-index="'+k+'" class="'+(k===j?'sel':'')+'"><td><button>'+safe(display(name))+'</button></td>'+
      cell(Number(d.z[k].toFixed(8)))+[...r.a,...r.b,r.distance,r.angle].map(x=>cell(num(x,7))).join('')+'</tr>';
 }).join('');
 const pane=el('stations'), row=pane.querySelector('.sel');
 pane.scrollTop+=row.getBoundingClientRect().top-pane.getBoundingClientRect().top-pane.clientHeight/2;
}
function chooseRing(){
 members=all.filter(i=>family(i)===groups.value&&ring(i)===+rings.value);
 pick(phis,members.map(i=>[az(i),deg(az(i)*11.25)+' / '+deg(az(i)*11.25+180)]),az(current));
 current=members.find(i=>az(i)===+phis.value); update();
}
function chooseFamily(){
 const matches=all.filter(i=>family(i)===groups.value);
 pick(rings,unique(matches.map(ring)).map(k=>[k,'#'+(k+1)+'　'+deg(d.tags[matches.find(i=>ring(i)===k)][4])]),ring(current));chooseRing();
}
function go(j){planes.value=j;update()}
pick(groups,unique(all.map(family)).map(f=>[f,f.split('/')[0]+' nm　·　'+Number(f.split('/')[1]).toFixed(2)+' eV']),family(current));
pick(planes,d.names.map((n,i)=>[i,display(n)+'　'+Number(d.z[i].toFixed(5))+' mm']),d.names.length-1);
for(let n of shortcuts){let j=d.names.indexOf(n); if(j<0)continue;
 let b=document.createElement('button');b.value=j;b.textContent=display(n);b.onclick=()=>go(j);el('shortcuts').append(b)}
groups.onchange=chooseFamily;rings.onchange=chooseRing;phis.onchange=()=>{current=members.find(i=>az(i)===+phis.value);update()};
planes.onchange=update;el('rows').onclick=e=>{let r=e.target.closest('tr');if(r)go(r.dataset.index)};
txt('count',all.length.toLocaleString()+' 对完整轨迹　·　'+d.z.length+' 个记录面');
txt('ledger','共发射 '+d.launched+' 个电子，含 1 个独立轴上参考。通过 C2 共 '+d.passed+' 个，到达样品 '+d.arrived+' 个，其中轴上参考 '+d.ref+' 个，单侧到达 '+d.single+' 对。场标识 '+d.field+'。');
chooseFamily();
</script></body></html>"""
