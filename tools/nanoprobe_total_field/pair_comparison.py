"""Export matching before/after records from the current FEM verification run."""
import base64
import json
from pathlib import Path

import numpy as np


def generate(before, after, destination):
    """Build a standalone, same-scale, equal-pair view of the two fresh fans."""
    shared, runs, fields = {}, {}, {}
    for mode, gun, column in (("fine", .0625, 4), ("native", .5, 1)):
        runs[mode] = []
        for side, directory in enumerate((before, after)):
            with np.load(Path(directory) / f"{mode}-planes.npz", allow_pickle=False) as data:
                if float(data["gun_scale"]) != gun or int(data["splits"]) != column:
                    raise ValueError("Unexpected integration settings")
                if not shared:
                    shared = {k: data[k] for k in ("tags", "phase", "names", "z_mm", "azimuth_offset_deg")}
                else:
                    for key, original in shared.items():
                        np.testing.assert_array_equal(data[key], original)
                field = str(data["field"])
                if fields.setdefault(side, field) != field:
                    raise ValueError("Integration runs used different field definitions")
                passed, arrived = data["passed"], data["arrived"]
                if not passed.all() or not arrived.all():
                    raise ValueError("This comparison requires entirely transmitted test rings")
                rows = data["states"][:-1, :, :4].astype("<f8", order="C")
                if rows.shape != (640, len(shared["names"]), 4) or not np.isfinite(rows).all():
                    raise ValueError("Incomplete station records")
                runs[mode].append(base64.b64encode(rows.tobytes()).decode("ascii"))
    tags, phase, names = (shared[k] for k in ("tags", "phase", "names"))
    z = shared["z_mm"]
    offset = float(shared["azimuth_offset_deg"])
    if (tags.shape != (641, 6) or phase.shape != (641, 6) or tags[-1, 2] != -1
            or names[-1] != "specimen" or not np.all(np.diff(z) > 0) or offset != 5.625):
        raise ValueError("Expected the interleaved verification fan and ordered observation planes")
    np.testing.assert_array_equal(phase[1:-1:2], phase[:-1:2]*[-1, -1, 1, -1, -1, 1])
    np.testing.assert_array_equal(tags[:-1:2, 2], np.repeat(np.arange(20), 16))
    np.testing.assert_array_equal(tags[:-1:2, 3], np.tile(np.arange(16), 20))
    np.testing.assert_array_equal(tags[1:-1:2, 3], tags[:-1:2, 3]+16)
    # The diagnostic fan also includes outer rings lost at C2. Only compare
    # its common, transmitted IDs. The two staggered validation fans above
    # must remain separate from those exact diagnostic conditions.
    original = {}
    runs["pair"] = []
    for side, directory in enumerate((before, after)):
        with np.load(Path(directory)/"pair-planes.npz", allow_pickle=False) as data:
            if (str(data["field"]) != fields[side] or int(data["splits"]) != 1
                    or float(data["gun_scale"]) != .5 or float(data["azimuth_offset_deg"]) != 0.):
                raise ValueError("Expected original launch grid at native steps")
            for key in ("names", "z_mm"):
                np.testing.assert_array_equal(data[key], shared[key])
            for key in ("tags", "phase", "passed", "arrived"):
                np.testing.assert_array_equal(data[key], original.setdefault(key, data[key]))
            n_launch = len(original["phase"])
            n_pass = int(np.count_nonzero(original["arrived"][:-1]))
            if n_pass < 32 or n_pass % 32 or n_pass >= n_launch:
                raise ValueError("The viewer requires whole transmitted rings")
            for key in ("passed", "arrived"):
                np.testing.assert_array_equal(original[key], np.r_[np.arange(n_launch-1) < n_pass, True])
            states = data["states"][:n_pass, :, :4].astype("<f8", order="C")
            if states.shape != (n_pass, len(names), 4) or not np.isfinite(states).all():
                raise ValueError("Missing original diagnostic trajectory")
            runs["pair"].append(base64.b64encode(states.tobytes()).decode("ascii"))
    np.testing.assert_array_equal(original["phase"][1:n_pass:2], original["phase"][:n_pass:2]*[-1,-1,1,-1,-1,1])
    np.testing.assert_array_equal(original["tags"][:n_pass:2, 2], np.repeat(np.arange(n_pass//32), 16))
    np.testing.assert_array_equal(original["tags"][:n_pass:2, 3], np.tile(np.arange(16), n_pass//32))
    np.testing.assert_array_equal(original["tags"][1:n_pass:2, 3], original["tags"][:n_pass:2, 3]+16)
    payload = dict(runs=runs, fields=list(fields.values()), tags=tags[:-1:2].tolist(),
                   phase=phase[:-1].tolist(), offset=offset, z=z.tolist(), names=names.tolist(),
                   exact=dict(tags=original["tags"][:n_pass:2].tolist(), phase=original["phase"][:n_pass].tolist()))
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    with Path(destination).open("x", encoding="utf8") as output:
        output.write(_PAGE.replace("__N_LAUNCH__", str(n_launch)).replace(
            "__N_SAMPLE__", str(n_pass+1)).replace("__N_PAIRS__", str(n_pass//2)).replace("__PAIRS__", raw))


_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>FEM 单电子 · 调校前后对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eff3f6;color:#183346;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1170px;margin:auto;padding:26px 24px 44px}header,.row,nav,.legend{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header,.row{justify-content:space-between}header{margin-bottom:16px}h1,h2,p{margin:0}h1{font-size:clamp(21px,3vw,30px);line-height:1.35}h2{font-size:17px}
.eyebrow{font:700 12px/2 "Segoe UI",sans-serif;letter-spacing:1.3px;color:#007568}.hint,small,summary{font-size:13px;color:#536c7c}
section,article{border:1px solid #dbe5eb;background:white;padding:16px 18px;border-radius:14px;margin-bottom:14px;min-width:0}
.options,.plots,.scores{display:grid;gap:12px}.options{grid-template-columns:1fr 1fr 1fr 1.28fr}.plots,.scores{grid-template-columns:repeat(2,minmax(0,1fr))}
select,button{font:inherit;color:inherit;cursor:pointer;border:1px solid #bacbd5;background:white;padding:5px 9px;border-radius:7px}
label,button{font-size:13px;font-weight:600}select{width:100%;display:block;margin-top:4px;height:38px}button:hover,select:hover{border-color:#16716d}
button.active{color:#fff;background:#016b62;border-color:#016b62}nav{gap:6px;margin-top:12px}
.legend{gap:14px;font-size:13px}.a,.before{color:#135eb4}.b{color:#be4814}.mid,.after{color:#017365}
.scores{margin:10px 0 3px}.scores div{background:#f2f6f9;border-radius:9px;padding:9px 11px}.scores strong{display:block;font-size:clamp(16px,1.9vw,22px)}
.scores .main{background:#e9f7f4}.scores small{display:block}svg{display:block;margin:auto;width:100%;max-height:432px}
table{width:100%;border-collapse:separate;border-spacing:0;text-align:right;white-space:nowrap;font:13px/1.6 Consolas,monospace}
td,th{padding:6px;border-bottom:1px solid #e5ecf1}td:first-child,th:first-child{text-align:left}
th{background:#f4f7f9;font:500 13px "Segoe UI","Microsoft YaHei",sans-serif;color:#445c6d;padding:9px 6px}
.scroll{overflow:auto;margin-top:8px}#stations{max-height:428px}#stations th{position:sticky;z-index:1;top:0}
#stations tr.sel{background:#ddf4ed;font-weight:bold}#stations tbody tr:hover{background:#edf5ff}#stations tbody tr{cursor:pointer}
#stations button{border:0;padding:0;background:transparent;color:#17605b}details{margin-top:11px;border-top:1px solid #e3eaf0;padding-top:8px}summary{cursor:pointer}
.mt{margin-top:10px}footer{padding:0 4px}input{accent-color:#006e62;vertical-align:middle}#summary{font-size:15px;font-weight:600}
@media(max-width:930px){.options{grid-template-columns:repeat(2,minmax(0,1fr))}.plots{grid-template-columns:1fr;gap:0}main{padding:15px 12px}article,section{padding:13px}}
@media(max-width:490px){.options{grid-template-columns:1fr}.scores{gap:6px}.scores div{padding:7px}.legend{gap:9px}}
</style></head><body><main>
<header><div><div class="eyebrow">HARD-EDGE LENS FEM　/　NANOPROBE NORMAL</div>
<h1>单电子轨迹 · 调校前后对照</h1></div><div><b id="count"></b><p class="hint">后台导出　·　受控发射　·　按电子对等权统计</p></div></header>
<section>
<div class="options">
<label>发射条件与积分步长<select id="mode"><option value="fine">错角验证 · 枪 1/8，镜柱 1/4</option><option value="native">错角验证 · 原步长</option><option value="pair">原发射角 · 原步长</option></select></label>
<label>发射环与极角<select id="ring"></select></label>
<label>方位角 A / B<select id="az"></select></label>
<label>观察面与轴向位置<select id="station"></select></label></div>
<nav id="nav" aria-label="常用截面"></nav>
<div class="row mt"><div class="legend"><label><input type="checkbox" id="all" checked> 全部发射环</label><label><input type="checkbox" id="zoom"> 只看中点</label></div>
<span id="launch" class="hint"></span></div>
<details><summary>查看这对电子的发射位置与初始动量</summary><div class="scroll"><table>
<thead><tr><th>电子</th><th>X (nm)</th><th>Y (nm)</th><th>Z (nm)</th><th>p<sub>x</sub> / mc</th><th>p<sub>y</sub> / mc</th><th>p<sub>z</sub> / mc</th></tr></thead>
<tbody id="initial"></tbody></table></div></details></section>
<section><div class="row"><span id="summary" aria-live="polite"></span><div class="legend" id="legend"></div></div>
<p class="hint mt" id="description"></p></section>
<div class="plots" id="plots"></div>
<section><div class="row"><h2>沿镜柱的中点偏离</h2><small id="scope"></small></div>
<p class="hint mt">同一截面上取两点坐标的平均值，计算中点到机械轴的距离。中点越靠近零，位置越接近中心对称。点击行可切换截面。</p>
<div id="stations" class="scroll"><table><thead><tr><th>观察面</th><th>Z (mm)</th><th class="before">本对 · 前 (nm)</th><th class="after">本对 · 后 (nm)</th>
<th class="before">中点 RMS · 前 (nm)</th><th class="after">中点 RMS · 后 (nm)</th></tr></thead>
<tbody id="rows"></tbody></table></div></section>
<footer class="hint"><p>错角验证每组发射 641 个电子，全部通过 C2 并到达样品，展示 320 对。原发射角每组发射 __N_LAUNCH__ 个，__N_SAMPLE__ 个到达样品，展示 __N_PAIRS__ 对。轴上参考电子另计。每次切换观察面自动调整坐标，左右图始终同尺度。</p>
<p>电子编号仅在各自的发射角组合内有效。</p>
<p>各对初始横向位置和动量绕机械轴旋转 180°，能量与轴向动量保持相同。偏离量为几何追迹结果，不代表波动探针尺寸。</p>
<p id="identity"></p></footer></main>
<script>
'use strict';
const d=__PAIRS__;
const $=id=>document.getElementById(id), put=(id,t)=>$(id).textContent=t;
const fmt=(v,n=6)=>v===0?'0':Math.abs(v)<1e-3?v.toExponential(3):String(Number(v.toPrecision(n)));
const plane=n=>({gun_exit:'电子枪出口',C2_entry:'C2 入口',C2_exit:'C2 出口',OL_gap_entry:'物镜间隙入口',specimen:'样品上表面'}[n]||n);
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const cell=x=>'<td>'+escape(x)+'</td>';
let pairList=[];
const rows=d.z.length;
for(const m of Object.keys(d.runs)){
 d.runs[m]=d.runs[m].map(text=>new DataView(Uint8Array.from(atob(text),s=>s.charCodeAt(0)).buffer));
}
function measure(view,i,j){
 const offset=(i*2*rows+j)*32;
 const read=(k,h)=>view.getFloat64(offset+k*rows*32+h*8,true);
 const a=[read(0,0),read(0,1)],b=[read(1,0),read(1,1)];
 const m=[(a[0]+b[0])*5e8,(a[1]+b[1])*5e8];
 const tx=read(0,2),ty=read(0,3),ux=read(1,2),uy=read(1,3);
 return {a:a.map(v=>v*1e9),b:b.map(v=>v*1e9),m,dist:Math.hypot(...m),
   angle:1e3*Math.atan2(Math.hypot(tx+ux,ty+uy,ty*ux-tx*uy),1-tx*ux-ty*uy)};
}
function panel(k){
 const box=document.createElement('article');
 box.innerHTML='<div class="row"><h2 class="'+(k?'after':'before')+'">'+(k?'调校后':'调校前')+'</h2><small id="label'+k+'"></small></div>'+
   '<div class="scores"><div><small>本对中点偏离 (nm)</small><strong id="single'+k+'"></strong></div>'+
   '<div class="main"><small>中点偏离 RMS (nm)</small><strong class="mid" id="rms'+k+'"></strong></div></div>'+
   '<svg id="svg'+k+'" viewBox="0 0 470 416" role="img" aria-label="等比例横向坐标"></svg>'+
   '<div class="scroll"><table><thead><tr><th>位置</th><th>X (nm)</th><th>Y (nm)</th></tr></thead><tbody id="xy'+k+'"></tbody></table></div>'+
   '<p class="hint mt" id="angle'+k+'"></p>';
 $('plots').append(box);
}
function draw(k,here,cloud,edge,zoom){
 const project=([x,y])=>[249+164*x/edge,201-164*y/edge];
 let svg='<rect x="85" y="37" width="328" height="328" fill="#f7fafc"/>';
 for(let n=-2;n<=2;n++){
   const v=n*edge/2,[x,y]=project([v,v]);
   svg+='<path d="M'+x+' 37v328 M85 '+y+'h328" stroke="'+(n?'#dce5ec':'#98b0bf')+'"/>';
   svg+='<g fill="#435c70" font-size="12"><text x="'+x+'" y="384" text-anchor="middle">'+fmt(v,4)+'</text><text x="77" y="'+(y+4)+'" text-anchor="end">'+fmt(v,4)+'</text></g>';
 }
 svg+='<g fill="#365267" font-size="13"><text x="85" y="22">Y (nm)</text><text x="249" y="408" text-anchor="middle">X (nm)</text></g>';
 for(const p of cloud){const [x,y]=project(p);svg+='<circle cx="'+x+'" cy="'+y+'" r="2.35" fill="#718da5" opacity=".48"/>'}
 const [ax,ay]=project(here.a),[bx,by]=project(here.b),[mx,my]=project(here.m);
 if(!zoom){
   svg+='<path d="M'+ax+' '+ay+'L'+bx+' '+by+'" stroke="#55748a" stroke-dasharray="4 4"/>';
   svg+='<circle cx="'+ax+'" cy="'+ay+'" r="6" fill="#135eb4" stroke="white" stroke-width="1.5"/>';
   svg+='<rect x="'+(bx-5.4)+'" y="'+(by-5.4)+'" width="10.8" height="10.8" fill="#be4814" stroke="white" stroke-width="1.5"/>';
 }
 svg+='<path transform="translate('+mx+' '+my+')" d="M0 -6L6 0 0 6 -6 0Z" fill="#017365" stroke="white" stroke-width="1.5"/>';
 svg+='<path d="M241 201h16 M249 193v16" stroke="#163043" stroke-width="1.5"/>';
 $('svg'+k).innerHTML=svg;
 put('single'+k,fmt(here.dist,8));
 put('angle'+k,'A 绕轴旋转 180° 后与 B 的方向夹角　'+fmt(here.angle,7)+' mrad');
 $('xy'+k).innerHTML=[['A',here.a],['B',here.b],['中点',here.m]].map(([key,p])=>'<tr>'+cell(key)+p.map(v=>cell(fmt(v,9))).join('')+'</tr>').join('');
}
function update(){
 const ring=+$('ring').value,j=+$('station').value,i=ring*16+(+$('az').value),tag=d.tags[i];
 const zoom=$('zoom').checked, views=d.runs[$('mode').value];
 const ids=pairList.filter(k=>$('all').checked||d.tags[k][2]===ring);
 const scope=($('all').checked?'全部发射环':'第 '+(ring+1)+' 环')+' · '+ids.length+' 对';
 const here=views.map(v=>measure(v,i,j));
 const points=p=>zoom?[p.m]:[p.a,p.b];
 const clouds=views.map(v=>ids.filter(k=>k!==i).flatMap(k=>points(measure(v,k,j))));
 const limit=Math.max(...clouds.flat(2).map(Math.abs),...here.flatMap(points).flat().map(Math.abs));
 const factor=limit?10**Math.floor(Math.log10(limit)):1;
 const edge=limit?Math.ceil(4*limit*1.12/factor)*factor/4:1;
 const stationStats=d.names.map((_,q)=>views.map(v=>{
   let sum=0;for(const k of ids)sum+=measure(v,k,q).dist**2;
   return {selected:measure(v,i,q).dist,rms:Math.sqrt(sum/ids.length)};
 }));
 for(let k=0;k<2;k++){
   draw(k,here[k],clouds[k],edge,zoom);
   put('label'+k,scope);put('rms'+k,fmt(stationStats[j][k].rms,8));
 }
 put('scope',scope);
 put('summary',plane(d.names[j])+'　·　Z = '+Number(d.z[j].toFixed(8))+' mm');
 $('legend').innerHTML=(zoom?'':'<b class="a">● 电子 A</b><b class="b">■ 电子 B</b>')+'<b class="mid">◆ 本对中点</b><b>＋ 机械轴</b>';
 put('launch',($('mode').value==='pair'?'原发射角 #':'错角验证 #')+(2*i)+' / #'+(2*i+1)+'　·　半径 '+tag[0]+' nm　·　初始动能 '+tag[1].toFixed(2)+' eV');
 put('description',zoom?'灰点为其余电子对的中点。接近数值精度的微小偏离也会被放大，请同时查看数值。':'灰点为其余电子的落点。虚线连接同一截面的两个落点。取消勾选「全部发射环」可单看所选环。');
 $('initial').innerHTML=[0,1].map(k=>'<tr>'+cell(k?'B':'A')+d.phase[2*i+k].map((v,h)=>cell(fmt(h<3?v*1e9:v,9))).join('')+'</tr>').join('');
 for(const btn of $('nav').children)btn.classList.toggle('active',+btn.value===j);
 $('rows').innerHTML=stationStats.map(([pre,post],q)=>'<tr data-index="'+q+'" class="'+(j===q?'sel':'')+'"><td><button>'+escape(plane(d.names[q]))+'</button></td>'+
   cell(Number(d.z[q].toFixed(8)))+[pre.selected,post.selected,pre.rms,post.rms].map(v=>cell(fmt(v,7))).join('')+'</tr>').join('');
 const pane=$('stations'),line=pane.querySelector('.sel');
 pane.scrollTop+=line.getBoundingClientRect().top-pane.getBoundingClientRect().top-pane.clientHeight/2;
}
function select(j){$('station').value=j;update()}
const staggered={tags:d.tags,phase:d.phase};
function setAngles(){
 const orig=$('mode').value==='pair',oldRing=$('ring').value||'10',oldAz=$('az').value||'0';
 Object.assign(d,orig?d.exact:staggered);
 pairList=d.tags.map((_,i)=>i);
 put('count',pairList.length+' 对电子　·　'+rows+' 个观察面');
 $('ring').replaceChildren();$('az').replaceChildren();
 for(let i=0;i<d.tags.length/16;i++)$('ring').append(new Option('#'+(i+1)+'　'+fmt(d.tags[16*i][4])+'°',i));
 for(let i=0;i<16;i++){const a=(orig?0:d.offset)+i*11.25;$('az').append(new Option(a+'° / '+(a+180)+'°',i))}
 $('ring').value=String(Math.min(+oldRing,d.tags.length/16-1));$('az').value=oldAz;
}
d.names.forEach((name,i)=>$('station').append(new Option(plane(name)+'　'+Number(d.z[i].toFixed(5))+' mm',i)));
for(const n of ['gun_exit','C2_exit','ADL','HP2','TL22','HPC','TL21','HP1','Mini','OL_gap_entry','specimen']){
 const j=d.names.indexOf(n);if(j<0)continue;
 const btn=document.createElement('button');btn.value=j;btn.textContent=plane(n);btn.onclick=()=>select(j);$('nav').append(btn);
}
for(const id of ['ring','az','station','zoom','all'])$(id).onchange=update;
$('mode').onchange=()=>{setAngles();update()};
$('rows').onclick=e=>{const row=e.target.closest('tr');if(row)select(+row.dataset.index)};
put('identity','场标识　调校前 '+d.fields[0].slice(0,12)+'　/　调校后 '+d.fields[1].slice(0,12));
panel(0);panel(1);$('mode').value='fine';setAngles();select(rows-1);
</script></body></html>
"""
