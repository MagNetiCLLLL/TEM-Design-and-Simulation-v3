"""Offline, equal-scale meridional drawing of the two condenser assemblies."""
from __future__ import annotations

import json
from math import isfinite


def _part(solid):
    if solid.shape["kind"] != "revolve":
        raise ValueError(f"Expected a revolved condenser section for {solid.key}")
    points = [(float(z), float(r)) for z, r in solid.shape["section_zr_mm"]]
    if len(points) < 3 or any(not (isfinite(z) and isfinite(r) and r >= 0) for z, r in points):
        raise ValueError(f"Invalid meridional coordinates for {solid.key}")
    return dict(key=solid.key, name=solid.region, material=solid.material, note=solid.note, points=points)


def render_html(cases, *, dual_gap=False):
    """Return one self-contained page. The source solids use local (z, r) in mm."""
    data = {}
    design = "split_return" if dual_gap else "split"
    for name in ("installed", design):
        parts = [_part(solid) for solid in cases[name]]
        if not parts or len({part["key"] for part in parts}) != len(parts):
            raise ValueError(f"Expected a nonempty {name} assembly with unique part keys")
        data[name] = parts
    # Avoid closing the script element if a CAD label contains HTML.
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    if dual_gap:
        base = "tecnai&#x6781;&#x9774; · one gap"
        option = "B · Dual-gap"
        links = ('<a href="C1-C2-B.step" download>Download B STEP</a>'
                 '<a href="C1-C2-tecnai.step" download>Download tecnai STEP</a>'
                 '<a href="C1-C2-cad.json" download>CAD verification</a>')
        note = ("B uses the same steel sections as the linear FEM. The tecnai label identifies "
                "the original model. Both designs are engineering reconstructions.")
    else:
        base, option = "Installed · one gap", "Candidate · two gaps"
        links = ('<a href="C1-C2.step" download>Download candidate STEP</a>'
                 '<a href="C1-C2.json" download>Download verification data</a>')
        note = "This mechanical concept does not establish manufacturing tolerances or optical performance."
    return (_PAGE.replace("{{BASE}}", base).replace("{{DESIGN}}", design)
            .replace("{{OPTION}}", option).replace("{{LINKS}}", links)
            .replace("{{NOTE}}", note).replace("{{CASES}}", encoded))


def render_sheet(cases, margins, path):
    """Draw the frozen half-sections and two enhanced details from the same polygons as STEP."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon, Rectangle

    ink, teal = "#153549", "#006c66"
    palette = {"soft_magnetic": ("Magnetic iron", "#6c88a8"),
               "nonmagnetic_housing": ("Nonmagnetic parts", "#becdd7"),
               "copper_winding": ("Winding pack", "#eca96a"),
               "insulator": ("Insulator", "#f8db88"), "vacuum_tube": ("Vacuum liner", "#385169")}
    fig = Figure(figsize=(14, 9.2), dpi=144, facecolor="white")
    FigureCanvasAgg(fig)
    def label(x, y, text, size=10, color=ink, weight="normal"):
        fig.text(x, y, text, fontsize=size, color=color, weight=weight, va="center")
    def section(items, rect, z_range, r_range):
        ax = fig.add_axes(rect, aspect="equal", facecolor="#f5f8fb")
        ax.set(xlim=z_range, ylim=r_range)
        for part in items:
            points = part.shape["section_zr_mm"]
            ax.add_patch(Polygon(points, facecolor=palette[part.material][1], edgecolor=ink, linewidth=.54))
        ax.tick_params(labelsize=8, colors="#4e6576", length=2.5)
        for side in ax.spines.values():
            side.set_color("#597586")
        return ax

    label(.05, .949, "C1 / C2    Condenser cartridge", 21, weight="bold")
    label(.653, .949, "Axial half-sections  /  dimensions in mm  /  beam travels right", 10, teal)
    for x, (name, color) in zip((.05, .215, .41, .57, .702), palette.values()):
        fig.add_artist(Rectangle((x, .891), .016, .016, transform=fig.transFigure,
                                 facecolor=color, edgecolor=ink, lw=.4))
        label(x+.023, .899, name)
    label(.864, .899, "Local z and r", color=teal)

    for b, key, title, gaps in ((.536, "installed", "Installed    /    shared gap", [(90, 110)]),
                                (.130, "split", "Candidate    /    two gaps", [(40, 60), (190, 210)])):
        label(.05, b+.326, title, 14, weight="bold")
        size = margins["tube_radial_nominal" if key == "split" else "installed_tube_radial_nominal"]
        label(.402, b+.326, f"Nominal radial clearance at liner    {size:.2f} mm", color=teal)
        ax = section(cases[key], [.05, b, .635, .290], (0, 300), (0, 90))
        ax.set_yticks([0, 30, 60, 90])
        ax.set_xticks(range(0, 301, 50))
        ax.set_xlabel("z", fontsize=10, loc="right", labelpad=-9)
        ax.xaxis.set_label_coords(1.036, -.019)
        ax.set_ylabel("r", fontsize=10, rotation=0, labelpad=7)
        for z, coil in ((50, "C1"), (200, "C2")):
            ax.text(z, 63, coil, ha="center", va="center", fontsize=13, weight="bold", color=ink)
        for lo, hi in gaps:
            ax.annotate("", xy=(hi, 16), xytext=(lo, 16),
                        arrowprops=dict(arrowstyle="|-|", color=teal, lw=1.1, shrinkA=0, shrinkB=0))
            ax.text((lo+hi)/2, 24, f"{lo}–{hi}", ha="center", va="center", color=teal,
                    fontsize=9, weight="bold", bbox=dict(boxstyle="round,pad=.18", fc="white", ec="none"))

    for b, start, title, note in (
        (.536, 34, "A    Spacer register", f"Min. axial lip relief     {margins['lip_axial_relief_min']:.3f} mm"),
        (.130, 289, "B    Outlet stop", f"Radial reserve           {margins['outlet_radial_remaining']:.3f} mm"),
    ):
        label(.74, b+.326, title, 13, weight="bold")
        label(.74, b+.287, "Candidate detail", 10, teal)
        ax = section(cases["split"], [.74, b+.049, .219, .213], (start, start+12), (39, 46.5))
        ax.set_xticks([start+1, start+6, start+11])
        ax.set_yticks([40, 42, 44, 46])
        label(.74, b, note, 10, teal)
    label(.05, .046, "Design study   /   Both views use equal axial and radial scales. Detail margins use assumed tolerances. No thermal or preload allowance.", 10)
    fig.savefig(path, format="png")


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C1 / C2 · Condenser cartridge</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#eef2f4;color:#162f42;font:14px/1.46 "Segoe UI",system-ui,sans-serif}
main{max-width:1540px;margin:auto;padding:clamp(12px,2.5vw,36px)}
header,.bar,.tools,.legend,.foot,.row{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.bar,.foot,.row{justify-content:space-between}
header{margin-bottom:20px}
h1,h2,p{margin:0}
h1{font-size:clamp(24px,3vw,34px);letter-spacing:-.035em;font-weight:650}
h2{font-size:16px;line-height:1.3;font-weight:650}
.tag{font-size:11px;letter-spacing:.15em;text-transform:uppercase;color:#10645f;font-weight:700}
.muted,.foot,small{color:#526777;font-size:12px}
.switch,.tools{display:flex;gap:4px}
.switch{background:#dce5e9;border-radius:10px;padding:4px}
button{font:inherit;font-weight:600;color:inherit;border:0;border-radius:6px;background:transparent;cursor:pointer;padding:8px 12px}
button:hover{background:#e3ebee}
button:focus-visible,svg:focus-visible{outline:3px solid #137eac;outline-offset:-3px}
.switch button[aria-pressed=true]{color:white;background:#163a4b}
.tools button{background:#edf2f4;font-size:13px;min-width:32px;padding:6px 9px}
.tools button:hover{background:#d7e6ec}
.workspace{display:grid;grid-template-columns:minmax(0,1fr) minmax(282px,25%);gap:16px}
.sheet,aside{background:#fff;border-radius:14px;border:1px solid #d7e1e6;overflow:hidden}
.bar,.legend,.foot,section{padding:15px 18px}
.bar,.foot,section{border-bottom:1px solid #e2e9ed}
.foot{padding-top:5px}
.legend{font-size:12px;gap:9px 17px}
.legend span{display:inline-flex;align-items:center;gap:6px}
i{width:11px;height:11px;display:inline-block;flex:none;border-radius:2px;border:1px solid #163a4b38}
svg{display:block;width:100%;touch-action:none;cursor:grab;user-select:none}
svg:active{cursor:grabbing}
svg text{fill:#496375;font-size:3.8px;pointer-events:none}
svg .gap{fill:#016b61;font-weight:700;font-size:4.2px}
polygon{stroke:#243f54;stroke-width:.55;vector-effect:non-scaling-stroke;cursor:pointer}
polygon.on{stroke:#004d47;stroke-width:1.7;fill:#46d5be}
polygon:hover{filter:brightness(1.09)}
aside{display:flex;flex-direction:column}
#name{margin:6px 0 2px;font-size:19px;overflow-wrap:anywhere}
dl{display:grid;grid-template-columns:auto auto;gap:6px;margin:15px 0;font-size:13px}
dd{margin:0;text-align:right;font-weight:600}
dd,output,.count{font-variant-numeric:tabular-nums}
#note{max-height:7.5em;overflow:auto;overflow-wrap:anywhere}
.row{padding:14px 18px 5px}
#list{flex:1 1 0;overflow:auto;min-height:200px;padding:4px 9px 10px}
#list button{display:flex;align-items:center;gap:9px;width:100%;text-align:left;font-size:13px;font-weight:500;padding:9px}
#list button[aria-pressed=true]{background:#d9f6ef;color:#004d47;font-weight:650}
.count{font-size:11px;color:#526777}
footer{margin-top:14px;font-size:12px;color:#526777}
footer a{color:#00695e;font-weight:600;margin-right:16px}
@media(max-width:920px){.workspace{grid-template-columns:1fr}aside{display:grid;grid-template-columns:1fr 1fr}
section{grid-row:1 / 3}#list{max-height:310px}}
@media(max-width:600px){aside{display:flex}.bar,.foot,.legend{padding:10px 12px}#list{flex-basis:250px}}
</style></head><body><main>
<header><div><p class="tag">TEM &nbsp; / &nbsp; C1 + C2 &nbsp; / &nbsp; Mechanical study</p>
<h1>Condenser cartridge</h1></div>
<div class="switch" role="group" aria-label="Assembly">
<button id="installed">{{BASE}}</button><button id="{{DESIGN}}">{{OPTION}}</button>
</div></header>
<div class="workspace"><div class="sheet">
<div class="bar"><div><h2>Longitudinal section</h2><small>Beam direction → &nbsp; · &nbsp; Local coordinates in mm</small></div>
<div class="tools"><button id="smaller" aria-label="Zoom out">−</button><button id="larger" aria-label="Zoom in">+</button>
<button id="fit">Fit part</button><button id="reset">Full view</button></div></div>
<svg id="drawing" xmlns="http://www.w3.org/2000/svg" viewBox="-21 -117 330 226" tabindex="0"
 role="img" aria-label="Axial section with part selection. Use the part list for keyboard access, arrows to pan and plus or minus to zoom.">
<defs><clipPath id="frame"><rect x="-1" y="-91" width="302" height="182"/></clipPath>
<pattern id="turns" width="3.5" height="3.5" patternUnits="userSpaceOnUse" patternTransform="rotate(35)">
<rect width="3.5" height="3.5" fill="#e9a567"/><path d="M0 0V3.5" stroke="#b7662e" stroke-width=".65"/>
</pattern></defs>
<rect x="-1" y="-91" width="302" height="182" fill="#f9fbfc" stroke="#cad8df" stroke-width=".25"/>
<g id="guides"></g>
<g clip-path="url(#frame)"><g id="parts"></g></g>
</svg>
<div class="foot"><span>Scroll to zoom · Drag to pan · Select a part to inspect it</span><output id="pointer"></output></div>
<div class="legend" id="legend"></div>
</div><aside>
<section aria-live="polite"><p class="tag">Selected part</p><h2 id="name"></h2><p id="material" class="muted"></p>
<dl><dt>Axial range</dt><dd id="range"></dd><dt>Length</dt><dd id="length"></dd>
<dt>Minimum ID</dt><dd id="inner"></dd><dt>Maximum OD</dt><dd id="outer"></dd></dl>
<p id="note" class="muted"></p></section>
<div class="row"><h2>Parts</h2><small id="count"></small></div>
<div id="list" role="group" aria-label="Select an assembly part"></div>
</aside></div>
<footer><p>{{LINKS}}</p>
Equal axial and radial scales. Gap dimensions refer to pole faces. Colours indicate material groups.
{{NOTE}}</footer>
<noscript>Enable JavaScript to view the two sections in this standalone file.</noscript>
</main>
<script id="cases" type="application/json">{{CASES}}</script>
<script>
"use strict";
const el=id=>document.getElementById(id), svg=el("drawing"), data=JSON.parse(el("cases").textContent);
const palette={soft_magnetic:["Soft magnetic","#627f9f"],copper_winding:["Winding pack","#e9a567"],
  nonmagnetic_housing:["Nonmagnetic structure","#b5c3cd"],insulator:["Insulator","#f4da8d"],vacuum_tube:["Vacuum tube","#39516a"]};
const material=p=>palette[p.material] || [p.material,"#bec8d1"];
function faceGaps(assembly,keys){
  const parts=keys.map(k=>assembly.find(p=>p.key===k));
  if(parts.some(p=>!p)) return [];
  const stations=parts.map(p=>p.points.map(([z])=>z));
  return stations.slice(1).map((zs,i)=>[Math.max(...stations[i]),Math.min(...zs)]);
}
const alternative="{{DESIGN}}";
const gaps={installed:faceGaps(data.installed,["pole1","pole2"]),
  [alternative]:alternative==="split_return" ?
    [1,2].flatMap(i=>faceGaps(data[alternative],["pole"+i+"_entry","pole"+i+"_exit"])) :
    faceGaps(data[alternative],["core1","core2","core3"])};
const fmt=v=>String(+v.toFixed(5));
let mode, rows, selected, side=-1, scale=1, dx=0, dy=0, drag;
function swatch(colour){
  const item=document.createElement("i"); item.style.background=colour; return item;
}
function shape(parent,type,attrs,value){
  const item=document.createElementNS(svg.namespaceURI,type);
  for(const [key,v] of Object.entries(attrs)) item.setAttribute(key,v);
  if(value!==undefined) item.textContent=value;
  parent.append(item); return item;
}
function select(index,reveal=false){
  selected=index;
  const p=rows[index], [a,b,c,d]=p.bounds;
  el("name").textContent=p.name;
  el("material").textContent=material(p)[0];
  el("note").textContent=p.note;
  el("range").textContent=fmt(a)+" – "+fmt(b)+" mm";
  el("length").textContent=fmt(b-a)+" mm";
  el("inner").textContent=fmt(c*2)+" mm";
  el("outer").textContent=fmt(d*2)+" mm";
  rows.forEach((part,i)=>{
    part.button.setAttribute("aria-pressed",String(index===i));
    part.polygons.forEach(node=>node.classList.toggle("on",index===i));
  });
  if(reveal){
    const box=el("list"), y=p.button.getBoundingClientRect().top-box.getBoundingClientRect().top;
    if(y<0 || y+p.button.offsetHeight>box.clientHeight) box.scrollTop+=y-box.clientHeight/2;
  }
}
function show(next){
  const key=rows?.[selected]?.key;
  mode=next; rows=data[mode];
  for(const id of Object.keys(data)) el(id).setAttribute("aria-pressed",String(id===mode));
  for(const id of ["parts","list","legend"]) el(id).replaceChildren();
  el("count").textContent=rows.length+" solids";
  const used=new Set();
  rows.forEach((p,i)=>{
    const z=p.points.map(point=>point[0]), r=p.points.map(point=>point[1]);
    p.bounds=[Math.min(...z),Math.max(...z),Math.min(...r),Math.max(...r)];
    const [label,colour]=material(p);
    if(!used.has(label)){
      const item=document.createElement("span"); item.append(swatch(colour),label); el("legend").append(item); used.add(label);
    }
    p.polygons=[-1,1].map(sign=>{
      const node=shape(el("parts"),"polygon",{points:p.points.map(([z,r])=>z+","+sign*r).join(" "),
        fill:p.material==="copper_winding"?"url(#turns)":colour,"data-index":i,"data-sign":sign});
      shape(node,"title",{},p.name); return node;
    });
    const button=document.createElement("button"), number=document.createElement("span");
    number.className="count"; number.textContent=String(i+1).padStart(2,"0");
    button.append(number,swatch(colour),p.name); button.onclick=()=>select(i);
    el("list").append(button); p.button=button;
  });
  const previous=rows.findIndex(p=>p.key===key);
  const focus=rows.findIndex(p=>p.key==="separator" || p.key===(mode==="split_return"?"midplate":"spacer1"));
  select(previous>=0?previous:Math.max(0,focus),true);
  draw();
}
function draw(){
  dx=Math.max(300*(1-scale),Math.min(0,dx));
  dy=Math.max(90*(1-scale),Math.min(90*(scale-1),dy));
  el("parts").setAttribute("transform","translate("+dx+" "+dy+") scale("+scale+")");
  const g=el("guides"); g.replaceChildren();
  const line=(x1,y1,x2,y2,attrs={})=>shape(g,"line",{x1,y1,x2,y2,stroke:"#dae4ea","stroke-width":.23,...attrs});
  const text=(x,y,label,attrs={})=>shape(g,"text",{x,y,"text-anchor":"middle",...attrs},label);
  const step=[.2,.5,1,2,5,10,20,25].find(v=>v*scale>=15);
  for(let i=Math.ceil(-dx/(step*scale));i*step*scale+dx<=300;i++){
    const x=i*step*scale+dx;
    line(x,-91,x,93); text(x,99,fmt(i*step));
  }
  for(let i=Math.ceil((-90-dy)/(step*scale));i*step*scale+dy<=90;i++){
    const y=i*step*scale+dy;
    line(-3,y,300,y,i===0?{stroke:"#05685f","stroke-width":.44,"stroke-dasharray":"4 2"}:{});
    text(-5,y+1.3,fmt(Math.abs(i*step)),{"text-anchor":"end"});
  }
  text(301,106,"z [mm]",{"text-anchor":"end"}); text(-11,-96,"r [mm]");
  for(const [a,b] of gaps[mode]){
    const l=a*scale+dx, h=b*scale+dx;
    if(h<0 || l>300) continue;
    const colour={stroke:"#06786b","stroke-width":.6};
    line(Math.max(0,l),-97,Math.min(300,h),-97,colour);
    for(const x of [l,h]) if(x>=0 && x<=300) line(x,-99,x,-93,colour);
    text(Math.min(275,Math.max(25,(l+h)/2)),-103,"Gap  "+a+"–"+b+" mm",{class:"gap"});
  }
  el("pointer").textContent=fmt(scale)+"×";
}
function zoom(factor,x=150,y=0){
  const next=Math.max(1,Math.min(100,scale*factor));
  dx=x+(dx-x)*next/scale; dy=y+(dy-y)*next/scale; scale=next; draw();
}
const local=e=>new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse());
svg.onwheel=e=>{e.preventDefault(); const p=local(e); zoom(e.deltaY<0?1.25:.8,p.x,p.y)};
svg.onpointerdown=e=>{
  if(e.button!==0) return;
  drag={point:local(e),dx,dy,target:e.target.dataset}; svg.setPointerCapture(e.pointerId);
};
svg.onpointermove=e=>{
  const p=local(e);
  if(drag){dx=drag.dx+p.x-drag.point.x; dy=drag.dy+p.y-drag.point.y; draw()}
  el("pointer").textContent=fmt(scale)+"×   z "+((p.x-dx)/scale).toFixed(3)+"   r "+Math.abs((p.y-dy)/scale).toFixed(3);
};
svg.onpointerup=e=>{
  if(!drag) return;
  const p=local(e), target=drag.target;
  if(target.index!==undefined && Math.hypot(p.x-drag.point.x,p.y-drag.point.y)<1.5){
    side=+target.sign; select(+target.index,true);
  }
  drag=null;
};
svg.onlostpointercapture=()=>{drag=null};
svg.onpointerleave=()=>{el("pointer").textContent=fmt(scale)+"×"};
svg.onkeydown=e=>{
  if(e.key==="+" || e.key==="=") zoom(2);
  else if(e.key==="-") zoom(.5);
  else if(e.key==="Home") zoom(0);
  else if(e.key.startsWith("Arrow")){
    dx+=(e.key==="ArrowLeft"?20:e.key==="ArrowRight"?-20:0);
    dy+=(e.key==="ArrowUp"?20:e.key==="ArrowDown"?-20:0); draw();
  }else return;
  e.preventDefault();
};
el("fit").onclick=()=>{
  const [a,b,c,d]=rows[selected].bounds;
  scale=Math.max(1,Math.min(100,260/(b-a),150/(d-c)));
  dx=150-(a+b)*scale/2; dy=-side*(c+d)*scale/2; draw();
};
el("larger").onclick=()=>zoom(2); el("smaller").onclick=()=>zoom(.5); el("reset").onclick=()=>zoom(0);
el("installed").onclick=()=>show("installed"); el(alternative).onclick=()=>show(alternative);
show(alternative);
</script></body></html>"""
