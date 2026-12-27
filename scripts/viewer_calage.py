"""Visualiseur en fondu : la feuille 9 de la LoC, calée par nous ou par le stage, sur les fonds actuels de l'IGN.

Avant : uv run --with geopandas python scripts/geolocaliser_feuille.py (tuiles et points dans outputs/calage_f009/).
Usage : uv run python scripts/viewer_calage.py [--port 8767]
"""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DOSSIER = Path(__file__).resolve().parents[1] / "outputs/calage_f009"
PAGE = r"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Calage de la feuille 9</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body{margin:0;height:100%;font:14px/1.4 system-ui}#c{position:absolute;inset:0 0 0 320px}#p{position:absolute;inset:0 auto 0 0;width:320px;box-sizing:border-box;padding:16px;overflow:auto;background:#faf9f6;border-right:1px solid #bbb}
h1{font-size:17px;margin:0 0 8px}fieldset{border:0;padding:0;margin:14px 0}legend{font-weight:600;padding:0;margin-bottom:4px}label{display:block;padding:2px 0}input[type=range]{width:100%}button{font:inherit;padding:6px 10px;margin:2px 2px 2px 0;cursor:pointer}
kbd{border:1px solid #999;border-radius:3px;padding:0 4px;background:#fff}#cal{font-weight:700}.n{color:#0b5c9e}.s{color:#a33a00}</style>
<div id="p"><h1>Quel calage tombe juste ?</h1>
<p>Au-dessus, la feuille 9 de la Library of Congress, calée <b class="n">par nous</b> ou <b class="s">par le stage</b>. Dessous, un fond de l'IGN. Les cercles rouges sont les églises actuelles (BD TOPO).</p>
<fieldset><legend>Calage affiché : <span id="cal"></span></legend><button id="b">Basculer <kbd>espace</kbd></button></fieldset>
<fieldset><legend>Fondu : <span id="ov"></span></legend><input id="o" type="range" min="0" max="100" value="60"><button id="a">Fondu automatique <kbd>F</kbd></button></fieldset>
<fieldset id="f"><legend>Fond</legend></fieldset>
<fieldset><legend>Clochers à vérifier : <span id="k"></span></legend><button id="pr">← précédent</button><button id="su">suivant →</button><p id="i"></p></fieldset>
<fieldset><legend>Ton avis sur ce clocher</legend><button data-v="nous"><kbd>1</kbd> nous</button><button data-v="stage"><kbd>2</kbd> stage</button><button data-v="egal"><kbd>3</kbd> égal</button><p id="t"></p></fieldset>
<p>Compare le petit rond au pied du clocher gravé, pas le haut du signe. La carte de Cassini a ses propres erreurs de levé : ne cherche pas une superposition parfaite.</p></div><div id="c"></div>
<script>
const $=x=>document.getElementById(x),ign=(l,f,z)=>L.tileLayer(`https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&TILEMATRIXSET=PM&TILEMATRIX={z}&TILECOL={x}&TILEROW={y}&STYLE=normal&LAYER=${l}&FORMAT=image/${f}`,{maxNativeZoom:z,maxZoom:18,attribution:'IGN'});
const fonds={"Plan IGN actuel":ign("GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2","png",18),"Photo aérienne actuelle":ign("ORTHOIMAGERY.ORTHOPHOTOS","jpeg",18),"Carte d'état-major (XIXe s.)":ign("GEOGRAPHICALGRIDSYSTEMS.ETATMAJOR40","jpeg",15),"Cassini BnF calée par l'IGN":ign("BNF-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI","png",14)};
const m=L.map("c",{keyboard:false}),haut={};m.createPane("haut").style.zIndex=350;
for(const n of["nous","stage"])haut[n]=L.tileLayer(`tuiles/${n}/{z}/{x}/{y}.webp`,{pane:"haut",minNativeZoom:9,maxNativeZoom:14,maxZoom:18,errorTileUrl:"data:image/gif;base64,R0lGODlhAQABAAAAACH5BAEKAAEALAAAAAABAAEAAAICTAEAOw=="}).addTo(m);
let cal="nous",i=0,P=[],auto=null,votes=JSON.parse(localStorage.calage_f009||"{}");
function voir(){for(const n in haut)haut[n].setOpacity(n==cal?$("o").value/100:0);$("cal").textContent=cal=="nous"?"nous":"stage";$("cal").className=cal[0];$("ov").textContent=$("o").value+" %"}
function bascule(){cal=cal=="nous"?"stage":"nous";voir()}
function fondu(){if(auto){clearInterval(auto);auto=null;return}let t=0;auto=setInterval(()=>{t+=.05;$("o").value=Math.round(50-50*Math.cos(t));voir()},50)}
function aller(d){i=(i+d+P.length)%P.length;const p=P[i];m.setView([p.lat,p.lon],15);bilan()}
function bilan(){$("k").textContent=`${i+1} / ${P.length}`;$("i").textContent=`Les deux calages sont écartés de ${P[i].ecart_m} m ici.`+(votes[i]?` Ton avis : ${votes[i]}.`:"");const v=Object.values(votes),c=x=>v.filter(y=>y==x).length;$("t").textContent=`Bilan : nous ${c("nous")}, stage ${c("stage")}, égal ${c("egal")}`}
function vote(v){votes[i]=v;localStorage.calage_f009=JSON.stringify(votes);aller(1)}
Object.keys(fonds).forEach((n,k)=>{const l=document.createElement("label"),r=document.createElement("input");r.type="radio";r.name="f";r.checked=!k;r.onchange=()=>{Object.values(fonds).forEach(x=>x.remove());fonds[n].addTo(m)};l.append(r," "+n);$("f").append(l);if(!k)fonds[n].addTo(m)});
$("o").oninput=voir;$("b").onclick=bascule;$("a").onclick=fondu;$("pr").onclick=()=>aller(-1);$("su").onclick=()=>aller(1);document.querySelectorAll("[data-v]").forEach(b=>b.onclick=()=>vote(b.dataset.v));
addEventListener("keydown",e=>{const k=e.key;if(k==" "){e.preventDefault();bascule()}else if(k=="f"||k=="F")fondu();else if(k=="ArrowRight"){e.preventDefault();aller(1)}else if(k=="ArrowLeft"){e.preventDefault();aller(-1)}else if("123".includes(k))vote(["nous","stage","egal"][k-1])});
fetch("points.json").then(r=>r.json()).then(d=>{P=d.points;d.eglises.forEach(e=>L.circleMarker(e,{radius:9,color:"#d00",weight:2,fill:false}).addTo(m));aller(0);voir()});
</script></html>"""


class H(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] == "/":
            b = PAGE.encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        else:
            super().do_GET()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    p = ap.parse_args().port
    print(f"http://127.0.0.1:{p}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", p), functools.partial(H, directory=str(DOSSIER))).serve_forever()
