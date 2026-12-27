"""Visualiseur d'annotation : ajouter à VT-12 les signes oubliés repérés par le contrôle de complétude (F6, F8, F165).

Pour chaque candidat de `outputs/controle_completude/candidats.csv`, la page montre une vignette du JP2 LoC
(400 px autour du candidat, agrandie 2 fois) ou un contexte plus large (1 200 px), avec :
- en vert, les signes déjà dans VT-12 (on n'y touche pas : on ne fait qu'**ajouter** des oublis) ;
- en orange pointillé, la boîte du détecteur qui a proposé le candidat (simple repère) ;
- en rouge, les signes que **vous** ajoutez (taille fixe de la classe choisie, centrés sur le point cliqué).
Rien n'est proposé d'avance : une vignette sans ajout ne change rien aux données.

Touches (chaque action est enregistrée aussitôt dans `data/intermediaires/complements_vt12.json`) :
  clic = ajouter un signe oublié à cet endroit (classe du menu)   1 = l'ajouter au centre du repère orange
  Retour arrière = annuler le dernier ajout   Espace ou → = candidat suivant (vu ; rien à ajouter s'il n'y a pas d'ajout)
  4 = marquer incertain   ← = précédent   c = vignette / contexte   h = masquer les boîtes

Usage : uv run python scripts/viewer_complements.py [--tous] [--port 8765]
puis ouvrir http://127.0.0.1:8765 . Par défaut, seuls les candidats « à valider » sont montrés (verdict de l'agent
« oublié », ou « pas un signe » mais douteux) ; --tous montre les 551 candidats revus.
"""
import argparse
import csv
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.windows import Window

RACINE = Path(__file__).resolve().parents[1]
CC = RACINE / "outputs/controle_completude"
VT12 = RACINE / "data/verites_terrain/vt12"
SORTIE = RACINE / "data/intermediaires/complements_vt12.json"
CACHE = CC / "vignettes"
V, CTX, CTX_OUT = 400, 1200, 600  # vignette (px natifs), contexte (px natifs → px affichés)


def charger(noms=("f006", "f008", "f165")):
    tailles = {t["classe"]: t for t in json.loads((VT12 / "tailles_classes.json").read_text())["tailles"]}
    classes = list(tailles)
    feuilles = {}
    for f in noms:
        d = json.loads((VT12 / f"{f}.json").read_text())
        cn = {c["id"]: c["name"] for c in d["categories"]}
        A = [(a["bbox"], cn[a["category_id"]]) for a in d["annotations"]]
        feuilles[f] = {"jp2": RACINE / d["images"][0]["file_name"], "annots": A,
                       "B": np.array([b for b, _ in A], float)}
    return tailles, classes, feuilles


def vignettes(cands, feuilles):
    CACHE.mkdir(parents=True, exist_ok=True)
    for f in feuilles:
        todo = [c for c in cands if c["feuille"] == f and not (CACHE / f"{c['id']}_ctx.jpg").exists()]
        if not todo:
            continue
        with rasterio.open(feuilles[f]["jp2"]) as src:
            for c in todo:
                cx, cy = float(c["x"]) + float(c["w"]) / 2, float(c["y"]) + float(c["h"]) / 2
                for nom, taille, out in (("v", V, V), ("ctx", CTX, CTX_OUT)):
                    x0, y0 = int(cx - taille / 2), int(cy - taille / 2)
                    a = src.read([1, 2, 3], window=Window(x0, y0, taille, taille), out_shape=(3, out, out),
                                 resampling=Resampling.average, boundless=True, fill_value=255)
                    Image.fromarray(np.moveaxis(a, 0, -1)).save(CACHE / f"{c['id']}_{nom}.jpg", quality=90)
        print(f"{f} : {len(todo)} vignettes faites", flush=True)


def preparer(tous, rows=None):
    tailles, classes, feuilles = charger() if rows is None else charger(sorted({r["feuille"] for r in rows}))
    if rows is None:
        rows = list(csv.DictReader(open(CC / "candidats.csv", encoding="utf-8")))
    if not tous:
        rows = [r for r in rows if r["verdict"] == "a" or (r["verdict"] == "b" and r["doute"] == "True")]
    vignettes(rows, feuilles)
    items = []
    for r in rows:
        x, y, w, h = (float(r[k]) for k in "xywh")
        cx, cy = x + w / 2, y + h / 2
        x0, y0 = int(cx - CTX / 2), int(cy - CTX / 2)
        B = feuilles[r["feuille"]]["B"]
        m = (B[:, 0] + B[:, 2] > x0) & (B[:, 0] < x0 + CTX) & (B[:, 1] + B[:, 3] > y0) & (B[:, 1] < y0 + CTX)
        voisins = [[*feuilles[r["feuille"]]["annots"][i][0], feuilles[r["feuille"]]["annots"][i][1]] for i in np.where(m)[0]]
        items.append({"id": r["id"], "feuille": r["feuille"], "det": [x, y, w, h], "centre": [cx, cy],
                      "origine": r["strate"], "score": r["score"], "classe_modele": r["classe_modele_stage"],
                      "agent": {"verdict": r["verdict"], "doute": r["doute"] == "True",
                                "classe": r["classe_signe"], "remarque": r["remarque"]},
                      "voisins": voisins})
    return items, tailles, classes


PAGE = r"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Signes oubliés — ajouts</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;display:flex;height:100vh;background:#f4f1ea;color:#222}
#gauche{padding:16px}#droite{flex:1;padding:16px 20px;overflow:auto;border-left:1px solid #ccc;background:#fff}
#zone{position:relative;width:800px;height:800px;background:#ddd;cursor:crosshair}
#zone img,#zone svg{position:absolute;left:0;top:0;width:800px;height:800px}
button{font:inherit;padding:6px 10px;margin:2px;border:1px solid #888;border-radius:4px;background:#fff;cursor:pointer}
button.on{background:#222;color:#fff}.k{font:12px monospace;color:#666}
#liste{font-size:13px;max-height:280px;overflow:auto;margin-top:10px}
#liste div{cursor:pointer;padding:1px 4px}#liste div.cur{background:#ffe08a}
.oubli{color:#b3261e}.non{color:#666}
select,textarea{font:inherit}textarea{width:100%;height:50px}
</style>
<div id="gauche"><div id="zone"><img id="img"><svg id="svg" viewBox="0 0 800 800"></svg></div>
<div class="k">vert : déjà annoté (jamais modifié ni supprimé) · orange pointillé : repère du détecteur · rouge : vos ajouts<br>c : contexte · h : masquer les boîtes · ← → : naviguer</div></div>
<div id="droite">
<h3 id="titre"></h3><p id="info"></p><p id="agent"></p>
<p>Classe du signe à ajouter : <select id="classe"></select></p>
<p><button id="suivant">Espace · suivant (rien à ajouter)</button><button id="incertain">4 · incertain</button></p>
<p class="k">clic sur l’image = ajouter un signe oublié à cet endroit · 1 = l’ajouter au centre du repère orange · Retour arrière = annuler le dernier ajout</p>
<p id="etat" style="font-weight:600"></p>
<p>Note : <textarea id="note"></textarea></p>
<p id="compte"></p><div id="liste"></div></div>
<script>
let items=[],classes=[],tailles={},dec={},i=0,ctx=false,cache=false;
const $=s=>document.querySelector(s);
async function init(){const r=await (await fetch('/donnees')).json();items=r.items;classes=r.classes;tailles=r.tailles;dec=r.decisions;
 classes.forEach(c=>{const o=document.createElement('option');o.value=o.textContent=c;$('#classe').append(o)});
 const p=items.findIndex(t=>!(dec[t.id]&&dec[t.id].vu));i=p<0?0:p;montre()}
function taille(c){const t=tailles[c];if(t&&t.w)return[t.w,t.h];return[47,47]}
function d(){const D=dec[items[i].id]||(dec[items[i].id]={});D.ajouts=D.ajouts||[];return D}
function montre(){const t=items[i],D=dec[t.id]||{},aj=D.ajouts||[];$('#img').src=`/img/${t.id}_${ctx?'ctx':'v'}.jpg`;
 $('#titre').textContent=`${t.feuille.toUpperCase()} · ${t.id} (${i+1}/${items.length})`;
 $('#info').textContent=`repère orange proposé par : ${t.origine} · score ${(+t.score).toFixed(2)} · classe du modèle : ${t.classe_modele}`;
 const a=t.agent;$('#agent').innerHTML=`<b>Avis de l'agent sur le repère orange :</b> ${({a:'probablement un signe oublié → à ajouter si vous le voyez aussi',b:'probablement pas un signe → rien à ajouter, sauf si vous voyez un oubli',c:'retombe sur un signe déjà annoté → rien à ajouter'})[a.verdict]||a.verdict}${a.doute?' (avis incertain)':''}${a.classe?' · '+a.classe:''}${a.remarque?' — '+a.remarque:''}`;
 if(!aj.length)$('#classe').value=a.classe||(classes.includes(t.classe_modele)?t.classe_modele:'maison');
 $('#note').value=D.note||'';
 $('#etat').textContent=aj.length?`Ajouts : ${aj.map(e=>e.classe).join(', ')}`:(D.vu?'Vu : rien à ajouter':'Pas encore vu');
 $('#incertain').classList.toggle('on',!!D.incertain);dessine();liste()}
function dessine(){const t=items[i],D=dec[t.id]||{},S=$('#svg');S.innerHTML='';if(cache)return;
 const n=ctx?1200:400,k=800/n,x0=t.centre[0]-n/2,y0=t.centre[1]-n/2;
 const R=(b,col,dash,lab)=>{S.insertAdjacentHTML('beforeend',`<rect x="${(b[0]-x0)*k}" y="${(b[1]-y0)*k}" width="${b[2]*k}" height="${b[3]*k}" fill="none" stroke="${col}" stroke-width="2" ${dash?'stroke-dasharray="6 4"':''}/>`+(lab?`<text x="${(b[0]-x0)*k}" y="${(b[1]-y0)*k-3}" fill="${col}" font-size="13" paint-order="stroke" stroke="#fff" stroke-width="3">${lab}</text>`:''))};
 t.voisins.forEach(v=>R(v,'#1b8a4a',false,ctx?'':v[4]));R(t.det,'#e08a00',true,'');
 (D.ajouts||[]).forEach(e=>{const[w,h]=taille(e.classe);R([e.centre[0]-w/2,e.centre[1]-h/2,w,h],'#d0201a',false,'+ '+e.classe)})}
function liste(){$('#liste').innerHTML=items.map((t,j)=>{const D=dec[t.id]||{},aj=D.ajouts||[];
 return `<div class="${j===i?'cur':''} ${aj.length?'oubli':(D.vu?'non':'')}" onclick="i=${j};montre()">${t.id} ${t.feuille} — ${aj.length?'+'+aj.length+' '+aj.map(e=>e.classe).join(', '):(D.vu?'rien':'·')}${D.incertain?' (incertain)':''}</div>`}).join('');
 const v=Object.values(dec),vus=v.filter(D=>D.vu).length,n=v.reduce((s,D)=>s+(D.ajouts||[]).length,0);
 $('#compte').textContent=`Vus : ${vus}/${items.length} · signes ajoutés : ${n}`;
 const cur=$('#liste .cur');if(cur)cur.scrollIntoView({block:'nearest'})}
async function sauve(){const t=items[i];const D=d();D.feuille=t.feuille;D.note=$('#note').value;D.quand=new Date().toISOString();
 await fetch('/sauver',{method:'POST',body:JSON.stringify({id:t.id,decision:D})})}
function ajoute(p){const D=d();D.ajouts.push({classe:$('#classe').value,centre:p.map(v=>Math.round(v*10)/10)});D.vu=true;sauve();montre()}
async function suivant(){const D=d();D.vu=true;await sauve();if(i<items.length-1)i++;montre()}
$('#note').onchange=sauve;
$('#incertain').onclick=()=>{const D=d();D.incertain=!D.incertain;sauve();montre()};
$('#suivant').onclick=suivant;
$('#svg').onclick=e=>{const t=items[i],n=ctx?1200:400,r=$('#svg').getBoundingClientRect();
 ajoute([t.centre[0]-n/2+(e.clientX-r.left)*n/800,t.centre[1]-n/2+(e.clientY-r.top)*n/800])};
document.onkeydown=e=>{if(e.target.tagName==='TEXTAREA'||e.target.tagName==='SELECT')return;
 if(e.key==='1')ajoute(items[i].centre);else if(e.key===' '||e.key==='ArrowRight'){e.preventDefault();suivant()}
 else if(e.key==='ArrowLeft'&&i>0){i--;montre()}else if(e.key==='c'){ctx=!ctx;montre()}
 else if(e.key==='h'){cache=!cache;dessine()}else if(e.key==='4'){$('#incertain').click()}
 else if(e.key==='Backspace'||e.key==='Delete'){e.preventDefault();const D=d();D.ajouts.pop();sauve();montre()}};
init();
</script></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tous", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    items, tailles, classes = preparer(args.tous)
    decisions = json.loads(SORTIE.read_text(encoding="utf-8"))["decisions"] if SORTIE.exists() else {}

    def ecrire():
        SORTIE.write_text(json.dumps({
            "info": {"description": "Signes oubliés ajoutés à l'œil (Mathieu) à VT-12, candidat par candidat du contrôle "
                                    "de complétude : ajouts = [{classe, centre}] en px du JP2 LoC de la feuille ; "
                                    "vu = candidat examiné ; boîte = taille fixe de la classe",
                     "script": "scripts/viewer_complements.py", "maj": time.strftime("%Y-%m-%d %H:%M")},
            "decisions": decisions}, ensure_ascii=False, indent=1), encoding="utf-8")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def envoyer(self, corps, type_):
            self.send_response(200)
            self.send_header("Content-Type", type_)
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            if self.path == "/":
                self.envoyer(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/donnees":
                self.envoyer(json.dumps({"items": items, "classes": classes, "tailles": tailles,
                                         "decisions": decisions}).encode(), "application/json")
            elif self.path.startswith("/img/"):
                f = CACHE / Path(self.path[5:]).name
                if f.exists():
                    self.envoyer(f.read_bytes(), "image/jpeg")
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/sauver":
                return self.send_error(404)
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            decisions[r["id"]] = r["decision"]
            ecrire()
            self.envoyer(b"ok", "text/plain")

    print(f"{len(items)} candidats ; déjà vus : {sum(1 for d in decisions.values() if d.get('vu'))} → "
          f"{SORTIE.relative_to(RACINE)}", flush=True)
    print(f"Ouvrir http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
