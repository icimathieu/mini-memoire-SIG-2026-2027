"""Relecture des ajouts de VT-12 (2e passage), avec des exemples de référence à côté de chaque candidat.

Montre, dans cet ordre : les cas « incertains », les ajouts que l'agent jugeait « pas un signe » (un ajout annulé
par erreur avec Ctrl+Z y serait resté), les ajouts « maison » (à distinguer des gentilhommières), puis les autres ajouts.
À droite : de vrais signes annotés à la main (F6, F8, F165), agrandis au survol à l'échelle du candidat, pour la classe
choisie, celle de l'agent, celle du modèle et les classes avec lesquelles on les confond.

Touches (chaque action est enregistrée aussitôt) :
  Entrée ou Espace = valider tel quel et passer au suivant (sans ajout rouge : « pas un signe »)
  1 à 7 = donner la classe de la rangée (crée l'ajout au centre du repère orange s'il n'y en a pas)
  Retour arrière = retirer le dernier ajout   clic = le placer à cet endroit   Maj + clic = en poser un autre (même classe)   0 = laisser incertain et passer
  ← → = naviguer sans valider   z = zoom   h = masquer les boîtes

Les décisions restent dans `data/intermediaires/complements_vt12.json` : `ajouts` est mis à jour et `revue` =
{statut: valide | incertain, quand} est ajouté. L'état d'avant relecture est copié une fois dans
`complements_vt12_avant_revue.json`.

Deuxième série (`--serie 2`) : les détections publiées de YOLASS 1.0 sans annotation en face (`scripts/candidats_yolass.py`),
sur les feuilles entières F6, F8, F9, F165 → `data/intermediaires/complements_yolass.json`. Rien n'est ajouté d'avance :
1 puis Entrée = ajouter avec la classe du modèle ; Entrée seule = pas un signe.

Usage : uv run python scripts/viewer_revue_complements.py [--serie 2] [--port 8765] [--sortie fichier.json]
"""
import argparse
import json
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window

from planche_signes import VARIANTES, kmedoides
from viewer_complements import CACHE, CC, SORTIE, VT12, preparer

REFS = CC / "references"
COTE = 110  # côté natif (px JP2) des vignettes de référence, le même pour toutes les classes
N_REFS = 7
PROCHES = {
    "maison": ["gentilhommiere", "hameau", "cabane"], "gentilhommiere": ["maison", "chateau", "hameau"],
    "hameau": ["chateau", "gentilhommiere", "maison"], "chateau": ["gentilhommiere", "hameau"],
    "abbaye": ["prieure", "clocher"], "prieure": ["abbaye", "clocher"], "clocher": ["chapelle", "abbaye", "prieure"],
    "chapelle": ["clocher", "calvaire_ou_oratoire", "maison"], "calvaire_ou_oratoire": ["justice", "chapelle"],
    "justice": ["calvaire_ou_oratoire"], "bourg": ["ville"], "ville": ["bourg"], "cabane": ["maison", "gentilhommiere"],
    "moulin_a_vent": ["moulin_a_eau", "calvaire_ou_oratoire"], "moulin_a_eau": ["moulin_a_vent"],
    "fort": ["autre", "ville"], "autre": ["fort", "maison", "cabane"]}


# Formes simplifiées, choisies à l'œil parmi les vrais signes annotés (feuille, id dans VT-12) : dans les zones serrées, le graveur
# remplace le dessin par un rond ou un triangle, et seul le haut donne la classe. Même code que la légende
# https://www.seies.net/sites/cassini/legende.htm (colonne « symbole simplifié ») ; l'aile en croix du moulin vient des annotations du stage.
SIMPLES = {
    "hameau": ("rond + tige", [("f008", 3637), ("f008", 3515), ("f008", 3189)]),
    "clocher": ("rond + croix droite", [("f008", 3696), ("f006", 1047), ("f165", 472)]),
    "chateau": ("rond + drapeau", [("f008", 3542), ("f006", 921), ("f008", 3390)]),
    "moulin_a_vent": ("rond ou tige + ailes en X", [("f008", 3588), ("f008", 3351), ("f008", 3571)]),
    "abbaye": ("rond + crosse", [("f006", 829), ("f008", 3557)]),
    "prieure": ("rond ou triangle + crosse", [("f008", 3341), ("f008", 2969)]),
    "maison": ("triangle", [("f008", 3562), ("f008", 3699), ("f008", 3731)]),
    "gentilhommiere": ("triangle + drapeau", [("f008", 2838)]),
    "chapelle": ("triangle + croix", [("f008", 3601), ("f008", 3667)])}


def simples():
    REFS.mkdir(parents=True, exist_ok=True)
    out = {}
    for c, (texte, L) in SIMPLES.items():
        noms = []
        for f, k in L:
            nom = f"simple_{c}_{f}_{k}.jpg"
            if not (REFS / nom).exists():
                d = json.loads((VT12 / f"{f}.json").read_text())
                a = next(a for a in d["annotations"] if a["id"] == k)
                assert next(x["name"] for x in d["categories"] if x["id"] == a["category_id"]) == c, (f, k, c)
                cx, cy = a["centre"]
                with rasterio.open(Path(CC).parents[1] / d["images"][0]["file_name"]) as s:
                    arr = s.read([1, 2, 3], window=Window(int(cx - COTE / 2), int(cy - COTE / 2), COTE, COTE), boundless=True, fill_value=255)
                Image.fromarray(np.moveaxis(arr, 0, -1)).save(REFS / nom, quality=92)
            noms.append(nom)
        out[c] = {"texte": texte, "images": noms}
    return out


def references(feuilles, classes):
    """Vignettes de vrais signes gold par classe : les plus typiques de k groupes (variantes de forme comprises)."""
    REFS.mkdir(parents=True, exist_ok=True)
    index = REFS / "index.json"
    if index.exists():
        return json.loads(index.read_text())
    rng, out, ouverts = np.random.default_rng(0), {}, {}
    signes = {c: [] for c in classes}
    for f in feuilles:
        d = json.loads((Path(CC).parents[1] / f"data/verites_terrain/vt12/{f}.json").read_text())
        cn = {c["id"]: c["name"] for c in d["categories"]}
        ouverts[f] = rasterio.open(Path(CC).parents[1] / d["images"][0]["file_name"])
        for a in d["annotations"]:
            signes[cn[a["category_id"]]].append((f, a))
    for c, L in signes.items():
        if len(L) > 120:
            L = [L[i] for i in rng.choice(len(L), 120, replace=False)]
        ims, X = [], []
        for f, a in L:
            cx, cy = a["centre"]
            arr = ouverts[f].read([1, 2, 3], window=Window(int(cx - COTE / 2), int(cy - COTE / 2), COTE, COTE),
                                  boundless=True, fill_value=255)
            ims.append(Image.fromarray(np.moveaxis(arr, 0, -1)))
            g = np.asarray(ims[-1].convert("L").crop((25, 25, 85, 85)).resize((20, 20)), float)
            X.append(((g - g.mean()) / (g.std() + 1e-6)).ravel())
        X = np.array(X)
        if c in VARIANTES and ims:  # maisons : moitié en triangle, moitié en petite maison
            m = np.array([VARIANTES[c](a) for _, a in L])
            choix = [int(np.where(q)[0][i]) for q, k in ((m, N_REFS // 2), (~m, N_REFS - N_REFS // 2)) if q.any()
                     for i in kmedoides(X[q], k, rng)]
        else:
            choix = kmedoides(X, N_REFS, rng) if ims else []
        out[c] = []
        for j, i in enumerate(choix):
            nom = f"{c}_{j}.jpg"
            ims[i].save(REFS / nom, quality=92)
            out[c].append(nom)
    index.write_text(json.dumps(out))
    return out


def ordre(items, dec):
    def groupe(t):
        D = dec.get(t["id"], {})
        aj = D.get("ajouts", [])
        if D.get("incertain") or D.get("revue", {}).get("groupe") == "incertain":
            return 0, "incertain"
        if not aj and "revue" not in D:
            return 9, ""
        if t["agent"]["verdict"] == "b":
            return 1, "ajout que l'agent jugeait « pas un signe »"
        if any(a["classe"] == "maison" for a in D.get("ajouts_avant", aj)):
            return 2, "ajout « maison » : maison ou gentilhommière ?"
        return 3, "autre ajout"
    out = []
    for t in items:
        g, lib = groupe(t)
        if g < 9:
            out.append({**t, "g": g, "groupe": lib})
    return sorted(out, key=lambda t: t["g"])


PAGE = r"""<!doctype html><html lang="fr"><meta charset="utf-8"><title>Relecture des signes ajoutés</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;display:flex;height:100vh;background:#f4f1ea;color:#222}
#gauche{padding:14px;flex:none}#droite{flex:1;padding:14px 18px;overflow:auto;border-left:1px solid #ccc;background:#fff}
#svg{width:min(700px,calc(100vh - 130px));height:min(700px,calc(100vh - 130px));background:#ddd;cursor:crosshair;display:block}
.k{font-size:12.5px;color:#555;line-height:1.5;max-width:690px}kbd{border:1px solid #999;border-radius:3px;padding:0 4px;background:#fff;font:12px monospace}
.rang{display:flex;align-items:center;gap:5px;padding:4px;border:2px solid transparent;border-radius:6px;cursor:pointer}
.rang:hover{background:#f4f1ea}.rang.on{border-color:#d0201a;background:#fdf0ee}
.rang b{width:112px;flex:none}.rang small{display:block;font-weight:400;color:#666}
.rang img.s{object-fit:none}.rang i{flex:none;width:84px;font:12px system-ui;color:#666;border-left:2px solid #999;padding-left:6px}.rang img{flex:1 1 0;min-width:0;max-width:96px;aspect-ratio:1;border:1px solid #bbb}
#loupe{position:fixed;background:center no-repeat;display:none;pointer-events:none;border:3px solid #222;box-shadow:0 4px 20px #0006;z-index:9}
h3{margin:0 0 4px}p{margin:6px 0}#barre{height:6px;background:#ddd;border-radius:3px}#barre div{height:6px;background:#1b8a4a;border-radius:3px}
#liste{font-size:13px;max-height:170px;overflow:auto;margin-top:8px;border-top:1px solid #ddd}#liste div{cursor:pointer;padding:1px 4px}#liste .cur{background:#ffe08a}.fait{color:#1b8a4a}
#err{color:#b3261e;font-weight:600}select{font:inherit}
</style>
<div id="gauche"><svg id="svg"></svg>
<p class="k">vert : déjà annoté · orange pointillé : repère du détecteur · rouge : votre ajout<br>
<kbd>Entrée</kbd> valider et suivant · <kbd>1</kbd>–<kbd>7</kbd> donner cette classe · <kbd>⌫</kbd> retirer le dernier ajout · <kbd>0</kbd> incertain · clic : placer l’ajout · <kbd>Maj</kbd>+clic : en poser un autre<br>
<kbd>←</kbd> <kbd>→</kbd> naviguer · <kbd>z</kbd> zoom · <kbd>h</kbd> masquer les boîtes</p></div>
<div id="loupe"></div><div id="droite"><div id="barre"><div></div></div><p id="compte"></p><h3 id="titre"></h3><p id="agent"></p>
<p id="etat" style="font-weight:600"></p><p id="err"></p>
<p class="k">Vrais signes annotés à la main (F6, F8, F165). Survolez-en un pour le voir à la même échelle que le candidat (zoom fort) :</p><div id="refs"></div>
<p>Autre classe : <select id="classe"><option value="">—</option></select></p><div id="liste"></div></div>
<script>
let items=[],classes=[],tailles={},refs={},simples={},proches={},dec={},i=0,z=0,cache=false;const Z=[150,400,1200],$=s=>document.querySelector(s);
const nom=c=>c.replaceAll('_',' ').replace(' a ',' à ').replace('chateau','château').replace('prieure','prieuré').replace('gentilhommiere','gentilhommière');
async function init(){const r=await (await fetch('/donnees')).json();({items,classes,tailles,refs,simples,proches}=r);dec=r.decisions;
 classes.forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=nom(c);$('#classe').append(o)});
 const p=items.findIndex(t=>!fait(t));i=p<0?0:p;montre()}
const fait=t=>!!(dec[t.id].revue&&dec[t.id].revue.statut);
const D=()=>{const d=dec[items[i].id];d.ajouts=d.ajouts||[];return d};
const taille=c=>{const t=tailles[c];return t&&t.w?[t.w,t.h]:[47,47]};
function rangs(){const t=items[i],a=D().ajouts.at(-1),L=[];const add=(c,p)=>{if(!c||!refs[c])return;const e=L.find(x=>x[0]===c);e?e[1].push(p):L.push([c,[p]])};
 const av=(D().ajouts_avant||[])[0];
 if(av)add(av.classe,'votre 1er choix');if(a)add(a.classe,'choix actuel');add(t.agent.classe,'avis de l’agent');add(t.classe_modele,'classe du modèle');
 const base=L.map(x=>x[0]);base.forEach(c=>(proches[c]||[]).forEach(p=>add(p,'proche')));['maison','gentilhommiere','moulin_a_vent','hameau','clocher'].forEach(c=>add(c,'proche'));return L.slice(0,7)}
let R=[],cle='';
function montre(){$('#loupe').style.display='none';const t=items[i],d=D(),a=d.ajouts.at(-1),n=items.filter(fait).length;
 if(cle!==t.id){R=rangs();cle=t.id}
 $('#barre div').style.width=100*n/items.length+'%';$('#compte').textContent=`Relus : ${n} / ${items.length}`;
 $('#titre').textContent=`${t.feuille.toUpperCase()} · ${t.id} · ${t.groupe}`;
 $('#agent').textContent=t.agent.verdict==='y'?`Détecté par YOLASS 1.0 (score ${t.score}). Entrée seule = pas un signe ; 1 puis Entrée = l’ajouter avec la classe du modèle.`:`Agent, sur le repère orange : ${({a:'probablement un signe oublié',b:'probablement pas un signe',c:'déjà annoté'})[t.agent.verdict]}${t.agent.doute?' (pas sûr)':''}${t.agent.classe?' · '+nom(t.agent.classe):''}${t.agent.remarque?' · '+t.agent.remarque:''}`;
 $('#etat').textContent=(d.ajouts.length?'Ajout : '+d.ajouts.map(x=>nom(x.classe)).join(', '):'Aucun ajout (= pas un signe)')+(fait(t)?` · ${d.revue.statut==='valide'?'validé ✓':'laissé incertain'}`:' · à valider');
 $('#classe').value='';const F=$('#refs');F.innerHTML='';
 R.forEach(([c,p],j)=>{const e=document.createElement('div');e.className='rang'+(a&&a.classe===c?' on':'');
  e.innerHTML=`<kbd>${j+1}</kbd><b>${nom(c)}<small>${[...new Set(p)].join(' · ')}</small></b>`+refs[c].slice(0,simples[c]?4:7).map(f=>`<img src="/ref/${f}">`).join('')+(simples[c]?`<i>simplifié : ${simples[c].texte}</i>`+simples[c].images.map(f=>`<img class="s" src="/ref/${f}">`).join(''):'');e.onclick=()=>classe(c);e.querySelectorAll('img').forEach(m=>{m.onmouseenter=()=>loupe(m);m.onmouseleave=()=>$('#loupe').style.display='none'});F.append(e)});
 dessine();
 $('#liste').innerHTML=items.map((t,j)=>`<div class="${j===i?'cur':''} ${fait(t)?'fait':''}" onclick="i=${j};montre()">${t.id} · ${(dec[t.id].ajouts||[]).map(a=>nom(a.classe)).join(', ')||'aucun ajout'}${fait(t)?(dec[t.id].revue.statut==='valide'?' ✓':' ?'):''}</div>`).join('');
 const c=$('#liste .cur');if(c)c.scrollIntoView({block:'nearest'})}
function loupe(m){const L=$('#loupe'),s=$('#svg').getBoundingClientRect(),c=s.width*110/Z[0],t=s.width*.36;L.style.backgroundImage=`url(${m.src})`;L.style.backgroundSize=c+'px';L.style.width=L.style.height=t+'px';L.style.left=(s.right-t-6)+'px';L.style.top=(s.bottom-t-6)+'px';L.style.display='block'}
function dessine(){const t=items[i],n=Z[z],src=n>400?1200:400,x0=Math.trunc(t.centre[0]-src/2),y0=Math.trunc(t.centre[1]-src/2),S=$('#svg'),u=n/700;
 const [cx,cy]=t.centre;S.setAttribute('viewBox',`${cx-n/2} ${cy-n/2} ${n} ${n}`);
 S.innerHTML=`<image href="/img/${t.id}_${n>400?'ctx':'v'}.jpg" x="${x0}" y="${y0}" width="${src}" height="${src}"/>`;if(cache)return;
 const B=(b,col,dash,lab)=>S.insertAdjacentHTML('beforeend',`<rect x="${b[0]}" y="${b[1]}" width="${b[2]}" height="${b[3]}" fill="none" stroke="${col}" stroke-width="${2*u}" ${dash?`stroke-dasharray="${6*u} ${4*u}"`:''}/>`+(lab?`<text x="${b[0]}" y="${b[1]-4*u}" fill="${col}" font-size="${14*u}" paint-order="stroke" stroke="#fff" stroke-width="${3*u}">${lab}</text>`:''));
 t.voisins.forEach(v=>B(v,'#1b8a4a',false,z<2?nom(v[4]):''));B(t.det,'#e08a00',true,'');
 D().ajouts.forEach(e=>{const[w,h]=taille(e.classe);B([e.centre[0]-w/2,e.centre[1]-h/2,w,h],'#d0201a',false,nom(e.classe))})}
async function sauve(t){try{const r=await fetch('/sauver',{method:'POST',body:JSON.stringify({id:t.id,decision:dec[t.id]})});if(!r.ok)throw 0;$('#err').textContent=''}
 catch(e){$('#err').textContent='⚠️ Non enregistré : le serveur ne répond pas. Ne continuez pas, prévenez Claude.'}}
function touche(){const t=items[i];delete dec[t.id].revue;sauve(t);montre()}
function classe(c){const d=D();if(d.ajouts.length)d.ajouts.at(-1).classe=c;else d.ajouts=[{classe:c,centre:items[i].centre.map(v=>Math.round(v*10)/10)}];touche()}
function fini(statut){const t=items[i],d=D();d.revue={statut,groupe:t.g===0?'incertain':'ajout',quand:new Date().toISOString()};d.incertain=statut==='incertain';d.vu=true;sauve(t);
 if(i<items.length-1)i++;montre();if(items.every(fait))$('#err').textContent='Tout est relu ✓ Vous pouvez fermer cette page.'}
$('#classe').onchange=e=>{if(e.target.value)classe(e.target.value);e.target.blur()};
$('#svg').onclick=e=>{const r=$('#svg').getBoundingClientRect(),n=Z[z],t=items[i],d=D();const p=[t.centre[0]-n/2+(e.clientX-r.left)*n/r.width,t.centre[1]-n/2+(e.clientY-r.top)*n/r.height].map(v=>Math.round(v*10)/10);
 if(d.ajouts.length&&!e.shiftKey)d.ajouts.at(-1).centre=p;else if(d.ajouts.length)d.ajouts.push({classe:d.ajouts.at(-1).classe,centre:p});else d.ajouts=[{classe:t.agent.classe||(classes.includes(t.classe_modele)?t.classe_modele:'maison'),centre:p}];touche()};
document.onkeydown=e=>{if(e.metaKey||e.ctrlKey||e.altKey||e.target.tagName==='SELECT')return;const k=e.key;
 if(k==='Enter'||k===' '){e.preventDefault();if(!e.repeat)fini('valide')}else if(k==='0')fini('incertain')
 else if(k>='1'&&k<='7'&&R[+k-1])classe(R[+k-1][0]);else if(k==='Backspace'||k==='Delete'){e.preventDefault();D().ajouts.pop();touche()}
 else if(k==='ArrowLeft'&&i>0){i--;montre()}else if(k==='ArrowRight'&&i<items.length-1){i++;montre()}
 else if(k==='z'){z=(z+1)%3;montre()}else if(k==='h'){cache=!cache;dessine()}};
init();
</script></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--sortie", type=Path, default=None)
    ap.add_argument("--serie", type=int, choices=(1, 2), default=1)
    args = ap.parse_args()
    if args.sortie is None:
        args.sortie = SORTIE if args.serie == 1 else SORTIE.with_name("complements_yolass.json")
    if args.serie == 2:
        T = {t["classe"]: t for t in json.loads((VT12 / "tailles_classes.json").read_text())["tailles"]}
        rows = []
        for c in json.loads(SORTIE.with_name("candidats_yolass.json").read_text())["candidats"]:
            w, h = T[c["classe_modele"]].get("w", 47), T[c["classe_modele"]].get("h", 47)
            rows.append({"id": c["id"], "feuille": c["feuille"], "x": c["centre"][0] - w / 2, "y": c["centre"][1] - h / 2, "w": w, "h": h,
                         "strate": "yolass", "score": c["score"], "classe_modele_stage": c["classe_modele"], "verdict": "y", "doute": "False",
                         "classe_signe": "", "remarque": ""})
        rows.sort(key=lambda r: r["feuille"] != "f009")  # la feuille de test d'abord
        if not args.sortie.exists():
            args.sortie.write_text(json.dumps({"info": {"description": "Oublis possibles repérés par YOLASS 1.0, relus à la main"},
                                               "decisions": {r["id"]: {"feuille": r["feuille"], "ajouts": []} for r in rows}}), encoding="utf-8")
    etat = json.loads(args.sortie.read_text(encoding="utf-8"))
    dec = etat["decisions"]
    copie = args.sortie.with_name(args.sortie.stem + "_avant_revue.json")
    if not copie.exists():
        shutil.copy2(args.sortie, copie)
    avant = json.loads(copie.read_text(encoding="utf-8"))["decisions"]
    if args.serie == 2:
        tous, tailles, classes = preparer(True, rows)
        items = [{**t, "g": 1, "groupe": "détection sans annotation en face"} for t in tous]
    else:
        tous, tailles, classes = preparer(True)
        items = ordre([t for t in tous if t["id"] in dec],
                      {k: {**d, "ajouts": avant.get(k, d).get("ajouts", []), "incertain": avant.get(k, d).get("incertain"),
                           **({"revue": d["revue"]} if "revue" in d else {})} for k, d in dec.items()})
    refs = references(("f006", "f008", "f165"), classes)
    simpl = simples()

    def ecrire():
        if args.serie == 1:
            etat["info"]["revue"] = "2e passage (scripts/viewer_revue_complements.py) : `revue.statut` = valide | incertain ; " \
                                    "`ajouts` = état après relecture ; état d'avant dans complements_vt12_avant_revue.json"
        etat["info"]["maj"] = time.strftime("%Y-%m-%d %H:%M")
        tmp = args.sortie.with_suffix(".tmp")
        tmp.write_text(json.dumps(etat, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(args.sortie)  # écriture atomique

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
                return self.envoyer(PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/donnees":
                D = {t["id"]: {**dec[t["id"]], "ajouts_avant": avant.get(t["id"], {}).get("ajouts", [])} for t in items}
                return self.envoyer(json.dumps({"items": items, "classes": classes, "tailles": tailles, "refs": refs, "simples": simpl,
                                                "proches": PROCHES, "decisions": D}).encode(), "application/json")
            for prefixe, dossier in (("/img/", CACHE), ("/ref/", REFS)):
                if self.path.startswith(prefixe) and (f := dossier / Path(self.path[5:]).name).exists():
                    return self.envoyer(f.read_bytes(), "image/jpeg")
            self.send_error(404)

        def do_POST(self):
            if self.path != "/sauver":
                return self.send_error(404)
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if r["id"] not in dec:
                return self.send_error(400)
            r["decision"].pop("ajouts_avant", None)
            dec[r["id"]] = r["decision"]
            ecrire()
            self.envoyer(b"ok", "text/plain")

    n = [sum(t["g"] == g for t in items) for g in range(4)]
    print(f"{len(items)} cas à relire" + (f" : {n[0]} incertains, {n[1]} douteux, {n[2]} maisons, {n[3]} autres ajouts" if args.serie == 1 else "") + " ; "
          f"déjà relus : {sum('revue' in dec[t['id']] for t in items)}", flush=True)
    print(f"Ouvrir http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
