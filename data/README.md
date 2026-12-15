# Données mobilisées

Un sous-dossier par source, puis un sous-dossier par carte ou feuille.
Relevé du **2026-11-24**, mis à jour le 2026-12-10. Les images lourdes ne sont pas versionnées : elles se retéléchargent avec les scripts de `scripts/`.
**Copie complète** (images, jeux d'entraînement, vérité terrain, sorties) : dataset Hugging Face **privé** `brouillonbrutal/mini-memoire-SIG-2026-2027`
(membres de l'organisation), même arborescence que ce dépôt : `hf download brouillonbrutal/mini-memoire-SIG-2026-2027 --repo-type dataset --local-dir .`

| Dossier | Source | État |
|---|---|---|
| `jaeger_rumsey/` | *Grand Atlas d'Allemagne en LXXXI feuilles*, J.W.A. Jaeger, Francfort-sur-le-Main, 1789 — David Rumsey Map Collection | ✅ 85 images sur 85 (1,4 Go) |
| `f52_gt/` | **Vérité terrain T1-T4 de la feuille 52**, dérivée de `cassini_f52_didomena/` par `scripts/build_f52_gt.py` | ✅ `f52_gt.json` (4 638 lieux, 4 061 toponymes, liens, en pixels du raster Didomena) + `tiles.json` ; tuiles JPG non versionnées (à régénérer ou sur le dataset HF) |
| `jaeger_mtak/` | Jaeger, **feuille LXXII seule**, exemplaire MTAK (Budapest), feuille à plat 400 dpi | ⚫ téléchargée puis supprimée le 2026-12-01 (rediffusion non autorisée) |
| `cassini_bnf_ign/` | Carte de Cassini, exemplaire BnF géoréférencé par l'IGN (2025), flux WMTS de la Géoplateforme | ✅ capacités du service + extrait de la feuille 52 (12 193 × 7 876 px, 250 Mo) + `cassini_bnf_ign.wmts.xml` (toute la France, lisible par GDAL/QGIS sans téléchargement) |
| `cassini_loc/` | Carte de Cassini, exemplaire de la Library of Congress (utilisé pour les stages 2024) | ✅ 174 feuilles JP2 (cs000001–cs000175 sauf cs000160), 2,7 Go, non géoréférencées — `scripts/download_cassini_loc.py` |
| `cassini_bnf_gallica/` | Carte de Cassini, exemplaire source de la BnF sur Gallica | ❌ accès automatique refusé (HTTP 403, blocage Cloudflare) |
| `cocass_release/` | Jeu d'entraînement du stage (release « Cocass augmented » de `CRH-EHESS/cocass-benchmarking`, MIT) | ✅ `Cocass/` (6 000 images, COCO) + `Cocass_aug/` régénéré par `scripts/augment_cocass.py` |
| `casidd/` | CaSiDD v1.0.1 (Petitpierre & Jiang, CC BY 4.0) + détecteur YOLOv10 sans classe | ✅ voir plus bas |
| `cassini_f52_didomena/` | Données SIG de la planche n° 52 de Cassini (Didomena, EHESS) | ✅ récupéré le 2026-11-30 (CC BY 3.0 FR) : lieux, **toponymes liés aux lieux**, réseaux, raster géoréférencé — voir `cassini_f52_didomena/README.md` |

## `jaeger_rumsey/`

- **Notice** : Pub List No `15954.000`, type « National Atlas », 81 feuilles, échelle indiquée 1:200 000,
  barre d'échelle « Echelle de 2 Lieues d'Allemagne ». 85 images : couverture, mappemonde, page de titre (= feuille I),
  plan d'assemblage, puis feuilles II à LXXXI.
- **Inventaire** : `search_pub_list_no_15954.json`, réponse brute de
  `https://www.davidrumsey.com/luna/servlet/as/search?q=pub_list_no%3D15954.000&sort=Pub_List_No_InitialSort&os=0&bs=200`.
- **Par élément** : `NNN_feuille_XX_<romain>/` (NNN = rang dans l'atlas) avec
  `image.jp2` (image maître, lien « Full Image Download in JP2 Format », environ 12 700 × 8 700 px, 17 à 22 Mo),
  `manifest.json` (manifeste IIIF) et `metadata.json` (identifiant Rumsey, URL, dimensions, champs de la notice).
- **Script** : `uv run python scripts/download_jaeger_rumsey.py` (reprise automatique, réessais, pause entre requêtes).
- ⚠️ La requête IIIF `full/full/0/default.jpg` est plafonnée à 1536 px par le serveur : ne pas s'en servir pour l'analyse.
- ⚠️ Chaque image montre **l'atlas ouvert** (reliure, marges, pli central) : rogner au cadre de la carte avant inférence.
- **Droits** : à relever sur le site de la collection avant toute rediffusion (non vérifié ici) ; les images ne sont pas versionnées dans le dépôt.

## `cassini_bnf_ign/`

- Service : `https://data.geopf.fr/wmts` (ouvert, sans clé ; conditions d'utilisation : https://cartes.gouv.fr/cgu).
- `wmts_capabilities.xml` : capacités complètes ; `*.layer.xml` : extrait des deux couches Cassini.
  - `BNF-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI` — « Carte de Cassini » (BnF), PNG, pyramide `PM_6_14` (zooms 6 à 14).
  - `AN-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI` — « Carte de Cassini – exemplaire du roi », JPEG, `PM_0_14`.
- `f52_clermont/cassini_bnf_ign_f52_z14_epsg3857.tif` : extrait au zoom 14 de l'emprise de la vérité terrain de la feuille 52
  (fenêtre 686000, 6492000 – 767000, 6544000 en EPSG:2154), GeoTIFF en EPSG:3857. Commande :
- `cassini_bnf_ign.wmts.xml` : description GDAL du flux (190 581 × 185 932 px à 9,55 m/px en EPSG:3857) ; s'ouvre dans QGIS
  ou se découpe par emprise avec `gdal_translate -projwin … cassini_bnf_ign.wmts.xml sortie.tif`. Ne pas tout télécharger (~35 Gpx).
  `PROJ_DATA=/Applications/QGIS.app/Contents/Resources/qgis/proj /Applications/QGIS.app/Contents/MacOS/gdal_translate -of GTiff -co COMPRESS=DEFLATE -co PREDICTOR=2 -co TILED=YES -projwin 686000 6544000 767000 6492000 -projwin_srs EPSG:2154 "WMTS:https://data.geopf.fr/wmts?SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetCapabilities,layer=BNF-IGNF_GEOGRAPHICALGRIDSYSTEMS.CASSINI" sortie.tif`

## Sources non récupérées

| Source | URL | Ce qui manque |
|---|---|---|
| Cassini — Library of Congress | https://www.loc.gov/resource/g5830m.ghl00001/?sp=1&st=grid | **résolu le 2026-11-29** : JP2 pleine résolution sur `tile.loc.gov`, script `scripts/download_cassini_loc.py` → `cassini_loc/csNNNNNN.jp2` + `index.json` |
| Cassini — Gallica | https://gallica.bnf.fr/selections/fr/html/carte-de-cassini | liste des feuilles et identifiants ark |

Dossier du stage 2024 (dépôt privé CRH-EHESS, non versionné ici) : `cassini.gpkg` (550 998 détections sur l'exemplaire LoC) et les poids `best.pt`,
nécessaires à `scripts/baseline_val.py`, `scripts/zeroshot_sahi.py` et `scripts/build_typologie.py`, sont sur le **dataset HF privé** (avec l'accord des auteurs) ;
le reste (code, vérités terrain recalées sur la LoC) est à demander aux auteurs du stage.

## Jeux de données liés

- **CaSiDD** — Cartographic Sign Detection Dataset, Petitpierre & Jiang, 2025, doi:10.5281/zenodo.16278380, **CC BY 4.0**
  (images : licence de chaque bibliothèque, voir `license_images.md`). **Téléchargé le 2026-12-08** → `casidd/` (v1.0.1, MD5 vérifiés) :
  `images.zip` (665 Mo, 796 extraits, non décompressé), `labels.zip` (format YOLO, 18 572 boîtes : 15 048 train / 3 524 val),
  `classes.txt` (25 classes : les 24 de l'article + `misc`), `yolov10_single_class_model.pt` (détecteur sans classe, pickle → ultralytics seulement).
  `for f in README.md license_images.md classes.txt labels.zip yolov10_single_class_model.pt images.zip; do curl -sSL -o "casidd/$f" "https://zenodo.org/api/records/19046237/files/$f/content"; done`
- **Semap** — Semantic Segmentation Map Dataset, Petitpierre, Gomez Donoso & Kriesel, 2025, doi:10.5281/zenodo.16164781.
- **Cocass augmented** — pré-release de `github.com/CRH-EHESS/cocass-benchmarking` : `Cocass.zip` (1,75 Go), 3 000 extraits réels
  (feuilles 6, 8, 52, 165) + 3 000 synthétiques + annotations COCO. **Sans** le jeu de test F009 ni la version augmentée.
