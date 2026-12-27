# Données mobilisées

Trois sous-dossiers :
- **`sources/`** : les données **telles que reçues**, non modifiées, une source par dossier, puis un dossier par carte ou feuille ;
- **`intermediaires/`** : nos étapes de travail (conversion en pixels, recalage, extraits replacés) ;
- **`verites_terrain/`** : nos données de travail **finales** : `vt12/` et `vt1234/` (vérités terrain, prêtes pour l'entraînement et l'évaluation), `geolocalisation_loc/` (les 174 feuilles avec leurs coordonnées, Lambert-93).

Relevé du **2026-11-24**, mis à jour le 2026-12-27. Les images lourdes ne sont pas versionnées : elles se retéléchargent avec les scripts de `scripts/`.
**Copie complète** (images, jeux d'entraînement, vérité terrain, sorties) : dataset Hugging Face **privé** `brouillonbrutal/mini-memoire-SIG-2026-2027`
(membres de l'organisation), même arborescence que ce dépôt : `hf download brouillonbrutal/mini-memoire-SIG-2026-2027 --repo-type dataset --local-dir .`

| Dossier | Source | État |
|---|---|---|
| `sources/jaeger_rumsey/` | *Grand Atlas d'Allemagne en LXXXI feuilles*, J.W.A. Jaeger, Francfort-sur-le-Main, 1789 — David Rumsey Map Collection | ✅ 85 images sur 85 (1,4 Go) |
| `sources/jaeger_mtak/` | Jaeger, **feuille LXXII seule**, exemplaire MTAK (Budapest), feuille à plat 400 dpi | ⚫ téléchargée puis supprimée le 2026-12-01 (rediffusion non autorisée) |
| `sources/cassini_bnf_ign/` | Carte de Cassini, exemplaire BnF géoréférencé par l'IGN (2025), flux WMTS de la Géoplateforme | ✅ capacités du service + extrait de la feuille 52 (12 193 × 7 876 px, 250 Mo) + `cassini_bnf_ign.wmts.xml` (toute la France, lisible par GDAL/QGIS sans téléchargement) |
| `sources/cassini_loc/` | Carte de Cassini, exemplaire de la Library of Congress (utilisé pour les stages 2024) | ✅ 174 feuilles JP2 (cs000001–cs000175 sauf cs000160), 2,7 Go, non géoréférencées — `scripts/download_cassini_loc.py` |
| `sources/cassini_bnf_gallica/` | Carte de Cassini, exemplaire source de la BnF sur Gallica | ❌ accès automatique refusé (HTTP 403, blocage Cloudflare) |
| `sources/cocass_release/` | Jeu d'entraînement du stage (release « Cocass augmented » de `CRH-EHESS/cocass-benchmarking`, MIT) | ✅ `Cocass/` (6 000 images, COCO) + `Cocass_aug/` régénéré par `scripts/augment_cocass.py` |
| `sources/depots_cocass_2026/` | Dépôts publiés par l'équipe du stage le 2026-12-21 (CC BY-NC 4.0 ; modèle AGPL-3.0) : `donnees/` ([Zenodo 25494598](https://doi.org/10.5281/zenodo.25494598) : annotations vectorielles de F6, F8, F9, F52, F165, **test F9**, projets QGIS et GeoTIFF, jeux COCO et YOLO), `detections_174_feuilles/` ([25494568](https://doi.org/10.5281/zenodo.25494568)), `modeles_detr_fasterrcnn/` ([25494594](https://doi.org/10.5281/zenodo.25494594)), `yolass-1.0/` ([Hugging Face](https://huggingface.co/crh-ehess/yolass-1.0)) | ✅ téléchargés le 2026-12-26, MD5 vérifiés — `scripts/download_depots_cocass.py` |
| `sources/casidd/` | CaSiDD v1.0.1 (Petitpierre & Jiang, CC BY 4.0) + détecteur YOLOv10 sans classe | ✅ voir plus bas |
| `sources/cassini_f52_didomena/` | Données SIG de la planche n° 52 de Cassini (Didomena, EHESS) | ✅ récupéré le 2026-11-30 (CC BY 3.0 FR) : lieux, **toponymes liés aux lieux**, réseaux, raster géoréférencé — voir `sources/cassini_f52_didomena/README.md` |

## `intermediaires/`

| Dossier | Contenu | Raster | Script |
|---|---|---|---|
| `f52_didomena_bnf/` | Didomena F52 converti en pixels du raster Didomena (numérisation BnF) : 4 638 lieux, 4 061 toponymes (point d'ancrage), liens ; `tiles.json` + tuiles JPG non versionnées. Étape de passage vers la LoC (`f52_didomena_loc`) ; on ne s'en sert plus directement (décision du 2026-12-15) | BnF | `scripts/build_f52_gt.py` |
| `f52_didomena_loc/` | Les mêmes points recalés sur `sources/cassini_loc/cs000052.jp2` par la gravure (plaque mince sur 10 830 points d'appui ; erreur médiane 1,4 px) ; images de contrôle | LoC | `scripts/recale_didomena_loc.py` |
| `stage_cocass_loc/` | Annotations Cocass du stage (F6, F8, F165 gold ; F52 silver) : chaque extrait retrouvé dans son JP2 LoC (SIFT + affine, ~0,55 px), boîtes reportées sur la feuille et dédoublonnées (`fNNN_loc.json`, COCO + `emprises` des extraits) | LoC | `scripts/locate_cocass_crops.py` |
| `stage_vecteurs_loc/` | Annotations vectorielles publiées par le stage (EPSG:2154), reportées en px des JP2 LoC : F6 1 072, F8 3 796, F9 2 863, F52 4 561, F165 506. GeoTIFF ↔ JP2 par SIFT + plaque mince, erreur médiane 0,23 à 0,34 px sur blocs tenus à l'écart. **Remplace `stage_cocass_loc/` pour les signes** (mêmes boîtes à 0,2 px près, + 184 signes hors des extraits) ; `stage_cocass_loc/` sert encore à la position des extraits et au calcul des tailles | LoC | `scripts/annotations_vers_loc.py` |
| `complements_vt12.json` | Signes oubliés, 1re série (contrôle du 2026-12-15, zone des extraits), relue le 2026-12-27 | LoC | `scripts/viewer_complements.py`, puis `scripts/viewer_revue_complements.py` |
| `candidats_yolass.json`, `complements_yolass.json` | 2e série : 125 détections publiées de YOLASS 1.0 sans annotation en face (F9 89, F8 18, F6 9, F165 9), et leur relecture (finie le 2026-12-27). Les deux séries ensemble : 216 signes ajoutés (F8 90, F9 69, F165 44, F6 13) | LoC | `scripts/candidats_yolass.py`, `scripts/viewer_revue_complements.py --serie 2` |
| `f52_noms_rectangles.json` | Rectangles des noms de la F52, refaits d'après le rendu des étiquettes du projet QGIS Didomena, en px BnF et LoC | BnF + LoC | `scripts/rectangles_noms.py` |

## `verites_terrain/`

Les données synthétiques du stage sont dans `sources/cocass_release/` ; leur version à boîtes de taille fixe est dans `vt12/`.

| Dossier | Contenu | Raster | Qualité | Script |
|---|---|---|---|---|
| `vt12/` | **VT-12** (étapes 1-2 : signes + classes), COCO, **16 classes** : celles du stage sans « cabane », fondue dans « autre » le 2026-12-27 (`classe_stage` garde la trace ; le numéro 12 reste vide, les autres ne bougent pas). 13 091 signes, oublis relus compris (`regle` = `ajout_relu`). `f006` (1 085), `f008` (3 886), `f165` (550), `f009` (2 932) (gold, feuilles entières, boîtes du stage recentrées ; `zone_extraits` = emprise des extraits ; chaque annotation a un `centre`), `f052` (lieux Didomena recalés, silver, feuille entière), `synthetiques.json` (2 925 images du stage, non versionné), `tailles_classes.json` (la règle), `test_f009.json` (997 extraits de F9 avec ces étiquettes, `scripts/build_test_f009.py`), `jeu_sans_f165/` (ancien découpage), **`decoupage/` = le découpage de référence des étapes 1-2, 80 / 10 / 10** (10 465 / 1 322 / 1 304 signes) : blocs de 1 280 px tirés dans les cinq feuilles, sans signe partagé ; synthétiques à l'entraînement seulement (`scripts/build_decoupage.py` ; `train.json` non versionné, refait par le script). Les oublis entrent dès qu'ils sont relus | LoC (+ synthétiques) | gold + silver | `scripts/build_vt12.py` |
| `vt1234/` | **VT-1234** (étapes 1-4), F52 seule, `f52.json` (COCO) : 4 638 signes (boîtes de `vt12/f052`) + 4 060 noms (catégorie 17 « toponyme » : rectangle du rendu Didomena, calé sur l'encre pour 1 053 d'entre eux ; texte, lignes, `signe` = signe relié) ; 606 signes sans nom | LoC | silver | `scripts/build_vt1234.py` |

**Rectangles des noms** : rendu des étiquettes refait d'après le projet QGIS Didomena (police EB Garamond d'origine, taille, espacement, position par rapport au point), reporté sur la LoC par la plaque mince. Écart au nom gravé : médiane ~9 px, p90 ~26 px (noms de 30-45 px de haut) ; pas de biais global. Limites : abréviations en exposant (rectangle un peu large), noms écrits sur une ligne par Didomena mais gravés sur deux, ~6 noms inclinés.

**Règle des boîtes des signes** : une boîte de **taille fixe par classe, centrée sur le signe**. Tailles = largeur et hauteur médianes des boîtes
tracées à la main sur F6, F8, F165, en px LoC (hameau 54 × 54, maison 44 × 43, moulin à eau 32 × 32, clocher 61 × 80, château 54 × 54,
moulin à vent 45 × 55, calvaire 27 × 31…). Bourg, ville et « autre » restent de taille variable. Synthétiques : taille fixe × zoom
de l'image (estimé sur ses boîtes ; médiane 1,48). Les tailles du stage (F52 : hameau 48, maison 41, moulin à eau 28, clocher 55 × 76) étaient ~10 % plus petites.

## `verites_terrain/geolocalisation_loc/`

Les feuilles de la Library of Congress géolocalisées en Lambert-93 (EPSG:2154), par appariement de la gravure avec une carte de Cassini déjà géoréférencée par l'IGN (`scripts/geolocaliser_loc.py`) : l'exemplaire de la BnF, ou l'« exemplaire du roi » pour 37 feuilles où il donne nettement plus de points (planches regravées ou retouchées entre deux tirages ; colonne `exemplaire`).

| Élément | Contenu |
|---|---|
| `points_appui/NNN.json` | points d'appui (px du JP2 et mètres), zone fiable, erreur sur blocs tenus à l'écart |
| `geotiff/NNN.tif` | feuille redressée, 7,3 m/px, transparente hors de la zone fiable ; **non versionné**, se refait avec le script |
| `rapport.csv` | une ligne par feuille : points, erreur médiane, p90, max, échelle, rotation |
| `controle_eglises.json` | contrôle indépendant sur les 5 feuilles annotées : clochers face aux églises actuelles (BD TOPO), nous et le stage |

## `sources/jaeger_rumsey/`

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

## `sources/cassini_bnf_ign/`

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
| Cassini — Library of Congress | https://www.loc.gov/resource/g5830m.ghl00001/?sp=1&st=grid | **résolu le 2026-11-29** : JP2 pleine résolution sur `tile.loc.gov`, script `scripts/download_cassini_loc.py` → `sources/cassini_loc/csNNNNNN.jp2` + `index.json` |
| Cassini — Gallica | https://gallica.bnf.fr/selections/fr/html/carte-de-cassini | liste des feuilles et identifiants ark |

Dossier du stage 2024 (dépôt privé CRH-EHESS, non versionné ici) : `cassini.gpkg` (550 998 détections sur l'exemplaire LoC) et les poids `best.pt`,
nécessaires à `scripts/baseline_val.py`, `scripts/zeroshot_sahi.py` et `scripts/build_typologie.py`, sont sur le **dataset HF privé** (avec l'accord des auteurs) ;
le reste (code, vérités terrain recalées sur la LoC) est à demander aux auteurs du stage.

## Jeux de données liés

- **CaSiDD** — Cartographic Sign Detection Dataset, Petitpierre & Jiang, 2025, doi:10.5281/zenodo.16278380, **CC BY 4.0**
  (images : licence de chaque bibliothèque, voir `license_images.md`). **Téléchargé le 2026-12-08** → `sources/casidd/` (v1.0.1, MD5 vérifiés) :
  `images.zip` (665 Mo, 796 extraits, non décompressé), `labels.zip` (format YOLO, 18 572 boîtes : 15 048 train / 3 524 val),
  `classes.txt` (25 classes : les 24 de l'article + `misc`), `yolov10_single_class_model.pt` (détecteur sans classe, pickle → ultralytics seulement).
  `for f in README.md license_images.md classes.txt labels.zip yolov10_single_class_model.pt images.zip; do curl -sSL -o "sources/casidd/$f" "https://zenodo.org/api/records/19046237/files/$f/content"; done`
- **Semap** — Semantic Segmentation Map Dataset, Petitpierre, Gomez Donoso & Kriesel, 2025, doi:10.5281/zenodo.16164781.
- **Cocass augmented** — pré-release de `github.com/CRH-EHESS/cocass-benchmarking` : `Cocass.zip` (1,75 Go), 3 000 extraits réels
  (feuilles 6, 8, 52, 165) + 3 000 synthétiques + annotations COCO. **Sans** le jeu de test F009 ni la version augmentée.
