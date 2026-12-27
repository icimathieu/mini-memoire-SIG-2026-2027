# Audit : données et vérités terrain, le stage et nous (2026-12-15)

**Question de départ** : quelles données nous manquent par rapport au stage ? Pourquoi ne pas reprendre sa vérité terrain (hors
synthétiques), dont certaines feuilles ont été annotées de façon itérative ? Notre vérité terrain doit-elle être en rectangles sur le raster ?

**Réponse courte** :

- Il nous manque peu de chose : le **jeu de test F9**, les **GeoTIFF géoréférencés de la LoC** et les fichiers intermédiaires du stage.
  Le jeu de validation, lui, **ne manque pas** : c'est le même que le nôtre (595 extraits).
- Les vraies feuilles « gold » du stage sont **F6, F8 et F165**. Ce sont des boîtes ajustées une à une avec leur classe, mais seulement à
  l'intérieur d'extraits de 1 280 px. La **F52 du stage est « silver »** : ce sont les points de Didomena, déplacés automatiquement sur l'image LoC.
- **Aucune donnée du stage ne donne la position des noms écrits sur la carte.** Pour les étapes 3-4, seul Didomena convient.
- La feuille 52 de la LoC est **`data/sources/cassini_loc/cs000052.jp2`** (identifiée le 2026-12-15 par appariement d'images). On a donc le même
  raster que le stage, mais sans son géoréférencement.

## 1. Ce qu'on a, ce qui nous manque

| Donnée du stage | Rôle chez eux | Chez nous | Où |
|---|---|---|---|
| Cocass : 2 971 extraits réels (F6, F8, F52, F165) + 2 925 synthétiques, COCO, découpage entraînement / validation | entraînement et validation | ✅ identique (release publique) | `data/sources/cocass_release/Cocass/` |
| Jeu de validation du run (`Yolass_aug/val`) | métriques de `results.csv` | ✅ **le même** : la release donne `ffull_detailed_train` (5 301) et `ffull_detailed` (5 896) ; la différence = exactement les 595 images de `fraw_detailed_val`, sans recouvrement avec l'entraînement | `data/sources/cocass_release/Cocass/fraw_detailed_val.json` |
| Cocass_aug (+20 % d'images retouchées) | entraînement | ≈ régénéré (graine 42 ; la leur est inconnue) | `data/sources/cocass_release/Cocass_aug/` |
| Conversion YOLO (`Yolass_aug`) | entraînement | ≈ refaite (`scripts/coco2yolo.py` au lieu de pylabel) | `data/yolass_val` (sur chauffage) |
| Modèle `best.pt`, `args.yaml`, `results.csv` | modèle final | ✅ | dossier du stage + dataset HF |
| `cassini.gpkg` (550 998 détections, 174 feuilles) | inférence France | ✅ | idem |
| Points F52 *lowres* (Didomena) et *highres* (LoC) | vérité terrain F52 | ✅ | `resources/ground_truths/` du stage |
| 203 vecteurs d'écart Didomena ↔ LoC | recalage F52 | ✅ | `notebooks/Bertrand/f52_congress_silver_standard/output/` |
| Images LoC des 174 feuilles | inférence | ✅ JP2 non géoréférencés | `data/sources/cassini_loc/` (F52 = `cs000052.jp2`) |
| **GeoTIFF LoC géoréférencés** (`Cassini_NNN_LoC.geotiff`) | inférence, passage pixel ↔ Lambert 93 | ❌ | à demander à Bertrand (sinon à refaire) |
| **Jeu de test F9** (`f009_detailed_updated.json` + image) | comparaison des modèles (diaporama p. 17-18) | ❌ | à demander |
| Prédictions brutes sur la F52 LoC (`predictions_f52_congress/`) | recalage | ❌ | secondaire |
| Points tirés pour les synthétiques (`samples.gpkg`) | chimère QGIS | ❌ (le code est là) | secondaire |
| Fichiers source de l'annotation itérative F6, F8, F165 (feuille entière ?) | annotation | ❌ inconnu | voir § 4 |

**Conséquence pour la diapo 3** : l'écart avec `results.csv` (mAP50 0,786 contre 0,861) ne vient pas d'un autre jeu de validation. Restent
la conversion COCO → YOLO et la version d'ultralytics (8.4 contre 8.2 ; le traitement de YOLOv10 a changé entre les deux). Test possible :
rejouer la validation avec ultralytics 8.2 (quelques minutes sur chauffage).

## 2. Les vérités terrain disponibles

| Jeu | Annoté | Forme | Raster | Qualité | Obtenu |
|---|---|---|---|---|---|
| **Didomena F52** (`data/verites_terrain/vt1234_bnf/f52_gt.json`) | **signes + noms + liens** | points des signes (classe) ; noms : point de départ, taille de police, texte ; lien nom → signe | BnF (ancienne numérisation, celle de Didomena : `original_georeferenced.tif`) | **gold** (saisi sur ce raster) | oui, feuille entière : 4 638 lieux, 4 061 noms |
| Stage F52 *highres* | signes (+ `placename`, le nom du lieu mais pas sa position) | points recalés | LoC (GeoTIFF absent) | **silver** | oui, 4 566 lieux |
| Cocass f052 (extraits) | signes | boîtes de **taille fixe par classe** sur ces points (hameau, château 64 px ; maison, chapelle… 55 ; moulin à eau 37 ; clocher, abbaye 73 × 101 ; bourgs et villes variables — à l'échelle la plus fine des 3) | LoC | **silver** | oui, 994 extraits ; chaque signe vu ≈ 8 fois |
| Cocass f006, f008, f165 (extraits) | signes | **boîtes ajustées à chaque signe + classe** (COCO) | LoC | **gold** | oui, 496 / 988 / 493 extraits ; position des extraits inconnue (replacement en cours) |
| F9 (test) | signes | idem (COCO) | LoC | gold | **non** |
| Synthétiques | signes (noms dessinés par QGIS mais non exportés) | boîtes + classe | chimère | parfait par construction, artificiel | oui, 2 925 extraits |

« Vectorisé » : seul Didomena est un vrai jeu SIG (points en Lambert 93 + raster géoréférencé). Les points *highres* du stage le sont aussi,
mais sur un géoréférencement qu'on n'a pas. Les extraits Cocass ne sont que des images avec des boîtes en pixels.

⚠️ **Les quatre feuilles F6, F8, F52 et F165 ont toutes servi à entraîner `best.pt`.** Mesurer ce modèle sur l'une d'elles est optimiste.
De plus, les extraits se chevauchent et ont été répartis au hasard entre entraînement et validation : un même signe peut apparaître dans les
deux. Seule la F9 est vraiment indépendante.

## 3. Réponses aux questions

**Pourquoi la F52 du stage est-elle « silver » ?** On appelle *gold* une annotation vérifiée par un humain sur l'image même, et *silver* une
annotation produite automatiquement. La F52 du stage est produite ainsi :

1. les points de Didomena ont été saisis sur une **autre image** (l'ancienne numérisation BnF) ;
2. pour les porter sur l'image LoC, Bertrand a lancé YOLO sur la LoC, apparié 203 détections aux points Didomena, puis déformé tous les
   points par plaque mince (`ogr2ogr -tps`) à partir de ces 203 couples ;
3. les 4 363 autres points ont donc une position **interpolée**, que personne n'a vérifiée ; le « nettoyage » SQL ne fait que renommer des
   classes. Le dossier s'appelle d'ailleurs `f52_congress_silver_standard` ;
4. les boîtes Cocass de la F52 sont des carrés de taille fixe posés sur ces points, et non ajustées au signe. Vérifié à l'œil sur un extrait :
   elles tombent sur les signes, avec quelques pixels de décalage, et s'empilent dans les gros villages.

**F6, F8, F165 : a-t-on les boîtes ?** Oui. On a bien des boîtes (x, y, largeur, hauteur + classe, format COCO), mais **dans le repère de
chaque extrait** de 1 280 px. On ne sait pas où chaque extrait a été découpé dans la feuille (le champ `metadata` est vide), ni à quelle échelle.
On ne peut donc pas reconstituer « la feuille 6 entière en rectangles ». Solution possible : retrouver chaque extrait dans le JP2 LoC par
appariement d'images, comme on vient de le faire pour identifier la F52. On aurait alors des rectangles gold sur une partie de chaque feuille
(la partie couverte par les extraits).

**A-t-on le même raster que le stage ?** Oui pour l'image : `cs000052.jp2` est la F52 de la LoC (11 165 × 7 347 px). Leur GeoTIFF fait
11 205 × 7 448 px : c'est probablement le même JP2, redressé lors du géoréférencement. Ce qui nous manque, c'est ce géoréférencement : les
points *highres* sont en Lambert 93 dans le repère de ce GeoTIFF, et non en pixels du JP2.

**Qu'avait fait le stage contre la différence Didomena / LoC ?** Justement ce recalage par plaque mince (silver). Le problème ne vient pas de
l'idée de convertir, mais de la manière :

- peu de points d'appui (203 pour 4 566 lieux) ;
- ces points viennent de détections YOLO, donc imprécises ;
- aucune vérification ;
- et **les noms n'ont pas été déplacés**.

Ce qu'on peut faire mieux, maintenant qu'on a identifié `cs000052.jp2` : **recaler directement l'image Didomena sur l'image LoC**, par
milliers de points d'appui tirés de la gravure elle-même. Les deux images viennent des mêmes cuivres : seuls le papier et la numérisation
diffèrent. Le test d'identification a déjà trouvé 487 correspondances fiables à basse résolution. On applique ensuite la même déformation
aux signes **et** aux noms, puis on vérifie à l'œil sur des tuiles (écart résiduel mesurable).

## 4. « Couches feuille entière » de F6, F8, F165

L'annotation itérative a pu se faire de deux façons, et le dépôt ne dit pas laquelle :

- **sur la feuille entière** : le modèle prédit sur toute la feuille 6, on corrige (QGIS, Roboflow…), puis on découpe des extraits. Il
  existerait alors, sur le poste d'un stagiaire, un fichier « feuille 6 entière » avec toutes les boîtes corrigées. C'est ce que je propose
  de demander ;
- **extrait par extrait** : on corrige directement les prédictions dans chaque extrait. Dans ce cas, les extraits Cocass sont tout ce qui existe.

Indice : `training_yolo.ipynb` télécharge un projet Roboflow « cassini_maps » (version 2), ce qui suggère une correction faite dans Roboflow,
plutôt extrait par extrait.

## 5. Proposition : deux vérités terrain, un format commun

| | **VT-12** (étapes 1-2 : détecter et classer les signes) | **VT-1234** (toutes les étapes) |
|---|---|---|
| Sources | Didomena F52 + extraits gold F6, F8, F165 (+ F9 si Bertrand l'a) | Didomena F52 seule |
| Contenu | boîtes de signes + classe (17 classes) | VT-12 de la F52 + **boîtes des noms** + texte + lien nom → signe |
| Format | **COCO**, comme le stage : `bbox` (x, y, l, h en px) + `category_id` | même COCO, plus une catégorie « toponyme » avec ses attributs `text` et `place_id` (id de la boîte du signe) |
| Ce qu'il faut faire | dériver de Didomena des boîtes de signes à la taille du stage (taille fixe par classe, reprise des extraits f052) | dériver les boîtes des noms (ancrage + longueur + taille de police, puis vérification à l'œil) |
| Raster | **LoC** (`cs000052.jp2`), après recalage Didomena → LoC | **deux formes** : raster BnF (gold, positions d'origine) et raster LoC (silver, recalé) |

Oui, le stage a fait exactement des **boîtes + classe** (COCO, 17 classes). VT-12 garde ce format ; VT-1234 l'étend sans le casser.

**Ordre proposé** :

1. recaler l'image Didomena sur `cs000052.jp2` et vérifier l'écart ;
2. porter les points des signes et les ancrages des noms sur la LoC ;
3. faire les boîtes des signes (VT-12 F52), puis celles des noms (VT-1234) ;
4. en parallèle, demander à Bertrand F9, les GeoTIFF et les éventuels fichiers « feuille entière ».

## Sources

- `context/Lieux_symbolisés_de_Cassini_(stage)/map-symbols-detection-in-historical-maps/resources/ground_truths/` (geojson + SQL)
- `…/notebooks/Bertrand/f52_congress_silver_standard/` (`part1_deviation_vectors.ipynb` : GeoTIFF `Cassini_052_LoC.geotiff` 11 205 × 7 448 px,
  appariement coût = distance × 100 si classes différentes ; `part2_displacement.ipynb` : `ogr2ogr -tps` ; `output/deviation_vectors.gpkg` : 203 vecteurs)
- `…/notebooks/Sutty_pipeline/notebooks/data_processing.ipynb` (découpage entraînement / validation 80/20 au hasard, fusion des JSON),
  `training_yolo.ipynb` (projet Roboflow)
- `context/Lieux_symbolisés_de_Cassini_(stage)/yolov10x_30_ep_640imgs_yolass_aug/args.yaml` et `results.csv`
- `data/sources/cocass_release/Cocass/*.json` (release publique `CRH-EHESS/cocass-benchmarking`)
- Diaporama du stage (GDR-IASIS, 3 oct. 2024), p. 9-11 et 17-18
- Identification de la F52 : SIFT + RANSAC entre le raster Didomena et les 174 JP2 à 1 400 px de large ; `cs000052` : 487 correspondances,
  suivant `cs000169` : 91
