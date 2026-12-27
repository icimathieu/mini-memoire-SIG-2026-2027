# Lieux symbolisés dans les cartes anciennes : pictogrammes et toponymes

Mini-mémoire du cours de SIG (M2 Humanités numériques, École nationale des chartes, 2026-2027).
Il repart du travail de détection et de classification des pictogrammes sur la carte de Cassini (stage CRH-EHESS 2024),
le prolonge vers la lecture des toponymes et leur liage aux pictogrammes, et teste le passage à l'atlas de
J.W.A. Jaeger (Francfort, 1789).

![Stratégies envisagées : traitements et données échangées](context/docs/schema_pipelines.png)

## Contenu

| Chemin | Rôle |
|---|---|
| `context/docs/schema_pipelines.png` (`scripts/schema_pipelines.py`) | stratégies A, B, C : traitements en boîtes, données sur les flèches |
| `data/README.md` | sources, licences, commandes de récupération des données |
| `scripts/download_jaeger_rumsey.py` | 85 images de l'atlas de Jaeger (David Rumsey Map Collection) |
| `scripts/download_cassini_loc.py` | feuilles de Cassini, exemplaire de la Library of Congress |
| `scripts/augment_cocass.py` | régénère le jeu d'entraînement augmenté du stage (`Cocass_aug`) depuis la release publique |
| `scripts/coco2yolo.py`, `scripts/baseline_val.py`, `scripts/zeroshot_sahi.py` | conversion COCO→YOLO, validation du modèle du stage, inférence SAHI sur une image entière |
| `scripts/run_etapes_1_2.sh` | lanceur des étapes 1-2 sur GPU (enchaîne les trois scripts ci-dessus, avec les réglages utilisés) |
| `scripts/build_f52_gt.py` | vérité terrain T1-T4 de la feuille 52 (lieux, toponymes, liens) en pixels + tuiles 1280 px → `data/intermediaires/f52_didomena_bnf/` |
| `scripts/link_oracle.py` | liage toponyme → lieu à détection parfaite (règles de proximité, niveau de référence) |
| `context/docs/typologie_cas_cassini.xlsx` (`scripts/build_typologie.py`) | typologie des cas sur la F52, avec vignettes : pictogrammes et leurs combinaisons, toponymes, liage, erreurs YOLO (étapes 1-2), erreurs des règles de proximité |
| `context/docs/typologie_cas_jaeger.xlsx` (`scripts/build_typologie_jaeger.py`) | observations sur Jaeger (piste mise de côté), **même forme** que le classeur Cassini (mêmes feuilles et colonnes, en grande partie vide) : les 34 signes de la légende (feuille LXXXI) avec vignettes, toponymes, cas de liage, erreurs du zéro-shot YOLO sur la feuille VIII |
| `scripts/download_depots_cocass.py` | dépôts publiés par l'équipe du stage le 21 déc. 2026 (Zenodo, Hugging Face), avec contrôle MD5 |
| `scripts/annotations_vers_loc.py` | annotations vectorielles du stage (F6, F8, F9, F52, F165) reportées en pixels des images de la Library of Congress |
| `scripts/build_vt12.py`, `scripts/build_vt1234.py` | vérités terrain finales : signes et classes (5 feuilles) ; signes, noms et liens (F52) |
| `scripts/build_test_f009.py`, `scripts/run_test_f009.sh`, `scripts/noter_predictions.py` | test des détecteurs sur la feuille 9, jamais vue à l'entraînement |
| `scripts/build_decoupage.py`, `scripts/run_etapes12.sh`, `scripts/detecter_feuilles.py`, `scripts/noter_feuilles.py` | étapes 1-2 : découpage 80 / 10 / 10 par blocs sur les cinq feuilles, entraînement, détection sur feuilles entières, notation |
| `scripts/vignettes_noms.py`, `scripts/lire_noms.py`, `scripts/noter_lecture.py`, `scripts/suivi_lecture.sh` | étape 3 en oracle : lecture de 500 noms de la F52 dont on donne le rectangle (`suivi_lecture.sh` : relance automatique et rapport horaire) |
| `scripts/liage_baseline.py`, `scripts/carte_densites.py` | étape 4 en oracle : liage nom → signe ; zones de densité de la F52 |
| `reports/` | audit des vérités terrain, recherches documentées (liage, lecture des noms) |
| `latex/` | le mini-mémoire (`cd latex && latexmk`) |
| `scripts/candidats_yolass.py`, `scripts/viewer_revue_complements.py` | recherche et relecture à la main des signes oubliés |
| `scripts/geolocaliser_feuille.py`, `scripts/viewer_calage.py` | essai de géolocalisation sur la feuille 9, et visualiseur en fondu (http://127.0.0.1:8767) |
| `scripts/geolocaliser_loc.py`, `scripts/controler_geolocalisation.py` | géolocalisation des 174 feuilles (`data/verites_terrain/geolocalisation_loc/`), et contrôle par les églises actuelles |
| `scripts/annexe_signes.py` | exemples de signes de l'annexe A (5 par classe) |
| `scripts/planche_contact.py` | planche contact des JP2 d'un dossier (repérage des feuilles) |
| `scripts/watch_didomena.sh` | veille quotidienne utilisée pendant la panne de Didomena (EHESS), retirée depuis |
| `data/sources/cassini_f52_didomena/` | planche 52 vectorisée (CC BY 3.0 FR) : lieux, toponymes liés, réseaux |

Les images, les poids des modèles et les données du stage ne sont pas versionnés (taille, droits) :
les scripts permettent de les récupérer. Une copie complète des données et des sorties est sur le dataset Hugging Face **privé** `brouillonbrutal/mini-memoire-SIG-2026-2027`
(même arborescence ; voir `data/README.md`). Les poids `best.pt` et `cassini.gpkg` du stage y sont aussi, avec l'accord de ses auteurs (usage interne à l'organisation).

## Environnement

Projet [uv](https://docs.astral.sh/uv/), Python 3.12 : `uv sync`, puis `uv run python scripts/…`.
