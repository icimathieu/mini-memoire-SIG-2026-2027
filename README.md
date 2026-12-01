# Lieux symbolisés dans les cartes anciennes : pictogrammes et toponymes

Mini-mémoire du cours de SIG (M2 Humanités numériques, École nationale des chartes, 2026-2027).
Il repart du travail de détection et de classification des pictogrammes sur la carte de Cassini (stage CRH-EHESS 2024),
le prolonge vers la lecture des toponymes et leur liage aux pictogrammes, et teste le passage à l'atlas de
J.W.A. Jaeger (Francfort, 1789).

![Tâches et architectures](context/docs/schema_taches.svg)

## Contenu

| Chemin | Rôle |
|---|---|
| `context/docs/schema_taches.html` (+ `.svg`) | tâches, architectures comparées, expériences et mesures prévues |
| `context/docs/typologies.txt` | typologie des pictogrammes et des toponymes (Cassini, Jaeger) |
| `data/README.md` | sources, licences, commandes de récupération des données |
| `scripts/download_jaeger_rumsey.py` | 85 images de l'atlas de Jaeger (David Rumsey Map Collection) |
| `scripts/download_cassini_loc.py` | feuilles de Cassini, exemplaire de la Library of Congress |
| `scripts/augment_cocass.py` | régénère le jeu d'entraînement augmenté du stage (`Cocass_aug`) depuis la release publique |
| `scripts/planche_contact.py` | planche contact des JP2 d'un dossier (repérage des feuilles) |
| `scripts/watch_didomena.sh` | veille quotidienne utilisée pendant la panne de Didomena (EHESS), retirée depuis |
| `data/cassini_f52_didomena/` | planche 52 vectorisée (CC BY 3.0 FR) : lieux, toponymes liés, réseaux |

Les images, les poids des modèles et les données du stage ne sont pas versionnés (taille, droits) :
les scripts permettent de les récupérer.

## Environnement

Projet [uv](https://docs.astral.sh/uv/), Python 3.12 : `uv sync`, puis `uv run python scripts/…`.
