# Planche 52 de Cassini vectorisée (Didomena, EHESS)

*A GIS reconstruction of the Cassini « Carte de France » sheet No. 52*, équipe GeoHistoricalData (EHESS / IGN / UCA),
2016-2019 — doi:10.25721/65a8-5q97 (https://didomena.ehess.fr/concern/data_sets/r781wg41t). **Licence CC BY 3.0 FR**.
Récupéré le 2026-11-30 (téléchargement manuel). Versionnés ici : `qgis_project/` sans le raster ni les polices ;
non versionnés : `original_georeferenced.tif` (75 Mo), `publication/` (posters, cartes PNG, sources LaTeX), PDF.

## Contenu de `cassini52_total/qgis_project/data/` (EPSG:2154)

| Couche | Objets | Intérêt pour le mini-mémoire |
|---|---|---|
| `relative_entities.geojson` | 4 325 points | lieux ponctuels avec `type` (hameau 2 246, maison 1 135, moulin à eau 501, château 190, chapelle 92…), `nom`, `incertain`, `ruine` → **T1-T2** |
| `relative_entities_labels.geojson` | 3 752 points | **toponyme** (`etiquette`) + position de l'étiquette + `id_lieu` → lien vers `relative_entities.id` (3 724 lieux nommés, 601 sans toponyme) → **T3-T4** |
| `triangulated_entities.geojson` | 318 points | clochers, bourgs, villes, abbayes… (« chefs-lieux ») ; position de l'étiquette (`X_etiquette`, `Y_etiquette`), texte sur 1 ou 2 lignes (`Etiquette_1`, `Etiquette_2`), taille de police, gras, italique, lien vers la base Cassini EHESS (`noacass`) → **T3-T4** |
| `urban_areas.geojson` | 44 polygones | villes et bourgs (emprises) |
| `landuse`, `hydrographic_network`, `water_areas`, `road_network`, `administrative_boundaries` | — | occupation du sol, réseaux |
| `original_georeferenced.tif` (+ `.tfw`) | 14 010 × 8 833 px, 5,59 m/px | feuille 52 géoréférencée par l'équipe (exemplaire source non précisé dans les fichiers) |

Les positions sont celles de la feuille géoréférencée par GeoHistoricalData : elles ne tombent pas exactement sur
l'exemplaire LoC. Le stage 2024 a recalé ces points sur le GeoTIFF LoC de la feuille 52 (vecteurs de déviation + TPS,
`notebooks/Bertrand/f52_congress_silver_standard/`) : d'où les vérités terrain `f52_highres_*` (4 566 points).
