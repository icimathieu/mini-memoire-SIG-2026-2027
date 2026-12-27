# COCASS datasets: annotated and synthetic data for symbol detection on the Cassini map

Training and evaluation data for detecting and classifying the symbols of inhabited places and man-made structures (hamlets, parish churches, castles, mills, gallows…) on the 18th-century Cassini map of France, as scanned by the Library of Congress. The datasets mix crops of hand-annotated map sheets with crops of synthetic maps generated in QGIS. They were used to train the detection models of the [COCASS benchmark](https://github.com/CRH-EHESS/cocass-benchmarking) and the [YOLASS 1.0](https://huggingface.co/crh-ehess/yolass-1.0) model.

The deposit also contains the material needed to produce new datasets with the [COCASS pipeline](https://github.com/CRH-EHESS/cocass): vector annotations, QGIS projects of the annotated sheets and of the synthetic maps, and the inputs of the synthetic-place sampler.

## Files

| File | Content |
|---|---|
| `legend.csv` | The 17 categories (`id`, French `name` used in all files, English `name_en`) and their 4 supercategories. |
| `annotations_LoC_sheets.gpkg` | Vector ground truth: 12,798 symbol boxes on 5 sheets (6, 8, 9, 52, 165), EPSG:2154. |
| `coco_Cocass.zip` | Base dataset, COCO format: 5,896 crops (1280 × 1280 px) of sheets 6, 8, 52, 165 and of the synthetic Cassini map, 159,108 boxes, with train/validation splits. |
| `coco_Cocass_aug.zip` | `Cocass` + 1,082 augmented training images: training set of the published models. |
| `yolo_Yolass_aug.zip` | `Cocass_aug` in YOLO format (6,383 training / 595 validation images). |
| `coco_test_sheet009.zip` | Test set: 997 crops of sheet 9 (never used for training), 21,638 boxes, with their georeferencing. |
| `qgis_sheets_006_008_009_165.zip` | QGIS projects of the annotated sheets (georeferenced scan + annotations) and the annotation guide. |
| `qgis_sheet052.zip` | QGIS projects of sheet 52 (low- and high-resolution annotations, georeferenced LoC scan). |
| `qgis_synth_cassini.zip` | Synthetic map in the style of the Cassini map (background layers, sampled symbols, SVG symbols, textures). |
| `qgis_synth_gallica.zip` | Synthetic map with symbols collected from other 18th-century maps (Gallica), for generalisation. |
| `pipeline_inputs.zip` | Inputs of `pipeline/1_sample_synthetic_places.ipynb`: 10 km grid, points along rivers, legend, Cassini place names (GeoHistoricalData), sheet 52 annotations. |

## Legend

| id | name | English | supercategory |
|---|---|---|---|
| 0 | hameau | hamlet | settlement |
| 1 | moulin_a_eau | watermill | manmade_struct |
| 2 | clocher | parish church | settlement |
| 3 | chateau | castle | settlement |
| 4 | abbaye | abbey | settlement |
| 5 | maison | house | settlement |
| 6 | chapelle | chapel | manmade_struct |
| 7 | bourg | market town | built_area |
| 8 | calvaire_ou_oratoire | calvary or oratory | manmade_struct |
| 9 | gentilhommiere | manor house | settlement |
| 10 | justice | gallows | manmade_struct |
| 11 | ville | town | built_area |
| 12 | cabane | hut | manmade_struct |
| 13 | prieure | priory | settlement |
| 14 | moulin_a_vent | windmill | manmade_struct |
| 15 | fort | fort | manmade_struct |
| 16 | autre | other | other |

*Detailed* files use these 17 categories; *coarse* files use the supercategories (0 settlement, 1 manmade_struct, 2 built_area, 3 other).

## Sources

- **Map scans**: *Carte de France* (Cassini map), Library of Congress edition, [loc.gov g5830m.ghl00001](https://www.loc.gov/resource/g5830m.ghl00001/), no known restrictions on publication. The georeferenced GeoTIFFs (EPSG:2154) in the QGIS projects come from the [GeoHistoricalData](https://github.com/geohistoricaldata) project; their georeferencing is approximate.
- **Sheet 52**: fully vectorised on the BnF/EHESS scan by Abadie et al. (2019), [doi:10.7910/DVN/XP8J6P](https://doi.org/10.7910/DVN/XP8J6P) (CC0), then transferred to the LoC sheet (see below).
- **Synthetic maps**: backgrounds assembled from vector data (hydrography and contour lines from IGN BD TOPO®, Licence Ouverte 2.0; roads, built-up areas, forests, heathland, vineyards and marshes from the vectorisations of the Cassini map by the [GeoHistoricalData](https://github.com/geohistoricaldata) project), random symbol locations labelled with Cassini place names from [GeoHistoricalData](https://github.com/geohistoricaldata), and SVG symbols drawn after the Cassini legend.

## How the data were made

### Annotated sheets (`annotations_LoC_sheets.gpkg`)

Columns: `sheet`, `category`, `category_id`, `supercategory`, `checked`, `source`; geometry: the box of the symbol, in metres (EPSG:2154).

- **Sheets 6, 8, 9, 165**: predictions of an early detection model, corrected by hand in QGIS (geometry and category), and completed with the missed symbols. `checked` is true when the annotation was validated; every symbol of the sheet is annotated. The protocol (in French) is in `qgis_sheets_006_008_009_165.zip` (`sheetNNN/README.md`).
- **Sheet 52** (silver standard): the annotations of Abadie et al. (2019) were mapped to the COCASS legend (`sql/` in the COCASS repository) and moved onto the LoC sheet with deviation vectors computed from model detections and checked by hand (`notebooks/f52_silver_standard/`). Boxes have a fixed size per category; they are less precise than on the other sheets.

| | 6 | 8 | 9 | 52 | 165 |
|---|---|---|---|---|---|
| boxes | 1,072 | 3,796 | 2,863 | 4,561 | 506 |

### Synthetic maps

Random places are sampled cell by cell over France with category frequencies estimated on sheet 52 (watermills only along rivers) and drawn with SVG symbols copying the Cassini legend, over a background imitating the map. Their boxes are exported from QGIS (`sorties_geococo/coco_detailed.geojson`). `synth_cassini` reproduces the Cassini style; `synth_gallica` uses black-and-white backgrounds and symbols collected from other 18th-century maps.

### COCO datasets

Random square boxes were drawn over each source (annotated sheets and synthetic map), rendered as 1280 × 1280 px JPEG images and annotated with `cocoficator` (COCASS package), which intersects the image footprints with the vector annotations.

`coco_Cocass.zip` (folder `Cocass/`):

- `images/`: `f006_N.jpg`, `f008_N.jpg`, `f052_N.jpg`, `f165_N.jpg` (crops of the LoC sheets) and `synthetic_N.jpg` (synthetic Cassini map);
- `fNNN_detailed.json` / `fNNN_coarse.json`: one source (`fsynth` = synthetic);
- `fraw_detailed*.json`: the four real sheets; `ffull_detailed*.json`: real sheets + synthetic;
- `*_train.json` / `fraw_detailed_val.json`: split used for training; the validation set (595 images, 15,435 boxes) only contains real crops, none of which is in the training set.

`coco_Cocass_aug.zip` (folder `Cocass_aug/`): same images plus `*_augmented.jpg` (augmentations of training images only, with albumentations); `ffull_detailed_train.json` (6,383 images) and `fraw_detailed_val.json` (595 images). `fraw_detailed_val2.json` and `fraw_detailed_val_updated.json` contain the same validation images and boxes, with minor format variants (annotation ids, extra fields).

`yolo_Yolass_aug.zip`: `Cocass_aug` converted to YOLO format (`train/`, `val/`, `data.yaml`).

`coco_test_sheet009.zip` (folder `test_sheet009/`): `detailed.json`, `coarse.json`, `images/` with a `.aux.xml` file per image giving its georeferencing.

Note: validation crops come from the same sheets as training crops (but are different images), so validation scores are higher than on a new sheet. Use the sheet 9 test set to estimate performance on unseen sheets.

### Class balance

Boxes per category in `Cocass` (`ffull_detailed.json`): hameau 57,733 · maison 41,320 · moulin_a_eau 12,165 · clocher 9,000 · moulin_a_vent 7,590 · chapelle 6,862 · chateau 5,445 · calvaire_ou_oratoire 4,432 · justice 2,912 · gentilhommiere 2,761 · abbaye 2,697 · cabane 2,494 · prieure 2,473 · ville 646 · bourg 463 · fort 100 · autre 15.

## Usage

```bash
unzip coco_Cocass_aug.zip       # COCO: Cocass_aug/images + JSON files
unzip yolo_Yolass_aug.zip       # YOLO: yolo train data=Yolass_aug/data.yaml model=yolov10x.pt imgsz=640
```

QGIS projects open with QGIS ≥ 3.34 once unzipped (all paths are relative). To render new crops from them and build new datasets, follow the [COCASS pipeline](https://github.com/CRH-EHESS/cocass/tree/main/pipeline) (`cocass_python/cocass/qgis/render_boxes.py`).

## Related deposits

- COCASS models (DETR, Faster R-CNN) trained on these data: [doi:10.5281/zenodo.25494594](https://doi.org/10.5281/zenodo.25494594)
- Predictions of YOLASS 1.0 on 174 sheets: [doi:10.5281/zenodo.25494568](https://doi.org/10.5281/zenodo.25494568)

## Authors

- Charlotte Berthier (CRH, EHESS), ORCID [0009-0004-2219-1474](https://orcid.org/0009-0004-2219-1474)
- Charles Sutty (CRH, EHESS)
- Carmen Brando (CRH, EHESS), ORCID [0000-0001-7098-3522](https://orcid.org/0000-0001-7098-3522)
- Bertrand Duménieu (CRH, EHESS), ORCID [0000-0002-2517-2058](https://orcid.org/0000-0002-2517-2058)

Centre de Recherches Historiques (UMR 8558, EHESS / CNRS) and EHESS geomatics platform, 2024.

## License

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The sheet 52 annotations derive from Abadie et al. (2019), CC0.

## References

Abadie, N., Baciocchi, S., Boivin, P., Chadeyron, J., Cristofoli, P., Delaveau, J.-M., Duménieu, B., Gomis, S., Gribaudi, M., Langlois, I., Motte, C., Perret, J., Vouloir, M.-C. (2019). *A GIS reconstruction of the Cassini "Carte de France" sheet No. 52*. Harvard Dataverse. https://doi.org/10.7910/DVN/XP8J6P
