# Symbols of the Cassini map detected with YOLASS 1.0 (174 sheets)

536,154 symbols of inhabited places and man-made structures (hamlets, houses, parish churches, mills, castles, chapels…) automatically detected on 174 sheets of the 18th-century Cassini map of France (Library of Congress edition), with the [YOLASS 1.0](https://huggingface.co/crh-ehess/yolass-1.0) model (YOLOv10x). Each detection has a category among 17, a confidence score, and its position on the map (Lambert-93, EPSG:2154).

These are **raw automatic results, not validated by hand**: use them to explore the map at large, to pre-annotate sheets, or to measure the model, not as ground truth.

![Map of the 536,154 detections: hamlets, houses and other symbols in sepia, mills in blue, parish churches in red](cassini_symbols_map.png)

## Files

| File | Content |
|---|---|
| `cassini_symbols_yolass1.0.gpkg` | Layer `predictions`: one polygon (detected box, EPSG:2154) per symbol, all sheets. |
| `sheets.csv` | Number of predictions per sheet. |
| `coco_predictions_per_sheet.zip` | The predictions in pixel coordinates of each sheet scan, COCO format: `Cassini_NNN_LoC.json` (all detections) and `filtered_Cassini_NNN_LoC.json` (after filtering, source of the GeoPackage). |
| `legend.csv` | The 17 categories (French name used in the data, English name, supercategory). |
| `cassini_symbols_map.png` | Overview map of all detections (sepia: hamlets, houses and other symbols; blue: mills; red: parish churches). |

Columns of the `predictions` layer:

| Column | Meaning |
|---|---|
| `sheet` | Sheet number of the Cassini map. |
| `category`, `category_id`, `supercategory` | Predicted category (see `legend.csv`). |
| `score` | Confidence of the model (0.5–1). |
| `ambiguity` | Overlap of the box with other detections weighted by their scores, times (1 − score): high values flag uncertain or duplicate detections. |
| `bbox_px` | Box in pixel coordinates of the sheet scan, `[x, y, width, height]`. |

## Method

1. Each georeferenced sheet scan (LoC edition, georeferenced by the [GeoHistoricalData](https://github.com/geohistoricaldata) project) was processed with YOLASS 1.0 by sliced inference (SAHI, 640 × 640 px slices) in September 2024 (`notebooks/yolo_evaluating.ipynb` in [cocass-benchmarking](https://github.com/CRH-EHESS/cocass-benchmarking)).
2. Detections were filtered by confidence (≥ 0.5), aspect ratio and overlap (`filter_annotations` in `notebooks/utils/data_cleaning.py`).
3. Boxes were converted to map coordinates with `cocogeo` from the [COCASS package](https://github.com/CRH-EHESS/cocass) using the georeferencing of each scan.

The georeferencing of the scans is approximate: positions are not precise enough to be compared directly with modern maps without checking.

## Quality

On sheet 9, which was not used for training (21,638 annotated symbols), the model reaches a micro-averaged precision of 0.92 and recall of 0.77 at IoU 0.5. Quality depends on the category: hamlets (F1 0.89), houses (0.85), watermills and parish churches (0.74) are reliable; rare categories (abbeys, calvaries, manor houses, gallows, priories) are often missed or confused. Sheets far from the training sheets (6, 8, 52, 165) or with a different colouring may be less well processed.

Predictions per category: hameau 224,129 · maison 196,831 · clocher 38,962 · moulin_a_eau 36,905 · chateau 13,428 · moulin_a_vent 9,541 · chapelle 7,029 · gentilhommiere 4,312 · bourg 1,583 · calvaire_ou_oratoire 1,432 · ville 1,126 · abbaye 597 · prieure 107 · justice 90 · fort 49 · cabane 32 · autre 1.

## Related deposits

- COCASS datasets (training data of YOLASS 1.0): [doi:10.5281/zenodo.25494598](https://doi.org/10.5281/zenodo.25494598)
- COCASS models (DETR, Faster R-CNN): [doi:10.5281/zenodo.25494594](https://doi.org/10.5281/zenodo.25494594)

## Authors

- Charles Sutty (CRH, EHESS)
- Charlotte Berthier (CRH, EHESS), ORCID [0009-0004-2219-1474](https://orcid.org/0009-0004-2219-1474)
- Carmen Brando (CRH, EHESS), ORCID [0000-0001-7098-3522](https://orcid.org/0000-0001-7098-3522)
- Bertrand Duménieu (CRH, EHESS), ORCID [0000-0002-2517-2058](https://orcid.org/0000-0002-2517-2058)

Centre de Recherches Historiques (UMR 8558, EHESS / CNRS) and EHESS geomatics platform.

## License

CC BY-NC 4.0. Map scans: Library of Congress, [g5830m.ghl00001](https://www.loc.gov/resource/g5830m.ghl00001/).
