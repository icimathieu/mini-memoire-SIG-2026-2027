---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - yolov10
  - ultralytics
  - object-detection
  - historical-maps
  - cassini-map
  - digital-humanities
  - cartography
language:
  - fr
  - en
model-index:
  - name: YOLASS 1.0
    results:
      - task:
          type: object-detection
        dataset:
          name: COCASS validation set (Cassini sheets 6, 8, 52, 165)
          type: cocass
        metrics:
          - type: mAP50
            value: 0.897
          - type: mAP50-95
            value: 0.728
      - task:
          type: object-detection
        dataset:
          name: COCASS test set (Cassini sheet 9, unseen in training)
          type: cocass
        metrics:
          - type: mAP50
            value: 0.496
          - type: mAP50-95
            value: 0.304
---

# YOLASS 1.0: symbol detection on the Cassini map

YOLASS (*YOLO CASSINI*) is a YOLOv10x object detector that finds and classifies the symbols of inhabited places and man-made structures on the 18th-century Cassini map of France (*Carte de France*): hamlets, houses, parish churches, castles, abbeys, priories, chapels, watermills, windmills, gallows, calvaries, towns… It was trained on crops of the Library of Congress scans of the map, mixing a few hand-annotated sheets with synthetic maps generated in QGIS ([COCASS](https://github.com/CRH-EHESS/cocass)).

It can be used to index the places of the map at large, to pre-annotate sheets, or as a starting point for other historical maps with similar symbols.

## Files

| File | Content |
|---|---|
| `yolass_1-0.pt` | YOLASS 1.0, 17 categories (Ultralytics 8.2.55, YOLOv10x). |
| `yolass_1-0_agnostic.pt` | Same architecture and data, trained class-agnostic (`single_cls=True`): detects symbols without classifying them (validation mAP50 0.974). |
| `Cocass_aug.zip` | Training and validation data, COCO format (also on Zenodo with the COCASS datasets, [doi:10.5281/zenodo.25494598](https://doi.org/10.5281/zenodo.25494598)). |
| `Yolass_aug.zip` | Same data, YOLO format. |

## Categories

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

## Usage

```bash
pip install "ultralytics>=8.2.55,<8.3" sahi
```

On a crop of a sheet (around 640–1280 px):

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("crh-ehess/yolass-1.0", "yolass_1-0.pt"))
results = model.predict("crop.jpg", imgsz=640, conf=0.5)
results[0].show()
```

On a full sheet (about 11,000 × 7,000 px), use sliced inference:

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(model_type="yolov8", model_path="yolass_1-0.pt",
                                           confidence_threshold=0.5, device="cpu")  # or "cuda:0"
result = get_sliced_prediction("Cassini_009_LoC.tif", model, slice_height=640, slice_width=640,
                               overlap_height_ratio=0.2, overlap_width_ratio=0.2)
coco = result.to_coco_annotations()
```

`cocogeo` from the [COCASS package](https://github.com/CRH-EHESS/cocass/tree/main/cocass_python) turns predictions on a georeferenced sheet into a GIS layer. The predictions of this model on 174 sheets of the map are published on Zenodo, [doi:10.5281/zenodo.25494568](https://doi.org/10.5281/zenodo.25494568).

## Training

- Base model: `yolov10x.pt` (COCO pre-trained), Ultralytics 8.2.55.
- Data: `Yolass_aug`: 6,383 training images (crops of 1280 × 1280 px from Cassini sheets 6, 8, 52, 165 of the Library of Congress edition, from a synthetic Cassini map, and 1,082 augmentations), 595 validation images (real crops only, none in the training set).
- Settings: image size 640, batch 8, up to 30 epochs with early stopping (patience 2), stopped after 26 epochs, mosaic and horizontal flips disabled, other settings at Ultralytics defaults. Trained in August 2024 on an NVIDIA GPU.

Training code: [CRH-EHESS/cocass-benchmarking](https://github.com/CRH-EHESS/cocass-benchmarking) (`notebooks/training_yolo.ipynb`).

## Evaluation

**Validation set** (595 crops of the training sheets, 15,435 symbols; `yolo val imgsz=640`, reproduced on CPU in December 2026):

| | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.949 | 0.819 | 0.897 | 0.728 |
| hameau | 0.975 | 0.952 | 0.975 | 0.842 |
| maison | 0.973 | 0.941 | 0.974 | 0.821 |
| clocher | 0.989 | 0.912 | 0.967 | 0.884 |
| moulin_a_eau | 0.958 | 0.911 | 0.957 | 0.745 |
| moulin_a_vent | 0.974 | 0.912 | 0.967 | 0.785 |
| chateau | 0.958 | 0.853 | 0.931 | 0.796 |
| chapelle | 0.971 | 0.844 | 0.925 | 0.741 |
| bourg | 0.981 | 0.935 | 0.982 | 0.830 |
| ville | 0.958 | 0.886 | 0.948 | 0.816 |
| abbaye | 0.939 | 0.766 | 0.865 | 0.728 |
| gentilhommiere | 0.969 | 0.801 | 0.899 | 0.719 |
| prieure | 0.943 | 0.788 | 0.855 | 0.755 |
| calvaire_ou_oratoire | 0.832 | 0.769 | 0.850 | 0.615 |
| justice | 0.976 | 0.762 | 0.818 | 0.556 |
| fort | 0.992 | 0.778 | 0.963 | 0.747 |
| cabane | 0.801 | 0.608 | 0.709 | 0.468 |
| autre | 0.942 | 0.500 | 0.660 | 0.535 |

Validation crops come from the same sheets as the training crops: these scores are optimistic for new sheets.

**Test set, Ultralytics metrics** (sheet 9, never seen during training: 997 crops of 1280 px, 21,638 symbols; `yolo val imgsz=640`, December 2026): mAP50 **0.496**, mAP50-95 **0.304** averaged over the 14 categories present (precision 0.576, recall 0.477). Per category mAP50: hameau 0.905, maison 0.893, bourg 0.880, moulin_a_eau 0.793, clocher 0.739, chateau 0.609, prieure 0.447, chapelle 0.435, moulin_a_vent 0.379, calvaire_ou_oratoire 0.330, ville 0.282, abbaye 0.159, justice 0.092, gentilhommiere 0.

**Test set, 2024 benchmark** (sheet 9, never seen during training: 997 crops, 21,638 symbols; SAHI + filtering, FiftyOne evaluation at IoU 0.5, 2024 benchmark): micro-averaged precision 0.92, recall 0.77, F1 0.84 (Faster R-CNN: 0.80, DETR: 0.78). Per category, F1 is 0.89 for hamlets, 0.85 for houses, 0.74 for watermills and parish churches, 0.79 for market towns, but 0.18–0.33 for abbeys, calvaries, towns and priories, and 0 for manor houses and gallows.

## Limitations

- Trained on the Library of Congress edition; other editions or colourings of the Cassini map, and other maps, will give lower results without fine-tuning.
- Rare categories (abbey, priory, manor house, gallows, calvary, fort, hut) have few training examples and are often missed or confused with frequent ones.
- Labels and place names written on the map are not read.
- The category names are in French, as in the map legend; see the table above for English names.

## Authors

- Charles Sutty (CRH, EHESS): training and evaluation
- Charlotte Berthier (CRH, EHESS): training data, ORCID [0009-0004-2219-1474](https://orcid.org/0009-0004-2219-1474)
- Carmen Brando (CRH, EHESS), ORCID [0000-0001-7098-3522](https://orcid.org/0000-0001-7098-3522)
- Bertrand Duménieu (CRH, EHESS), ORCID [0000-0002-2517-2058](https://orcid.org/0000-0002-2517-2058)

Centre de Recherches Historiques (UMR 8558, EHESS / CNRS) and EHESS geomatics platform, 2024.

## License

The model weights are distributed under **AGPL-3.0**, the licence of Ultralytics and of the YOLOv10 pre-trained weights they derive from. The datasets `Cocass_aug.zip` and `Yolass_aug.zip` are distributed under **CC BY-NC 4.0**.

## Citation

```bibtex
@misc{yolass2024,
  title        = {{YOLASS} 1.0: symbol detection on the Cassini map},
  author       = {Sutty, Charles and Berthier, Charlotte and Brando, Carmen and Dum{\'e}nieu, Bertrand},
  year         = {2024},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/crh-ehess/yolass-1.0}}
}
```
