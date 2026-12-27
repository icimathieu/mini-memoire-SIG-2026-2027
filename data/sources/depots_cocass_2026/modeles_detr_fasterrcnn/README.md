# COCASS models: DETR and Faster R-CNN detectors for symbols on the Cassini map

Weights of two object detectors trained to detect and classify 17 categories of symbols (hamlets, parish churches, castles, mills, gallows…) on the 18th-century Cassini map of France (Library of Congress scans), as part of the [COCASS benchmark](https://github.com/CRH-EHESS/cocass-benchmarking). The best model of the benchmark, a YOLOv10x, is published separately as [YOLASS 1.0](https://huggingface.co/crh-ehess/yolass-1.0) on Hugging Face (AGPL-3.0, as required by Ultralytics).

## Files

| File | Model |
|---|---|
| `faster_rcnn_R50_FPN_cocass17.pth` | Faster R-CNN, ResNet-50 FPN (Detectron2), fine-tuned from the COCO `faster_rcnn_R_50_FPN_3x` model for 100,000 iterations. |
| `faster_rcnn_R50_FPN_cocass17.yaml` | Its Detectron2 configuration. |
| `detr_resnet101_cocass17.zip` | DETR, ResNet-101 backbone (Hugging Face Transformers), fine-tuned from `facebook/detr-resnet-101`: `config.json` + `model.safetensors`. |
| `legend.csv` | The 17 categories (ids 0–16, French names used by the models, English names, supercategories). |

## Training data

Both models were trained on `Cocass_aug` (`ffull_detailed_train.json`: 6,383 crops of 1280 × 1280 px from Cassini sheets 6, 8, 52, 165 and from a synthetic Cassini map generated in QGIS, with augmentations) and validated on `fraw_detailed_val.json` (595 real crops). Datasets: COCASS datasets on Zenodo, [doi:10.5281/zenodo.25494598](https://doi.org/10.5281/zenodo.25494598).

## Evaluation

Test set: 997 crops of sheet 9, never seen during training (21,638 symbols). Predictions with SAHI (confidence ≥ 0.1, filtered), evaluated with FiftyOne at IoU 0.5 (`notebooks/benchmarking.ipynb` in cocass-benchmarking):

| Model | Precision | Recall | F1 | mAP@[.5:.95] (FiftyOne) |
|---|---|---|---|---|
| YOLOv10x (YOLASS 1.0, for reference) | 0.92 | 0.77 | 0.84 | 0.23 |
| Faster R-CNN R50-FPN (this deposit) | 0.88 | 0.74 | 0.80 | 0.20 |
| DETR R101 (this deposit) | 0.80 | 0.76 | 0.78 | 0.15 |

Precision, recall and F1 are micro-averaged over all symbols. Frequent categories (hamlet, house, watermill, parish church) are well detected, rare ones (abbey, calvary, manor house, gallows, priory) poorly.

## Usage

Faster R-CNN with Detectron2:

```python
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor

cfg = get_cfg()
cfg.merge_from_file("faster_rcnn_R50_FPN_cocass17.yaml")
cfg.MODEL.WEIGHTS = "faster_rcnn_R50_FPN_cocass17.pth"
cfg.MODEL.DEVICE = "cpu"  # or "cuda"
predictor = DefaultPredictor(cfg)
outputs = predictor(image_bgr)  # numpy array, H x W x 3
```

DETR with Transformers (unzip first):

```python
from transformers import DetrForObjectDetection, DetrImageProcessor
model = DetrForObjectDetection.from_pretrained("detr_cocass_v2")
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-101")
```

For full map sheets, use sliced inference (SAHI) as in the notebooks of [cocass-benchmarking](https://github.com/CRH-EHESS/cocass-benchmarking).

## Related deposits

- COCASS datasets (training and test data): [doi:10.5281/zenodo.25494598](https://doi.org/10.5281/zenodo.25494598)
- Predictions of YOLASS 1.0 on 174 sheets: [doi:10.5281/zenodo.25494568](https://doi.org/10.5281/zenodo.25494568)

## Authors

- Charles Sutty (CRH, EHESS)
- Charlotte Berthier (CRH, EHESS), ORCID [0009-0004-2219-1474](https://orcid.org/0009-0004-2219-1474)
- Carmen Brando (CRH, EHESS), ORCID [0000-0001-7098-3522](https://orcid.org/0000-0001-7098-3522)
- Bertrand Duménieu (CRH, EHESS), ORCID [0000-0002-2517-2058](https://orcid.org/0000-0002-2517-2058)

Centre de Recherches Historiques (UMR 8558, EHESS / CNRS) and EHESS geomatics platform, 2024.

## License

CC BY-NC 4.0, like the training data. The pre-trained models they derive from (Detectron2 model zoo, `facebook/detr-resnet-101`) are distributed under Apache 2.0.
