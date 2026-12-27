# Text spotting (detection + recognition) on historical maps — state at 27 December 2026

Reading guide. No model was downloaded or run. "Link live" = the page answered and showed the expected file name on 27 Dec 2026; it does not prove the model works.
Metrics differ between editions and must not be mixed:
- **MapText 2024 F-score, task 3** = word found (IoU > 0.5) **and** transcribed exactly.
- **MapText 2025 H-mean, task 3** = harmonic mean of detection precision, recall, tightness (mean IoU) and character accuracy. No exact match needed, so numbers are much higher.
- **E2E None / Full** (PALETTE paper) = end-to-end score without / with a lexicon.

## 1. Which models or pipelines exist, and which can be downloaded and run today?

### Takeaway
Three map-trained spotters have public weights whose links are live: **MapTextPipeline** (DeepSolo + ViTAEv2-S, the 2024 winner on Rumsey), **Self-Sequencer** (EPFL, DeepSolo + Swin, joint 2025 winner, archived 14 Dec 2026), and **mapKurator spotter-v2** (TESTR-like). The first two are wrapped by **MapReader** 1.8.3, the most maintained entry point. **PALETTE**, the best published on Rumsey-309, is no longer distributed publicly.

### Cited Findings

**Comparison table** (sources in the bullets below)

| Tool | Reads text? | Map-trained weights public? | Licence | Alphabet | Verdict |
|---|---|---|---|---|---|
| MapTextPipeline (Bilibili) | yes | **yes**, 140.8 MB, Google Drive + HF mirrors | AdelaiDet, non-commercial | 147 characters + unknown, some French accents | **first to try** |
| Self-Sequencer (EPFL) | yes + groups words | **yes**, ~1.23 GB archive, Google Drive | MIT; bundled detector non-commercial | 96 (English letters, no accents) | **second to try**; also gives multi-word names |
| mapKurator spotter-v2 | yes | **yes**, Google Drive | CC BY-NC 2.0 | English model | possible, older, repo idle since June 2024 |
| PALETTE | yes | **no** (Docker access token no longer distributed) | not stated | 96 | not usable without contacting authors |
| MapText Strong Pipeline 2025 (DNTextSpotter) | yes | map weights **not found**; scene-text weights public | non-commercial | not checked | code + generic weights only |
| CREPE + BezierCurve (Naver) | yes + linking | not found | — | — | not usable |
| DeepSolo, TESTR, TiCLS | yes | scene-text weights only | non-commercial / Apache-2.0 / no licence file seen | — | starting points for fine-tuning only |
| Hi-SAM | **no** (segmentation) | HierText only | Apache-2.0 | — | could mask text, cannot read |
| LIGHT | no (links words) | yes | no licence shown by GitHub | — | optional add-on for multi-word names |

**MapTextPipeline**
- Code and fine-tuned Rumsey weights `rumsey-finetune.pth`; "one of the current leaders in the MapText competition"; the MapReader fork was pushed in Nov 2026. — [MapReader fork](https://github.com/maps-as-data/MapTextPipeline)
- Author repo also gives a pre-trained checkpoint to fine-tune from, and the command `tools/train.py --config-file configs/ViTAEv2_S/rumsey/final_rumsey.yaml --num-gpus 2`; environment Python 3.8, PyTorch 2.0.1, CUDA 11.7, Detectron2. — [author repo](https://github.com/yyyyyxie/MapTextPipeline)
- Mirrors of the same file name and size (140.8 MB) on Hugging Face. — [rwood-97](https://huggingface.co/rwood-97/MapTextPipeline_rumsey), [ww357, Aug 2026, licence "adelaidet"](https://huggingface.co/ww357/MapTextPipeline-Rumsey)
- Licence file: "AdelaiDet for non-commercial purposes"; README: 2-clause BSD "for academic use". — [LICENSE](https://github.com/maps-as-data/MapTextPipeline/blob/main/LICENSE)
- Training data: TextOCR, MLT17, TotalText, ICDAR15, ICDAR13 = 35,109 scene images. — [ICDAR 2024 report](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf). The published Rumsey config then trains on Rumsey train + val, 8,000 iterations, batch 2, test size 2,000 px. — [final_rumsey.yaml](https://github.com/maps-as-data/MapTextPipeline/blob/main/configs/ViTAEv2_S/rumsey/final_rumsey.yaml)
- A ready config fine-tunes the same model on the **French cadastre** (`ign_train` + Rumsey, 8,000 iterations), but no matching weights are listed in the README. — [ign_finetune.yaml](https://github.com/maps-as-data/MapTextPipeline/blob/main/configs/ViTAEv2_S/ign/ign_finetune.yaml)
- Its 148-class alphabet contains é è ê ë à â ä ï ô ö û ü ÿ É Ê Â Î Œ ß, but **not** ſ (long s), ç, ù, lowercase î or œ. — [text_evaluation_all.py](https://github.com/maps-as-data/MapTextPipeline/blob/main/src/maptextpipeline/evaluation/text_evaluation_all.py)

**Self-Sequencer (EPFL)**
- Released on Zenodo 14 Dec 2026 (v1.0.0); training scripts, training data and evaluation outputs are **not** included; "installation and full map inference have not been retested for this release". — [Zenodo](https://zenodo.org/records/25196513)
- Weights: `Models.7z`, ~1.23 GB, Google Drive (link live), no checksum. Requires Python 3.8, PyTorch 1.9.0, CUDA 11.1. Original timings on an RTX 3070 Laptop (8 GB VRAM): 120 s for a 7,400 × 6,200 px map with ~300 names, 367 s for 8,200 × 6,300 px with ~3,000 names. Code MIT, bundled detector non-commercial. Article: IJDAR, doi:10.1007/s10032-026-00628-z. — [GitHub](https://github.com/dhlab-epfl/Self-Sequencer)
- Training: MapText (200 tiles), SynthMap (13,000+ synthetic), MapKuratorHuman (300+ maps), and 82 samples / 7,000+ words of Paris and Jerusalem maps in English, German and French; 96 characters (English alphabet); inference patches 768 × 768. — [preprint](https://assets-eu.researchsquare.com/files/rs-6330456/v1_covered_cde2491c-83d9-415e-a6fa-03b64fcbfede.pdf)

**mapKurator / spotter-v2**
- Weights for English, coordinates, Russian, Chinese + Japanese, Arabic; "built upon Deformable-DETR and TESTR"; English link live (`model_v2_en.pth`); LICENSE = CC BY-NC 2.0; last push June 2024. — [GitHub](https://github.com/knowledge-computing/mapkurator-spotter)
- English model trained on SynthText, SynthMap and a Rumsey training set. — [model card](https://docs.google.com/document/d/1CfTFbUIiY0jhs-AE8aT2PhtcjDi6skjNopS3v6YE05g/edit)
- The system processed over 60,000 Rumsey maps and 100 million text labels. — [arXiv 2306.17059](https://arxiv.org/abs/2306.17059)

**PALETTE (KDD 2024)**
- "We have exhausted our resources to distribute personal access tokens and maintain the public Docker package"; only customised commercial licensing is still offered. — [PALETTE doc repo](https://github.com/kartta-foundation/mapkurator-palette-doc)
- Scores on Rumsey-309 after fine-tuning: detection F 90.31, E2E None 75.87, Full 83.63; on Grinnell: 86.64 / 71.67 / 78.94. Trained on 4 × A100 40 GB. — [arXiv 2506.15010](https://arxiv.org/html/2506.15010)
- Its synthetic training set SynthMap+ is public (38.8 GB, CC BY 4.0). — [Zenodo](https://zenodo.org/records/14480731)

**MapReader (toolbox, not a model)**
- Four runners: DPText-DETR (detection only), DeepSolo, MapTextPipeline, WordSpotter (= Self-Sequencer detector). It recommends MapTextPipeline "for most use cases", 1024 × 1024 patches with overlap, and removes duplicates between patches. — [docs](https://github.com/maps-as-data/MapReader/blob/main/docs/source/using-mapreader/step-by-step-guide/6-spot-text.rst)
- Text spotting must be installed from source, with `uv pip install --no-build-isolation -r text-requirements.txt`. — [install docs](https://github.com/maps-as-data/MapReader/blob/main/docs/source/getting-started/installation-instructions/2-install-mapreader.rst). Version 1.8.3, 13 Sept 2026. — [PyPI](https://pypi.org/project/mapreader/). MIT. — [LICENSE](https://github.com/maps-as-data/MapReader/blob/main/LICENSE)

**Generic or partial tools**
- DNTextSpotter: scene-text weights only (Total-Text, IC15); non-commercial. — [GitHub](https://github.com/yyyyyxie/DNTextSpotter)
- DeepSolo: AdelaiDet non-commercial. — [GitHub](https://github.com/ViTAE-Transformer/DeepSolo). TESTR: Apache-2.0, last push Jan 2023. — [GitHub](https://github.com/mlpc-ucsd/TESTR)
- TiCLS (WACV 2026, same lab as mapKurator): public weights for ICDAR15 and Total-Text only. — [GitHub](https://github.com/knowledge-computing/TiCLS)
- Hi-SAM segments strokes, words, lines and paragraphs (HierText word F 82.86 for the H model); no recognition. Apache-2.0. — [GitHub](https://github.com/ymy-k/Hi-SAM)
- LIGHT (links words into names): weights on Google Drive, plus PALETTE outputs for the Rumsey test set. — [GitHub](https://github.com/knowledge-computing/multimodal-text-linking)

**Support tools, 2026**
- CartoSynth (MIT): makes synthetic tiles in the MapTextPipeline format, with fonts **built from letters cut out of the target map**; the example targets the 3rd Austro-Hungarian Military Survey, 1,994 real labels, word height ~42 px. No result published in the repo. — [GitHub](https://github.com/danielseisenbacher/CartoSynth), [3la.yaml](https://github.com/danielseisenbacher/CartoSynth/blob/main/config/3la.yaml)
- MapTextAnnotator (GPL): QGIS plugin to annotate words as polygons and export them. — [GitHub](https://github.com/danielseisenbacher/MapTextAnnotator)

### Inferences
- 32 GB VRAM is ample for inference with either map-trained model: EPFL ran theirs on 8 GB. Fine-tuning MapTextPipeline uses batch 2 at up to 2,400 px, which looks feasible on 32 GB, but no source states the memory used.
- Self-Sequencer pins PyTorch 1.9 / CUDA 11.1, older than the RTX 5000 Ada. Going through MapReader's `WordSpotterRunner` is likely easier. Not tested.
- The public MapTextPipeline weights match the **2024** entry (DeepSolo), not the stronger 2025 one (DNTextSpotter).
- A student project is non-commercial, so these licences are acceptable, but the weights cannot be redistributed under an open licence.

### Gaps
- VRAM needed to fine-tune any of them: not found.
- No weights fine-tuned on the French cadastre found.
- The IJDAR final version was not opened; figures come from the preprint.

## 2. What did the MapText competitions show?

### Takeaway
On Rumsey, detection is nearly solved (F ≈ 94 %) and characters are ~94-95 % right, but in 2024 the best system got only 71 % of words found and exactly right. On the French cadastre results are lower, and a model that was good on Rumsey collapsed when not adapted. The French data are **handwritten 19th-century plans full of plot numbers**, so they are a weak proxy for Cassini; Rumsey is the closer one.

### Cited Findings

**Data**
- Rumsey: 200 / 40 / 700 tiles (train / val / test) of 2000 × 2000 px, 34,518 training words, maps from 1623 to 2012. French Land Registers 2025: 228 / 25 / 144 tiles, 25,564 training words; "the text is mostly handwritten", lower resolution and contrast, many numbers. — [ICDAR 2025 report](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- Bertrand Duménieu and Nathalie Abadie are co-authors of the 2024 and 2025 reports. — [same](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- Licences: Rumsey annotations CC BY-NC-SA 4.0. — [Zenodo](https://zenodo.org/records/11516933). French 2024 data CC BY-SA 4.0. — [Zenodo](https://zenodo.org/records/10987299)

**2024, word found + exact transcription (F-score)**

| Method | Rumsey | French |
|---|---|---|
| MapText Strong Pipeline (DeepSolo) | **71.3** | 12.2 |
| MapTest (PP-YOLOE-R + ABINet, fine-tuned on both) | 62.5 | **56.7** |
| DS-LP (DeepSolo++, fine-tuned on both) | 52.3 | 39.7 |
| TESTR, not fine-tuned | 32.9 | 2.9 |
| Generic OCR route (EasyOCR + TrOCR fine-tuned) | 15.5 | — |

— [ICDAR 2024 report](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)
- The Rumsey winner is "very sensitive to the low quality of the French Land Register data set, especially regarding small text sizes and low contrast text". "Transcription is far from being solved for these documents." — [same](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf)

**2025, detection + recognition (H-mean / character accuracy)**

| Method | Rumsey | French |
|---|---|---|
| MapText Strong Pipeline (DNTextSpotter) | **91.1** / 94.0 | no entry |
| Self-Sequencer (DeepSolo) | 90.3 / 94.9 | no entry |
| TESTR fine-tuned (organisers) | 89.5 / 92.9 | **83.1** / 88.9 |
| CREPE + BezierCurve | 84.9 / 95.5 | no entry |
| PaddleOCR with preprocessing | 59.5 / 83.7 | — |

— [ICDAR 2025 report](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- The French H-mean leaves out tightness, so the two columns are not strictly comparable. — [same](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- Joint 2025 winners (task 4, with word linking): CREPE + BezierCurve and Self-Sequencer, 80.8 on Rumsey. — [same](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- Leaderboard on 27 Dec 2026, task 4 Rumsey: LLM-based Hierarchical Approach 86.26 (28 Aug 2026), LIGHT + PaLeTTe + LLM 84.41, LIGHT + PaLeTTe 83.47. — [RRC](https://rrc.cvc.uab.cat/?ch=32&com=evaluation&task=4). Task 3 has no Rumsey or French entry after April 2025. — [RRC task 3](https://rrc.cvc.uab.cat/?ch=32&com=evaluation&task=3)
- Linking on the French cadastre stays weak: link F1 5.51 % (organisers), 46.48 % with MapLink. — [TU Wien thesis, Aug 2026](https://repositum.tuwien.at/bitstream/20.500.12708/231954/1/Preinsperger%20Christopher%20-%202026%20-%20Linked%20List%20Prediction%20for%20Phrase%20Spotting%20in...pdf)

### Inferences
- Generic OCR (EasyOCR, TrOCR, PaddleOCR) is far behind map-trained spotters here, and is a poor first choice on Cassini.
- Good scores on "maps" do not transfer automatically: the winner fell from 71 to 12 between the two sets. A test on sheet 52 is needed before choosing.

### Gaps
- No published score for **engraved 18th-century maps alone**: Rumsey results are not broken down by date or technique in the sections read.

## 3. Has any been tested on Cassini or similar maps? Italic, long s, spaced or curved text, multi-word names?

### Takeaway
**No published text-spotting test on Cassini was found.** Sheet 52, with 4,060 transcribed names, would be a new evaluation. Curved and rotated text is handled; long s is not even in the alphabets checked; very spaced letters and lines crossing the text remain known failures.

### Cited Findings
- Cassini work found covers other things: symbols (~536,000 detections, 174 LoC sheets) — [Zenodo](https://zenodo.org/records/25494568); land cover and roads, no text reading — [arXiv 2505.24824](https://arxiv.org/html/2505.24824v1).
- Nearest period and technique found: Saxon Mile Sheets (1780-1825), U-Net detection + MMOCR / Transkribus; synthetic data helped, but "recognizing handwritten place names on historical maps with unique font styles is still very challenging" (no score on the poster). — [Tang 2022](https://cartographymaster.eu/wp-content/theses/2022_Tang_G_Poster.pdf)
- French-language maps: the EPFL set (82 samples, 7,528 words) includes Paris maps from BnF and BHVP, transcribed with accents and digraphs. — [Zenodo](https://zenodo.org/records/14982662). The EPFL model still outputs only 96 English-type characters. — [preprint](https://assets-eu.researchsquare.com/files/rs-6330456/v1_covered_cde2491c-83d9-415e-a6fa-03b64fcbfede.pdf)
- **Rotated text** (E2E recall on Rumsey, 60-90°): PALETTE 55.2, TESTR 53.4, DeepSolo 44.8. **Long words** (≥ 10 letters): 59.3 / 58.3 / 55.6. — [PALETTE](https://arxiv.org/html/2506.15010)
- **Failures**: very large text with letters far apart; text overlapped by other labels or by lines; many linear features around the word. — [PALETTE](https://arxiv.org/html/2506.15010)
- **Hatching**: EPFL shows an example where names are still sequenced despite "an high level of graphical noise due to hatched textures" [sic], with missing letters. — [preprint](https://assets-eu.researchsquare.com/files/rs-6330456/v1_covered_cde2491c-83d9-415e-a6fa-03b64fcbfede.pdf)
- **Multi-word names**: spotters output words; joining them needs a second step. On Rumsey, link F1: 79.2 (LLM approach), 72.6 (LIGHT), 66.7 (Self-Sequencer), 35.4 (simple distance tree). — [RRC](https://rrc.cvc.uab.cat/?ch=32&com=evaluation&task=4)

### Inferences
- **Long s**: neither model can output ſ. Two options: (a) replace ſ by s (and ß, ﬅ by ss, st) in the ground truth before scoring and training, which is simplest; (b) extend the alphabet and retrain the output layer. Untouched, ſ will probably be read as f or l.
- ç, ù, î must likewise be mapped to c, u, i for scoring, or added.
- Italic: no source isolates it. Treat as unknown.
- Cassini letters (15-25 px) are smaller than the 42 px words of the Austrian example: test ×1, ×2 and ×3 enlargement. Small text was a documented weakness of MapTextPipeline.
- Our ground truth is one rectangle **per name**, the tools output one polygon **per word**: either split names into words (rectangle cut in proportion to letters) or merge predicted words inside each rectangle before scoring.

### Gaps
- No published measure on long s, ligatures or engraved italic on maps.
- Absence of Cassini tests rests on several English and French searches, not on a full bibliography.

## 4. How much labelled data for fine-tuning, and what gain?

### Takeaway
About **200 tiles / 25,000-35,000 words** gave large gains to a scene-text model; models already trained on maps gain ~5-6 points from the same kind of set. Our 4,060 names are fewer, but synthetic text can fill part of the gap.

### Cited Findings
- **TESTR on Rumsey**, same test set: 74.6 → 89.5 H-mean and character accuracy 82.1 → 92.9 after fine-tuning on 200 tiles / 34,518 words. — [ICDAR 2025 report](https://hal.science/hal-05288655v1/file/icdar25_maptext_report_full_v20250929.pdf)
- **TESTR on French cadastre**: detection F 29.2 without fine-tuning (2024 test) — [2024 report](https://weinman.cs.grinnell.edu/pubs/li24icdar.pdf); 80.5 with fine-tuning on 228 tiles / 25,564 words (2025 test) — [RRC](https://rrc.cvc.uab.cat/?ch=32&com=evaluation&e=1&f=2&task=1). Different test sets: order of magnitude only.
- **PALETTE on Rumsey-309**, E2E None: 69.82 → 75.87 (+6.05) in 10,000 iterations; TESTR 65.99 → 73.44 (+7.45); DeepSolo 60.11 → 68.52 (+8.41). On Grinnell the gain is small: PALETTE +1.40. — [PALETTE](https://arxiv.org/html/2506.15010)
- **Synthetic maps**: adding SynthMap+ raised E2E None from 55.9 to 69.8 (PALETTE) and 53.0 to 65.9 (TESTR) **before** any fine-tuning. — [PALETTE](https://arxiv.org/html/2506.15010)
- **Synthetic nearly equals real for reading**: word error on cropped map words 22.13 % with synthetic text, 21.54 % with real maps, 37.24 % with generic MJSynth (mixed lexicon, 30 maps). — [Weinman et al. 2019](https://weinman.cs.grinnell.edu/pubs/weinman19deep.pdf)
- EPFL needed only 82 extra samples (7,000+ words) in its last training stage, on top of 300+ annotated maps and 13,000+ synthetic images. — [preprint](https://assets-eu.researchsquare.com/files/rs-6330456/v1_covered_cde2491c-83d9-415e-a6fa-03b64fcbfede.pdf)

### Inferences
- Sensible order: (1) run MapTextPipeline and Self-Sequencer as they are; (2) synthetic tiles with real Cassini names and letter shapes; (3) fine-tune on part of sheet 52 and test on a spatially separate part. Never train and test on overlapping zones.
- The national gazetteer already held by the project gives real names for the synthetic tiles.

### Gaps
- No learning curve (gain per number of words) for a single historical map series was found.

## 5. Do vision-language models (VLMs) spot text on maps, and how do they compare?

### Takeaway
Used alone, an open VLM locates map text badly; used as a **reader after a detector**, it works well. The one direct measurement found is on **modern Arabic maps**. No published comparison between an open VLM and a dedicated spotter on historical maps was found.

### Cited Findings
- ArabGeoText (Nov 2026; 1,940 images, modern maps), Qwen3.5-4B, end-to-end H-mean on Test-I (OSM): VLM alone **12.8**; YOLO26 detector + VLM zero-shot **61.7**; YOLO26 + VLM fine-tuned (LoRA, 20,494 crops) **74.4**. Detection alone: VLM 34.5, YOLO26 88.2. — [arXiv 2611.03339](https://arxiv.org/html/2611.03339)
- Even when asked only to detect, the VLM "still falls below YOLO26 in every setting". The paper does not compare with dedicated spotters. Hardware: 2 × RTX A6000 48 GB; reading takes 87 ms per crop. — [same](https://arxiv.org/html/2611.03339)
- Closed reference point: GPT-5.6 leads MapText 2025 task 4 (86.26), but it only **links** words already read by a spotter (word scores almost identical to the LIGHT + PaLeTTe entry). — [RRC](https://rrc.cvc.uab.cat/?ch=32&com=evaluation&task=4)
- 18th-century **print** (book lines, not maps): fine-tuned Qwen2.5-VL-7B gets 0.60 % character error against 1.05 % for TrOCR, after ~195,000 training lines, but shows "orthographic normalization that may silently alter historically meaningful forms". — [arXiv 2602.14524](https://arxiv.org/pdf/2602.14524)

### Inferences
- This supports the project's pipeline C (detect the sign, then let a VLM read a crop) over asking a VLM for positions.
- Risk to measure: the VLM may "correct" an old spelling into the modern place name. Score against the engraved spelling and count modernised names separately.
- A hybrid is worth testing: boxes from MapTextPipeline, reading by a VLM.

### Gaps
- No open-VLM evaluation on Rumsey, French cadastre or Cassini found.
- General document VLMs (Chandra, etc.) were outside this scope and not examined.
