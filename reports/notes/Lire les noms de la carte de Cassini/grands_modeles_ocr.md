# Open-weight VLM / OCR models for reading Cassini place names (state at 2026-12-27)

Conventions. "Weights" = parameters x bytes, **our arithmetic** from the parameter counts on Hugging Face (2 bytes in bf16, 1 in 8-bit, 0.5 in 4-bit); real use adds the KV cache, vision activations and framework overhead (allow 2-6 GB). Figures marked "published" come from a cited page. "Created" = creation date of the HF repository, which can precede the public announcement by some days. No model was downloaded or run.

## 1. Which are the strongest open models, and what fits in 32 GB?

### Takeaway
Test six: **Qwen3.8-27B** (4-bit, reading + "which label?"), **Qwen3.5-9B** (bf16, main LoRA candidate), **LightOnOCR-3-4B**, **Chandra OCR 2**, **Churro-3B** (the only one trained on historical documents including French print) and, as a non-generative control, **PP-OCRv6 medium** in its historical version by Kiessling (15.9 M parameters). No published test covers 18th-century engraved map lettering, so the ranking must come from the project's own 4,060 names.

### Cited Findings

**Shortlist**

| # | Model (exact HF id) | Params | Weights bf16 / 8-bit / 4-bit | Licence | Created | Why |
|---|---|---|---|---|---|---|
| 1 | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | 27.8 B | published: [56 / 31 / 16-19 GB, and 23-26 GB in 6-bit](https://unsloth.ai/docs/models/qwen3.8.md) | Apache-2.0 | 2026-08-05 | strongest general dense model that fits; the only shortlisted model suited to the grounding question at large size |
| 2 | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | 9.65 B | 19.3 / 9.7 / 4.8 GB | Apache-2.0 | 2026-02-27 | bf16 LoRA published at [22 GB](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md); base of the ENC historical line reader Medusa |
| 3 | [`lightonai/LightOnOCR-3-4B`](https://huggingface.co/lightonai/LightOnOCR-3-4B) | 4.54 B | 9.1 / 4.5 / 2.3 GB | Apache-2.0 | 2026-10-06 | best small OCR specialist on olmOCR-bench and on a French benchmark (vendor figures) |
| 4 | [`datalab-to/chandra-ocr-2`](https://huggingface.co/datalab-to/chandra-ocr-2) | 5.30 B | 10.6 / 5.3 / 2.6 GB | OpenRAIL (modified), free for research and personal use | 2026-03-16 | requested by the user; second specialist, good on "old scans" |
| 5 | [`stanford-oval/churro-3B`](https://huggingface.co/stanford-oval/churro-3B) | 3.75 B | 7.5 / 3.8 / 1.9 GB | qwen-research (non-standard) | 2025-09-16 | trained on ~100 K historical pages; full pages, not crops |
| 6 | PP-OCRv6 medium, historical, for kraken: [Zenodo 21788410](https://doi.org/10.5281/zenodo.21788410) | 15.9 M | 64 MB file | Apache-2.0 | 2026 | cannot invent text the way a VLM does; very cheap to fine-tune |

Free upgrades of the two baselines already tested: [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (same size as 1.6) and [`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3) (same size as OvisOCR2).

**Other models asked about** (ids, sizes, licences and dates read from the Hugging Face API / model pages)

| Model | Params | bf16 / 8-bit / 4-bit weights | Licence | Created | Verdict |
|---|---|---|---|---|---|
| [`datalab-to/chandra`](https://huggingface.co/datalab-to/chandra) (v1) | 8.77 B | 17.5 / 8.8 / 4.4 GB | OpenRAIL | 2025-10-21 | superseded by v2, larger and weaker |
| [`allenai/olmOCR-2-7B-1025`](https://huggingface.co/allenai/olmOCR-2-7B-1025) | 8.29 B | 16.6 / 8.3 / 4.1 GB | Apache-2.0 | 2025-10-06 | older; fluent substitutions weakly tied to the image (section 3) |
| [`dots-studio/dots.ocr`](https://huggingface.co/dots-studio/dots.ocr) (ex `rednote-hilab/`) | 3.04 B | 6.1 / 3.0 / 1.5 GB | MIT | 2025-07-30 | succeeded by dots.mocr |
| [`dots-studio/dots.mocr`](https://huggingface.co/dots-studio/dots.mocr) | 3.04 B | same | MIT | 2026-03-19 | possible reserve |
| [`deepseek-ai/DeepSeek-OCR`](https://huggingface.co/deepseek-ai/DeepSeek-OCR) | 3.34 B | 6.7 / 3.3 / 1.7 GB | MIT | 2025-10-17 | weak on historical tests |
| [`deepseek-ai/DeepSeek-OCR-2`](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | 3.39 B | 6.8 / 3.4 / 1.7 GB | Apache-2.0 | 2026-01-27 | weak and unstable (sections 2-4) |
| [`PaddlePaddle/PaddleOCR-VL-1.6`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) / [1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | 0.96 B | 1.9 / 1.0 / 0.5 GB | Apache-2.0 | 2026-05-27 / 2026-08-31 | cheap baseline |
| [`tencent/HunyuanOCR`](https://huggingface.co/tencent/HunyuanOCR) (root = version 1.5) | 1.12 B | 2.2 / 1.1 / 0.6 GB | Tencent Hunyuan Community | 2025-11-18, updated 2026-08-28 | **excluded: licence does not apply in the EU** |
| [`nanonets/Nanonets-OCR2-3B`](https://huggingface.co/nanonets/Nanonets-OCR2-3B) | 3.75 B | 7.5 / 3.8 / 1.9 GB | none declared on the card metadata | 2025-10-13 | outclassed |
| [`opendatalab/MinerU2.5-Pro-2605-1.2B`](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) | 1.16 B | 2.3 / 1.2 / 0.6 GB | Apache-2.0 | 2026-05-20 | page parser |
| [`lightonai/LightOnOCR-2-1B`](https://huggingface.co/lightonai/LightOnOCR-2-1B) / [`LightOnOCR-3-1B`](https://huggingface.co/lightonai/LightOnOCR-3-1B) / [`LightOnOCR-3-0.8B`](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) | 1.01 B / 1.01 B / 0.85 B | about 2 GB in bf16 | Apache-2.0 | 2026-01-16 / 2026-10-07 / 2026-10-07 | light fallback for fine-tuning |
| [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) | 1.33 B | 2.7 / 1.3 / 0.7 GB | MIT | 2026-01-30 | documented fine-tuning recipe, good reserve |
| [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 8.77 B | 17.5 / 8.8 / 4.4 GB | Apache-2.0 | 2025-10-11 | **most documented for historical LoRA**; fallback for no. 2 |
| [`Qwen/Qwen3-VL-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) | 31.1 B | 62 / 31 / 15.5 GB | Apache-2.0 | 2025-09-30 | superseded |
| [`Qwen/Qwen3-VL-32B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | 33.4 B | 67 / 33 / 16.7 GB | Apache-2.0 | 2025-10-19 | superseded |
| [`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B) / [`Qwen/Qwen3.6-35B-A3B`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 27.8 B / 36.0 B | 56 / 28 / 14 GB ; 72 / 36 / 18 GB | Apache-2.0 | 2026-04-21 / 2026-04-15 | the 35B-A3B has the best independent archival score found (section 2) |
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 35 B (3 B active) + 20 B n-gram table + 2 B MTP | published: [4-bit 21-25 GB, 6-bit 29-31 GB, 8-bit 41 GB](https://unsloth.ai/docs/models/qwen4.md) | Apache-2.0 | 2026-12-03 | optional; three weeks old, no OCR evidence found |
| [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) / [`26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) / [`12B-it`](https://huggingface.co/google/gemma-4-12B-it) | 31.3 B / 25.8 B / 12.0 B | 4-bit: 15.6 / 12.9 / 6.0 GB | Apache-2.0 | 2026-03-11 / 2026-03-11 / 2026-05-23 | behind Qwen 3.6 on archives |
| [`OpenGVLab/InternVL3_5-*`](https://huggingface.co/OpenGVLab) | 1 B to 241 B | - | not checked | Aug-Sep 2025 | newest official InternVL found; poor on historical print |
| [`ENC-PSL/Medusa0.1Line-9B`](https://huggingface.co/ENC-PSL/Medusa0.1Line-9B) / [4B](https://huggingface.co/ENC-PSL/Medusa0.1Line-4B) | 9.4 B / 4.5 B | 18.8 / 9.4 / 4.7 GB (9B) | CC-BY-4.0 | 2026-04-23 | Qwen3.5 tuned by the École nationale des chartes on 645,000 medieval lines; other scripts, but an alternative starting point |

**olmOCR-bench (full pages; "Old scans" is the closest column). Mostly vendor-reported**
- Chandra 2: 85.8 overall, old scans 51.1; Chandra 1: 83.1 / 50.4; olmOCR 2: 82.4 / 47.7; dots.ocr: 79.1 / 40.9; DeepSeek-OCR: 75.4 / 33.3; Qwen3-VL-8B: 64.6 / 37.5 — [Chandra 2 card](https://huggingface.co/datalab-to/chandra-ocr-2)
- LightOnOCR-3-4B 86.3 overall, old scans 52.5; Infinity Parser Pro (35.1 B) 87.6 / 58.2; Chandra 2 85.8 / 51.1. On `fr-bench-pdf2md` (French documents): LightOnOCR-3-4B 74.1, Chandra 2 69.0, Infinity Parser Pro 63.2 — [LightOnOCR-3 blog, vendor](https://huggingface.co/blog/lightonai/lightonocr-3)
- That French benchmark concerns PDF-to-Markdown conversion of difficult French documents, not historical transcription — [arXiv 2602.11960](https://arxiv.org/abs/2602.11960)
- OCRBench v2 (general OCR, English): OvisOCR3 65.9, HunyuanOCR-1.5 50.7, GLM-OCR 32.9, **PaddleOCR-VL-1.6 23.8**, although PaddleOCR-VL-1.6 scores 96.34 on OmniDocBench 1.6 — [OvisOCR3 card, vendor](https://huggingface.co/ATH-MaaS/OvisOCR3)
- Chandra weights: free for research, personal use and small start-ups — [Datalab repository](https://github.com/datalab-to/chandra)
- HunyuanOCR licence: "does not apply in the European Union, United Kingdom and South Korea"; use of the model **or its outputs** there is "unlicensed and unauthorized" — [LICENSE](https://huggingface.co/tencent/HunyuanOCR/blob/main/LICENSE)

### Inferences
- **Full-page document scores do not predict reading of short crops**: PaddleOCR-VL is near the top of OmniDocBench and near the bottom of OCRBench v2. The project's first results (27 % exact) are consistent with this. OmniDocBench should not be used to choose.
- Qwen3.8-27B: bf16 does not fit; 8-bit (31 GB published) leaves no working room on 32 GB; use 4-bit or 6-bit. NVFP4 files need a Blackwell GPU ([Unsloth](https://unsloth.ai/docs/models/qwen3.8.md)), so not an RTX 5000 **Ada**: use GGUF, AWQ or bitsandbytes instead.
- Models 2 to 5 run unquantised. The first laptop tests used 4-bit versions of very small models; part of their error may come from quantisation. Re-running PaddleOCR-VL and OvisOCR in bf16 costs little and would settle it.
- LightOnOCR-3-4B, Chandra 2, OvisOCR3 and Medusa-4B/9B have Qwen3.5-type architectures or processors: one inference and training script can serve several candidates.

### Gaps
- No independent (non-vendor) evaluation of LightOnOCR-3, Qwen3.8-27B, Qwen4-35B-A3B, OvisOCR3 or PaddleOCR-VL-1.8 on historical text was found.
- `dots.ocr 1.5` appears in the Chandra 2 table, but `rednote-hilab/dots.ocr-1.5` could not be opened (HTTP 401). `tencent/HunyuanOCR-1.5` likewise: version 1.5 is at the root of `tencent/HunyuanOCR`.
- Recent Mistral multimodal releases were seen only in listings and not studied. GLM-5.3-Flash (321 B parameters) is far too large.
- Closed reference point: Gemini 2.5 Pro reaches 93.5 on historical French print against 89.6 for Churro (section 2).

## 2. Independent evaluations on historical text and short crops

### Takeaway
On historical French print, the specialised Churro-3B (89.6) beats generic models ten to twenty times larger; on 20th-century archives, a general Qwen 3.6 beats every OCR specialist. On 18th-century print, **short segments are the hardest**; and on medieval lines, small recognisers trained on the right material equal or beat large VLMs.

### Cited Findings
- **CHURRO** (EMNLP 2025; normalised Levenshtein similarity, higher is better). French print: Gemini 2.5 Pro 93.5, **Churro-3B 89.6**, NuMarkdown-8B 87.1, Azure OCR 84.5, Qwen2.5-VL-72B 80.2, Qwen2.5-VL-3B 79.9. French handwriting: Churro 81.1, Qwen2.5-VL-72B 75.1, Gemini 74.5. All-language print: Churro 82.3, olmOCR 69.8, Nanonets 69.7, Qwen2.5-VL-72B 66.3, Gemma 3 27B 55.3, InternVL3.5-30B 35.8 — [arXiv 2509.19768](https://arxiv.org/html/2509.19768v1)
- **Uruguayan archives, microfilm** (17 Sept. 2026; independent; median / mean CER). Qwen 3.6-35B 2.01 / 9.19 % (with reasoning 1.72 / 11.17 %), Gemma 4-31B 3.27 / 10.06, Surya 4.00 / 8.87, HunyuanOCR 4.07 / 12.46, MinerU2.5-Pro 4.19 / 9.38, Chandra 2 4.38 / 13.19, GLM-OCR 4.43 / 10.68, dots.mocr 4.50 / 10.36, dots.ocr 5.54 / 19.82, PaddleOCR-VL-1.5 5.97 / 12.06, DeepSeek-OCR2 6.20 / 22.45, Tesseract 11.86 / 20.92 — [arXiv 2607.24077](https://arxiv.org/pdf/2607.24077)
- **18th-century English print, long s included, line crops** (both models fine-tuned on ~195,000 lines). Qwen2.5-VL-7B 0.60 % CER, TrOCR-large 1.05 %. By length, Qwen: short lines **3.93 %**, medium 1.56 %, long 0.54 %. The examples show long s reproduced as ſ after training — [arXiv 2602.14524](https://arxiv.org/pdf/2602.14524)
- **French postcards, 1899-1930** (ICDAR 2026): VLMs struggle with the layout of whole cards but do very well on already isolated text zones; HunyuanOCR reaches 0.034 CER on 901 zones. *Read from a search extract only: the publisher page returned an error* — [Springer](https://link.springer.com/chapter/10.1007/978-3-032-36039-7_20)
- **PP-OCRv6 against a VLM** (Kiessling, Inria, Sept. 2026). After CATMuS fine-tuning, PP-OCRv6 medium (15.9 M parameters) has 3.36 % CER on medieval French against 3.74 % for Medusa-9B; French of the CoMMA set 21.36 % against 28.24 %. Medusa stays better on Occitan and Czech. PP-OCRv6 is about 45 times faster on CPU. The author could not reproduce Medusa's published scores with its released pipeline — [arXiv 2609.20064](https://arxiv.org/pdf/2609.20064)
- **CATMuS, 300 Latin lines**: fine-tuned TrOCR 7.45 % and CRNN 7.53 %, against 17.32 % for Qwen3-VL-4B with LoRA — [dh-lab-freiburg](https://huggingface.co/dh-lab-freiburg/qwen3vl-catmus-multi)
- **Ancient Greek editions, zero-shot** (median CER): LightOnOCR-1B 4.1, Kraken trained in-domain 4.1, Qwen3-VL-8B 5.1, olmOCR-2 6.4, DeepSeek-OCR 6.7 — [arXiv 2605.27750](https://arxiv.org/pdf/2605.27750)
- **Historical map text**: the ICDAR MapText competitions (2024, 2025) cover detection, recognition and linking on Rumsey maps and French land registers, with French registers as a separate track — [ICDAR 2024](https://link.springer.com/chapter/10.1007/978-3-031-70552-6_22), [ICDAR 2025](https://dl.acm.org/doi/abs/10.1007/978-3-032-04630-7_33)

### Inferences
- A Cassini name is a "short segment": expect error rates well above published page-level CER, and measure exact names as well as CER.
- Mean CER far above median CER marks rare catastrophic outputs (loops, invented text). Report both.
- A small recogniser trained on ~3,000 names is a serious competitor, not merely a baseline. It should be in the comparison.

### Gaps
- No evaluation was found on engraved map lettering, on italics as such, on French 18th-century print alone, or on Cassini.
- A paper titled "LLM Benchmarking for HTR on French Historical Death Records" exists ([ResearchGate](https://www.researchgate.net/publication/416896159_LLM_Benchmarking_for_HTR_on_French_Historical_Death_Records)); not opened, figures not known.
- No VLM result was found among MapText entries, but the full leaderboards were not read.

## 3. Failure modes, and settings that reduce them

### Takeaway
VLMs replace doubtful names with plausible ones, modernise spelling and sometimes loop. Fine-tuning and image size have the best evidence as remedies; decoding tricks do not transfer reliably from one case to another.

### Cited Findings
- **Names replaced by other names**: substitutions keep the entity type but change the identity (one person for another, one country for another), mostly where the image is clearly legible, with little effect on CER; VLMs also add names absent from lists — [arXiv 2607.24077](https://arxiv.org/pdf/2607.24077)
- **Modernised spelling**: on 18th-century text, fine-tuned Qwen wrote "Ancient" for "Antient", "employ" for "imploy", "Caesar" for "Cæsar"; many errors are real words, so a dictionary cannot detect them — [arXiv 2602.14524](https://arxiv.org/pdf/2602.14524)
- **Reliance on expected language**: when characters are shuffled, CER rises by 12.6 to 42.5 points for five VLMs in Greek, against 2.8 to 6.1 for Kraken and Tesseract. Qwen3-VL-2B is worst (+42.5); Qwen3-VL-8B is +16.9, LightOnOCR-1B +12.6. For olmOCR-2, fluent substitutions depend less on the image; for Qwen3-VL-8B, the opposite — [arXiv 2605.27750](https://arxiv.org/pdf/2605.27750)
- **Repetition**: 1.1 % of olmOCR-2's Greek pages and 0.1-1.5 % of Arabic outputs of the five VLMs; never with Kraken or Tesseract — [same](https://arxiv.org/pdf/2605.27750)
- **Decoding interventions are unreliable**: restricting the output alphabet raised CER by 62 to 75 points for Qwen3-VL in Greek; contrastive methods helped one script and harmed the other; text-only correction helped several Greek systems and harmed nearly all Arabic ones — [same](https://arxiv.org/pdf/2605.27750)
- **Abbreviations are learned, not prompted**: Qwen3-VL-4B reproduced 0 of 850 abbreviation signs without training and 70.1 % after LoRA; "prompting does not" move this — [dh-lab-freiburg](https://huggingface.co/dh-lab-freiburg/qwen3vl-catmus-multi)
- **Image height matters**: for PP-OCRv6, raising line height from 48 to 96 px cut CER by 8.3 to 11.5 points, with no further gain beyond — [arXiv 2609.20064](https://arxiv.org/pdf/2609.20064)
- **Minimum image size set by each processor** (total pixels; smaller images are enlarged automatically): [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/preprocessor_config.json), [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/preprocessor_config.json), [Chandra 2](https://huggingface.co/datalab-to/chandra-ocr-2/blob/main/preprocessor_config.json) and [LightOnOCR-3](https://huggingface.co/lightonai/LightOnOCR-3-4B/blob/main/preprocessor_config.json) 65,536; [PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/blob/main/preprocessor_config.json) 112,896; [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR/blob/main/preprocessor_config.json) 12,544
- **Prompts**: LightOnOCR-3 accepts only an empty prompt or `grounding`; anything else is "out of distribution" — [card](https://huggingface.co/lightonai/LightOnOCR-3-4B). OvisOCR3 supplies task prompts, including general OCR of a region, and its example sets a 448 x 448 minimum — [card](https://huggingface.co/ATH-MaaS/OvisOCR3)
- PaddleOCR advises first checking that the complete pipeline (layout detection, then recognition) is used when "excessive hallucinated text" appears — [documentation](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md)
- Qwen4's recommended settings are sampling settings (temperature 0.7-1.0, presence penalty 1.5 without reasoning) — [card](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### Inferences (proposed settings, to be checked on a validation set)
- Greedy decoding (temperature 0), a limit of ~32 new tokens, reasoning off, no presence penalty: a place name is short, and the default sampling settings are designed for chat. The token limit alone makes long loops impossible.
- Enlargement: a 250 x 45 px crop enlarged 3x gives 750 x 135 px, i.e. about 4 rows of 32-px visual tokens for Qwen-type models. Compare 3x, 4x and 6x; add a white margin.
- Prompt for the general models: "Transcribe exactly the engraved name. Keep ſ, abbreviations and old spelling. Do not modernise, complete or correct. If a letter is unreadable write ?. Answer with the name only." The evidence above suggests a modest effect at best.
- Do not give the model a list of modern commune names in the prompt: it would encourage plausible substitution. Compare with a gazetteer afterwards, keeping the raw reading.
- Agreement between two different systems (e.g. fine-tuned Qwen and PP-OCRv6) is a usable confidence signal: in the Manchu study voting rose to 98.27 % from 95.09-96.28 % for the leading single models ([arXiv 2609.11495](https://arxiv.org/pdf/2609.11495)).
- Fix the scoring convention first (ſ = s or not, "Sᵗ" = "St" or not): otherwise convention differences are counted as misreadings.

### Gaps
- No study was found that isolates the effect of a prompt such as "do not modernise" on short historical names, or that measures crop size for VLMs on map text.

## 4. LoRA / QLoRA fine-tuning on ~3,000 pairs with 32 GB

### Takeaway
Realistic, and probably the largest available gain. Route: **bf16 LoRA on Qwen3.5-9B with Unsloth (22 GB published)**, rehearsed first on the 4B, with synthetic names before the real ones; in parallel, fine-tune PP-OCRv6 in kraken. Do not plan to fine-tune the 27B.

### Cited Findings
- **Memory (published)**: Qwen3.5 bf16 LoRA: 4B 10 GB, **9B 22 GB**, 27B 56 GB, 35B-A3B 74 GB. "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models"; yet a comment in the code of the same page says "dense 27B is fine" — [Unsloth, Qwen3.5](https://unsloth.ai/docs/models/qwen3.5/fine-tune.md)
- General Unsloth table (minimums): 8B LoRA 22 GB / QLoRA 6 GB; 32B LoRA 76 GB / QLoRA 26 GB — [Unsloth, requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md)
- Unsloth lets one train the vision layers, the language layers or both, and advises images of similar size, 300-1000 px — [Unsloth, vision](https://unsloth.ai/docs/basics/vision-fine-tuning)
- **GLM-OCR**: official LLaMA-Factory recipe, LoRA >= 8 GB, full fine-tuning >= 24 GB, recommended rank 8 — [guide](https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md)
- **PaddleOCR-VL**: supervised fine-tuning through ERNIEKit — [documentation, section 5](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/pipeline_usage/PaddleOCR-VL.en.md)
- **LightOnOCR-2**: LoRA supported, a base version for fine-tuning and a notebook — [card](https://huggingface.co/lightonai/LightOnOCR-2-1B). The LightOnOCR-3 blog gives no user guidance — [blog](https://huggingface.co/blog/lightonai/lightonocr-3)
- **ms-swift** announces 400+ multimodal models including Qwen3.5 and Qwen3-VL — [repository](https://github.com/modelscope/ms-swift). **TRL** documents image + text SFT with QLoRA — [guide](https://huggingface.co/docs/trl/main/en/training_vlm_sft)
- **Gain with little real data** (Greek editions, **300 real training pages**, LoRA; median CER). Qwen3-VL-8B 5.2 → 2.1 % (real only) → **1.0 %** (synthetic, then real). LightOnOCR 5.9 → 1.7 % (real only, its best). Qwen3-VL-2B 10.0 → 4.0 → 1.5 %. DeepSeek-OCR-2 10.2 → 4.7 %, with a mean of 26.7 % after synthetic + real. Qwen settings on real data: rate 2e-4, rank 32, alpha 32, effective batch 8, 3 epochs — [arXiv 2603.02803](https://arxiv.org/pdf/2603.02803)
- **Closest task: isolated word images** (Manchu, 20,306 real + 60,000 synthetic, Unsloth LoRA on vision and language layers; word accuracy, 753 test images). Synthetic then real: LLaMA-3.2-11B 96.28, Pixtral-12B 95.75, Qwen3-VL-8B 86.99. Compact CRNN: 95.88 with **real data only**. The recipe was not tuned for Qwen — [arXiv 2609.11495](https://arxiv.org/pdf/2609.11495)
- LightOnOCR-2-1B tuned on lines of Caroline script: CER 74.07 → 13.71 %, measured on only 50 samples — [model card](https://huggingface.co/wjbmattingly/LightOnOCR-2-1B-catmus-caroline)
- **Few-shot**: PP-OCRv6 generally needs 40-80 lines from a manuscript before improving on its base model; more stable from 80 lines — [arXiv 2609.20064](https://arxiv.org/pdf/2609.20064)

### Inferences
- **Suggested order**: (1) zero-shot of the six models on the same ~500 validation names; (2) PP-OCRv6 medium in kraken on ~3,000 names; (3) Qwen3.5-4B then 9B, LoRA rank 16-32, rate 1e-4 to 2e-4, 3-5 epochs, stopping on validation CER; (4) add synthetic names if the gain justifies it.
- **Synthetic data is unusually accessible here**: the EB Garamond rendering of the names already exists in the project, as do ~42,000 historical spellings (`nom_cassini` / `graphie`); render them on name-free fragments of the map with hachures. The Greek and Manchu results both show gains from synthetic data for Qwen.
- **Split by area, not at random**: neighbouring crops share strokes and names, so a random split would inflate scores. All labels come from sheet 52; a single sheet cannot show that the model generalises to other engravers. A few hundred names from another sheet would be needed as a final test.
- **Label noise**: many boxes are estimated, not drawn. Clean the pairs (at least drop the clearly shifted ones) before training, otherwise the model learns to output text that is not visible, i.e. to hallucinate.
- Training on crops with visible neighbouring names, labelled with the central name only, teaches the model to ignore neighbours.
- Whether 3,000 names reach 80-90 % exact names cannot be deduced from the literature: the closest study used seven times more real words.

### Gaps
- No published result on 3,000 short toponyms, and no reported training time for this configuration on an RTX 5000 Ada: measure on 100 steps.
- Fine-tuning recipes specific to Chandra 2, LightOnOCR-3 and Qwen4 were not found. The LLaMA-Factory documentation (HTTP 429) and the ms-swift list of supported models could not be opened.

## 5. Can one question give both the name and the right label for the central symbol?

### Takeaway
Not reliably without training, on current evidence: open models are weak at precise location and relations on maps. But fine-tuning on this kind of task works spectacularly well (Qwen3-VL-8B: 0.44 → 0.88 on average). Test the question zero-shot, but expect to train it or to keep the geometric rule (91.5 % in the project's oracle setting).

### Cited Findings
- **MapCogBench** (Alibaba, 7 Dec. 2026; navigation maps, 11 tasks). Mean score: Gemini 3.1 Pro 0.738, Qwen3-VL-235B 0.525, Qwen3-VL-32B 0.485, **Qwen3-VL-8B 0.436**, Gemma-3-27B 0.273. Finding which cell of a 3 x 3 grid holds a named point: Qwen3-VL-8B 0.785, 32B 0.836. **Pointing within 10 px of a named point: 8B 0.158, 32B 0.248**, Gemini 0.250. Relative direction of two areas: 8B 0.538, 32B 0.718 — [arXiv 2612.10468](https://arxiv.org/html/2612.10468)
- After fine-tuning (LoRA rank 32, alpha 64, about 600,000 examples), Qwen3-VL-8B reaches 0.806 for pointing, 0.868 for relative direction and 0.884 on average — [same](https://arxiv.org/html/2612.10468)
- **CartoMapQA** (OpenStreetMap; older models). Listing the names of all symbols of one type: F1 0.706 for Qwen2.5-VL-72B, 0.624 for the 7B, 0.821 for GPT-4o. Models "often correctly associate" symbols with their labels; most failures come from OCR errors or a neighbouring symbol type. Recognising the symbols themselves: 0.662 for Qwen2.5-VL-72B — [arXiv 2512.03558](https://arxiv.org/html/2512.03558v1)
- **MapQA** (ICLR 2026): humans above 91 %, best proprietary models barely half that, open models typically below 30 % — [abstract](https://iclr.cc/virtual/2026/10013241)
- **Step-by-step reasoning can hurt simple map reading**: on metro maps, spatial-relation questions, Qwen3-VL-8B drops from 73.12 % (Instruct) to 51.25 % (Thinking version); it helps on tasks that need several steps, such as aggregating table data — [MapTab, arXiv 2602.18600](https://arxiv.org/html/2602.18600v4)
- Qwen3-VL was trained on box and point grounding and on relations between objects — [technical report](https://arxiv.org/pdf/2511.21631)
- On a historical map, Qwen3-VL-8B zero-shot read building-use codes on Sanborn plans of Chicago (1918-1950) with 85.33 % exact match — [ArchiveLens, arXiv 2610.35606](https://arxiv.org/pdf/2610.35606)

### Inferences
- The pointing figures suggest that the model often knows roughly where a label is, but not to within a few pixels. In dense areas, where neighbouring names compete for one symbol, that is precisely the difficulty.
- **Make the question easier**: draw a coloured circle around the central symbol, and draw numbered boxes around the candidate names; ask "which number names the circled symbol, or none?". This separates choosing from reading, gives a closed answer, and lets the two errors be scored separately. (Design proposal, not tested in the sources above.)
- Always offer "no name": 606 of the 4,638 symbols have none, and a VLM asked for a name will tend to supply one.
- The ~4,000 name-symbol links allow the same LoRA to be trained on this question. The 600,000 examples of MapVLM show what is possible, not what 3,000 will give.
- Compare with the geometric rule on the same symbols, especially those where the rule fails: a VLM is useful only if it corrects those cases. OCR specialists (LightOnOCR-3, Chandra 2, PP-OCRv6) are not suited to this question: use Qwen3.8-27B, and Qwen3.5-9B once trained.

### Gaps
- No benchmark was found on historical maps that asks which label belongs to a given symbol. This is a real gap that the project could present as a contribution.
- MapCogBench does not test Qwen3.5, 3.6 or 3.8 open weights; progress since Qwen3-VL on this task is unknown.
