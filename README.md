# trustworthy-cxr-vlm

**Enhancing the trustworthiness of Vision-Language Models for chest X-ray diagnosis using RAG, Grad-CAM explainability, and uncertainty estimation, evaluated with a composite Medical Trustworthiness Score (MTS).**

M.Tech Data Science dissertation, Christ University, Bangalore.

> **Status:** Phases I–II complete; S0–S3 evaluated on the 734 held-out test patients. Phase III added trivial
> baselines, validation-selected revisions, an external localization test on NIH radiologist boxes, two
> (rejected) LoRA fine-tuning recipes, MAIRA-2 as a second base model, and a Grad-CAM head and retriever on
> MAIRA-2's chest-specific image encoder (RAD-DINO).

> **Disclaimer:** This is a research project. It is not a medical device and must not be used for clinical decisions.

---

## Overview

Vision-Language Models (VLMs) can generate radiology reports from images, but four failures keep them out of clinical use:

| Failure | What goes wrong |
| --- | --- |
| Hallucination | Findings are generated with no grounding in verified evidence |
| No explainability | Clinicians cannot see which image regions drove the output |
| Stale knowledge | Static training data misses current clinical guidance |
| Overconfidence | High-confidence answers even when the model is effectively guessing |

Existing studies examine these in isolation, and no shared metric evaluates them together. This project integrates all of them into one pipeline and scores the result with a single metric.

---

## Contribution

1. **Integrated pipeline:** VLM + Retrieval-Augmented Generation (RAG) + Grad-CAM + uncertainty estimation in one system. None of the 30 papers reviewed in Phase I combine all three trust components for medical imaging.
2. **Medical Trustworthiness Score (MTS):** a proposed composite metric covering diagnostic performance, reliability, and explainability.
3. **Stage-wise ablation:** progressive comparison that attributes trustworthiness gains to each component.

---

## Pipeline

```mermaid
flowchart LR
    A[Chest X-ray + clinical query] --> B[Vision-Language Model]
    B --> C[RAG retrieval<br/>medical knowledge base]
    C --> D[Draft report]
    D --> E[Grad-CAM<br/>explanation]
    D --> F[Uncertainty<br/>estimation]
    E --> G[Final report<br/>+ confidence flag]
    F --> G
    G --> H[MTS evaluation]
```

| Step | Component | Output |
| --- | --- | --- |
| 1 | Image + clinical query | Combined input for the VLM |
| 2 | Vision-Language Model | Initial understanding of the case |
| 3 | RAG retrieval | Relevant evidence from a medical knowledge base |
| 4 | Draft report | Report grounded in image and retrieved evidence |
| 5 | Grad-CAM | Heatmap of influential image regions |
| 6 | Uncertainty estimation | Confidence signal per prediction |
| 7 | Final output | Report + explanation + confidence flag |
| 8 | MTS | Single trustworthiness score for the system |

---

## Ablation Design

Each stage is scored with MTS to isolate what each component contributes.

| Stage | Configuration |
| --- | --- |
| S0 | Baseline VLM |
| S1 | + RAG |
| S2 | + RAG + XAI (Grad-CAM) |
| S3 | + RAG + XAI + Uncertainty |

---

## Evaluation: Medical Trustworthiness Score

| Dimension | Metrics |
| --- | --- |
| Diagnostic performance | Accuracy, precision, recall, F1 |
| Reliability | Hallucination rate, calibration (ECE, Brier), response time |
| Explainability | Grad-CAM localization accuracy, automated clinical validity |
| **MTS** | Weighted composite of the three dimensions (weights to be defined) |

---

## Results (test split, 734 patients)

All numbers come from committed files under `results/` (no number is typed by hand); 95% CIs are paired
patient-level bootstraps (B = 2,000, seed 42).

**Stage-wise ablation** (`results/ablation/ablation_test.md`, `ablation_test_camhidden.md`):

| Stage | CheXbert micro-F1 | macro-F1 | RadGraph F1 | Hallucination | ECE | Pointing Game | MTS |
|---|---|---|---|---|---|---|---|
| S0 LLaVA-Med | 0.154 | 0.115 | 0.074 | 0.914 | 0.181 | — | 0.182 |
| S1 +RAG | 0.309 | 0.089 | 0.291 | 0.848 | 0.103 | — | 0.277 |
| S2 +Grad-CAM (patch tokens / hidden layer, DR-029) | 0.309 | 0.089 | 0.291 | 0.848 | 0.103 | 0.155 / 0.203 | 0.287 / 0.295 |
| S3 +Uncertainty (patch / hidden) | 0.309 | 0.089 | 0.291 | 0.848 | 0.068 | 0.155 / 0.203 | 0.292 / 0.301 |

Pointing Game chance rate (organ-mask area) = 0.099. MTS = 0.4·D + 0.3·R + 0.3·E, weights fixed before testing (DR-021).

**Baselines without a VLM** (DR-033, `results/baselines/`): one constant normal report reaches micro-F1 0.364
(above every VLM stage) but macro-F1 0.040; copying the top retrieved training report reaches micro-F1 0.280,
macro-F1 0.121 and RadGraph 0.274, close to S1. Micro-F1 alone is therefore not evidence of clinical value.

**Review flag** (DR-028, `results/s3/review_flag_v2_test.json`): disagreement among the three retrieved reports
flags 14.9% of reports (example F1 0.248 flagged vs 0.353 kept); AURC 0.629 vs 0.662 for keeping everything
(original flag: 0.673).

**External localization** (DR-034, NIH ChestX-ray14, 984 radiologist boxes, `results/external/`): hidden-layer
Grad-CAM Pointing Game 0.279 vs chance 0.076 and a centre prior 0.215; the prior wins only on cardiomegaly.

**MAIRA-2** (DR-035, DR-038, `results_maira2/`): same patients, inputs and scorer, no retrieval.

| System | micro-F1 | macro-F1 | RadGraph F1 | Hallucination | ECE | MTS (E = 0) |
|---|---|---|---|---|---|---|
| LLaVA-Med S1 (+RAG) | 0.309 | 0.089 | 0.291 | 0.848 | 0.103 | 0.277 |
| MAIRA-2 | 0.494 | 0.354 | 0.217 | 0.482 | 0.076 | 0.359 |
| MAIRA-2 + uncertainty | 0.494 | 0.354 | 0.217 | 0.482 | 0.039 | 0.364 |

MAIRA-2 minus S1: macro-F1 +0.265 [0.197, 0.315], micro-F1 +0.185, hallucination −0.366 (all p < 0.001);
RadGraph −0.074, also against findings-only references (0.231 vs 0.288). Its review flag (re-selected on val)
has AURC 0.411 vs 0.523 for keeping everything.

**RAD-DINO Grad-CAM head** (DR-039, `results/s2/*_raddino*`, `results/external/*raddino*`, `*_encoder_stats.json`):
val macro AUROC 0.819 (CLIP 0.745). Pointing Game on IU test 0.580 vs CLIP 0.203, but a content-free centre prior
scores 0.585 there (IU targets are heart-centred organ masks). On the 984 NIH boxes: 0.564 vs CLIP 0.279 vs prior
0.215, above CLIP on every label. RAD-DINO's pretraining images include NIH ChestX-ray14 (unlabelled).

**RAD-DINO retrieval** (DR-040, `results/rag_raddino/`): adopted on val (0.3156 vs 0.3090); copy-top-1 with it
reaches micro-F1 0.331 and macro-F1 0.180 (+0.050 / +0.059 vs CLIP retrieval), above LLaVA-Med S1 on macro-F1.

**Fine-tuning** (DR-030–032, DR-036, `results_v2/`, `results_v3/`): two LoRA recipes lowered validation loss but
collapsed toward template reports; the zero-shot model was kept both times.

**Full pipelines** (DR-041, `results/ablation/full_pipelines_test.md`): with each model's Grad-CAM head on its own
encoder, MTS 0.470 for MAIRA-2 S3' vs 0.301 for LLaVA-Med S3' (0.458 if a centre prior replaced the RAD-DINO heatmap).

**Certified review flag** (DR-042, `results/s3/review_guarantee.json`): every test selective risk lies below its
Hoeffding certificate, for both models and all 10 coverages; MAIRA-2 at 80% coverage: certified 0.568, test 0.481.

**LLaVA-Med S1 with RAD-DINO retrieval** (DR-043, `results_s1raddino/`): micro-F1 0.344 vs 0.309 (p = 0.039),
macro-F1 0.135 vs 0.089 (p = 0.012); flag AURC 0.555.

**Grounded MAIRA-2 on NIH** (DR-044, `results/external/maira2_grounded_stats.json`): its own boxes hit 0.237 of
radiologist boxes vs 0.564 for RAD-DINO Grad-CAM; the finding is named for only 41% of boxes.

**External report test, Stanford CheXpert Plus** (DR-048, `results_chexpert/summary/`, aggregates only under the
Stanford research-use agreement; 562 studies pooled): LLaVA-Med S0 micro-F1 0.338 (IU: 0.154), the constant IU
normal report 0.015; S1 retrieving from the IU index drops to 0.172 (−0.166 [−0.193, −0.137]); sample agreement
still lowers ECE (0.283 → 0.228, 0.290 → 0.245), but the IU-tuned review flag inverts. MAIRA-2 arm pending.

**Dashboard**: `python src/app/build_dashboard.py` writes `reports/dashboard.html`, a self-contained page with all
of the above, built only from the result files. Open it in any browser.

---

## Dataset and Preprocessing

The pipeline uses the **Indiana University Chest X-Ray (IU X-Ray)** collection:
- Total unique patients: 3,851
- Total physical images: 7,470 verified grayscale radiographs
- Benchmark cohort: 3,666 patients (possessing valid reports and frontal views)
- View policy: Frontal projections (PA/AP) serve as primary diagnostic input; lateral views preserved in metadata.

### Patient-Level Partitioning (Seed 42)
| Partition | Patients | % of Benchmark | Abnormal % | Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- |
| `train` | 2,566 | 69.99% | 63.99% | Sole corpus for RAG vector index & VLM adaptation |
| `val` | 366 | 9.98% | 63.93% | Prompt tuning, hyperparameter selection |
| `test` | 734 | 20.02% | 64.03% | Held-out evaluation across S0-S3 ablation stages |
| `excluded_lateral_only` | 162 | N/A | 77.78% | Multi-view / lateral extension studies |
| `excluded_empty_target` | 23 | N/A | 0.00% | Empty findings and impression |

Data is split strictly at the **patient level** (`uid`) with zero patient overlap (`assert len(train_uids & test_uids) == 0`). The RAG knowledge base is built from the training split only to prevent leakage.

---

## Repository Structure

```text
TrustMedicalVLM/
├── configs/
│   ├── data_config.yaml         # Paths, seed, splits, ontology
│   └── experiment_config.yaml   # Model, prompt, decoding, RAG, Grad-CAM, uncertainty, MTS weights
├── data/
│   ├── raw/                     # Raw IU X-Ray CSVs and images (git-ignored)
│   └── processed/               # Processed master CSV, label matrix, splits manifest (git-ignored)
├── docs/
│   ├── decision_log.md          # Architecture and engineering decision records (DR-001 to DR-026)
│   └── data_card.md             # Standardized dataset documentation card
├── notebooks/
│   └── kaggle_s0_s3_generation.ipynb  # FP16 generation for the final S0-S3 runs (Kaggle, 2x T4)
├── reports/                     # Data audit report, labeler validation, figures
├── results/                     # Raw outputs + metrics per stage (labels/, prompt_selection/, s0/, s1/, s2/, s3/, ablation/)
├── src/
│   ├── data/                    # Audit, cleaning, label derivation, splitting, transforms
│   ├── models/                  # LLaVA-Med loader/generator, CLIP vision tower, prompts
│   ├── rag/                     # MedCPT text encoder, train-only hybrid retriever
│   ├── xai/                     # Grad-CAM head, Grad-CAM, anatomical targets, Pointing Game / SMR
│   ├── uncertainty/             # Sample consensus, ECE, review flag
│   ├── evaluation/              # CheXbert, BLEU/ROUGE/RadGraph, stage scorer, MTS, ablation, bootstrap CIs
│   └── pipeline/                # Runnable steps: features, RAG, generation, head training, localization
├── tests/                       # pytest suite (run before every commit)
├── requirements.txt             # Main environment
├── requirements-radgraph.txt    # Separate venv for RadGraph F1 (transformers < 5)
└── README.md
```

---

## Reproducing Data Audit and Preprocessing

### 1. Run Data Audit
To run the full empirical audit on raw data and generate figures:
```bash
python src/data/audit.py
```

### 2. Run Preprocessing and Splitting Pipeline
To clean reports, derive labels, perform patient-level splitting, and generate cryptographic file manifests:
```bash
python src/data/split_dataset.py
```

### 3. Run Automated Test Suite
```bash
python -m pytest tests/ -v
```

---

## Running Phase II (S0–S3)

Setup: `pip install -r requirements.txt` (CUDA torch as noted in the file); RadGraph in its own venv per
`requirements-radgraph.txt`, with `RADGRAPH_PYTHON` pointing to it.

**Locally (train/val work, 4-bit smoke tests on ≤ 20 patients):**
```bash
python src/evaluation/label_references.py      # CheXbert labels for all reference reports
python src/pipeline/extract_features.py        # LLaVA-Med CLIP + MedCPT features
python src/pipeline/build_rag.py               # train-only index, alpha tuned on val
python src/pipeline/train_xai_head.py          # Grad-CAM head (train), thresholds (val)
python src/pipeline/eval_localization.py --split val
python src/pipeline/run_generation.py --stage s1 --split val --limit 20 --samples 5 --tag smoke20
```

**Final generation and scoring (Kaggle, FP16, DR-027):** upload `checkpoints/xai_head.pt` as a Kaggle
dataset, then run `notebooks/kaggle_s0_s3_generation.ipynb`. It rebuilds the processed data, stops unless the
split matches the committed one, generates S0 (test), S1 + 5 samples (val, for the review flag) and S1 + 5
samples (test), then scores everything (CheXbert, BLEU/ROUGE-L, RadGraph, review flag, test localization,
ablation table, bootstrap CIs) and writes `phase2_results.zip`. Unzip it into the repo root and commit.

The same scoring can be run anywhere torch works (locally it is blocked by Smart App Control, DR-027):
```bash
python src/evaluation/evaluate_stage.py results/s0/generations_test.jsonl
python src/evaluation/evaluate_stage.py results/s1/generations_test.jsonl
python src/evaluation/evaluate_stage.py results/s1/generations_val.jsonl --uncertainty --fit-flagger
python src/evaluation/evaluate_stage.py results/s1/generations_test.jsonl --uncertainty
python src/pipeline/eval_localization.py --split test
python src/evaluation/build_ablation.py --split test
python src/evaluation/bootstrap_ci.py --split test
```

**Phase III analyses** (CPU unless noted; all read saved outputs):
```bash
python src/pipeline/tune_review_flag.py --apply-test        # review flag v2 (DR-028)
python src/evaluation/build_ablation.py --split test --loc-tag camhidden
python src/pipeline/run_baselines.py && python src/evaluation/compare_baselines.py --split test   # DR-033
python src/evaluation/findings_only_eval.py --split test --system "LLaVA-Med S1=results/s1/generations_test.jsonl" --system "MAIRA-2=results_maira2/s0/generations_test.jsonl"  # DR-037
python src/evaluation/external_localization_stats.py        # after notebooks/kaggle_nih_external.ipynb (DR-034)
python src/evaluation/compare_models.py --model-dir results_maira2 --name MAIRA-2   # after notebooks/kaggle_maira2.ipynb
python src/evaluation/build_model_comparison.py --model-dir results_maira2 --name MAIRA-2
python src/evaluation/model_calibration_stats.py --model-dir results_maira2         # DR-038
# RAD-DINO (DR-039/040; GPU for feature extraction)
python src/pipeline/extract_features.py --only raddino && python src/pipeline/train_xai_head.py --encoder raddino
python src/pipeline/eval_localization.py --split test --encoder raddino && python src/evaluation/localization_stats.py
python src/evaluation/external_encoder_stats.py              # after kaggle_nih_external.ipynb
python src/pipeline/build_rag.py --image-encoder raddino && python src/pipeline/run_baselines.py --retrieval rag_raddino
python src/evaluation/compare_retrievers.py --split test
```
GPU notebooks: `kaggle_v2_finetune.ipynb` / `kaggle_v3_finetune.ipynb` (LoRA, DR-030/032),
`kaggle_maira2.ipynb` (DR-035; needs the gated model licence and an `HF_TOKEN` Kaggle secret).

---

## Roadmap

- [x] Phase I: literature review, problem statement, objectives, methodology
- [x] Dataset audit and preprocessing (IU X-Ray)
- [x] Base VLM: LLaVA-Med v1.5 (Mistral-7B, CLIP ViT-L/14-336), 4-bit local / FP16 cloud (DR-022)
- [x] Evaluation stack: CheXbert, BLEU/ROUGE-L, RadGraph, hallucination, ECE, MTS, bootstrap CIs
- [x] S0–S3 implemented; prompt and RAG layout selected on val (DR-024, DR-025); smoke-tested on 20 patients
- [x] S2 Grad-CAM head trained (train) and localization evaluated on val
- [x] Final FP16 generation on the 734 test patients (Kaggle)
- [x] Final S0–S3 ablation table and MTS on test, with bootstrap CIs
- [x] Baselines, review flag v2, hidden-layer Grad-CAM, NIH external localization test
- [x] LoRA fine-tuning (two recipes, both rejected on validation)
- [x] MAIRA-2 second base model; RAD-DINO Grad-CAM head and retrieval
- [x] Conference paper (6 pages)
- [ ] Dissertation

---

## Known Limitations

- Report generation is evaluated on one dataset (IU X-Ray); generalization to other hospitals or modalities is not claimed.
- IU X-Ray has no gold diagnostic labels or bounding boxes. Evaluation labels come from CheXbert on both reference and generated reports; IU localization uses organ masks, and only the NIH external test (DR-034) uses radiologist-drawn boxes.
- Automated clinical validity is evaluated via standardized clinical NLP metrics (RadGraph entity/relation agreement and CheXbert diagnostic label concordance).
- The LLaVA-Med checkpoint is a community Hugging Face conversion of the official release (DR-022). Prompt and RAG choices were tuned in 4-bit on 40 val patients; final runs use FP16.
- Grad-CAM explains the frozen vision encoder through a separate head, not the language model's reasoning (DR-016). Ribs are not segmented, so rib fractures fall outside the bony-thorax target (DR-019).
- With retrieval, LLaVA-Med copies substantial text from the retrieved reports; copy overlap is reported for every RAG stage (DR-025).

---

## Author

**Justin Thomas**, M.Tech Data Science, Christ University, Bangalore  
**Guide:** Dr. S. A. Sahaaya Arul Mary  

## License

To be added.
