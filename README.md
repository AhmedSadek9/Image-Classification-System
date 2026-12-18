# Petals to the Metal — Flower Image Classification

**Alexandria National University | Deep Learning Final Project**  
**Team integration record: 16 December 2026 | Submission deadline: 19 December 2026**

## Latest integration update — 17 December 2026 (after supplemental GoogLeNet training)

This update supersedes earlier pending statements about the GoogLeNet additional hyperparameter experiment and notebook update. All earlier integration records and contributor appendices remain intact.

### GoogLeNet supplemental controlled weight decay study — completed

The original frozen checkpoint was unavailable locally. A new frozen baseline (EXP05) was trained, and both fine-tuning experiments (EXP06 and EXP07) started from its same best checkpoint. All three runs used the shared training and validation splits (10,191 and 2,548 images), seed 42, batch size 16, 224×224 inputs, ImageNet normalization, Adam, auxiliary loss weight 0.3, no augmentation and five epochs. The pretrained architecture uses ImageNet IMAGENET1K_V1 weights and 104 output classes. Fine-tuning unfreezes inception5a, inception5b and the classifier branches. The frozen stage freezes backbone parameters; the original training implementation does not explicitly freeze backbone batch-normalization running statistics in that stage.

| Experiment | Stage | Learning rate | Weight decay | Best epoch | Train accuracy (%) | Best validation accuracy (%) | Best validation loss | Epoch time total (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EXP05 | Frozen baseline | 0.001 | 0.0001 | 5 | 74.90 | 73.0769 | 1.0638907 | 691.1377 |
| EXP06 | Fine-tuning control | 0.0001 | 0.0001 | 5 | 98.75 | 81.9074 | 0.7230874 | 494.0342 |
| EXP07 | Fine-tuning weight decay | 0.0001 | 0.001 | 5 | 98.56 | 81.9859 | 0.7176088 | 449.0539 |

Total measured epoch time: 1,634.2258 seconds (27.24 minutes), excluding download and checkpoint-writing overhead. Hardware: NVIDIA GeForce RTX 4050 Laptop GPU. Trainable parameters: 4,649,784 in the frozen stage and 6,975,768 in fine-tuning; total parameters: 10,249,688.

EXP05 reproduced the originally reported frozen validation accuracy (73.08%) and loss (1.0639) to displayed precision; identical weights are not established. EXP07 improved over EXP06 by 0.07849 percentage points (two additional correct validation predictions), with validation loss reduced by approximately 0.76%. The final train–validation accuracy gap decreased from approximately 16.84 to 16.57 percentage points. These are marginal single-seed observations, not evidence of statistical superiority.

### Verification and artifacts

- Matching recorded initial checkpoint SHA-256, training split hash, validation split hash and learning rate: PASS; different weight decay: PASS.
- All three runs completed five epochs; 15 epoch checkpoints, three best checkpoints and three latest training states verified present and actual-sized. Total: 21 files, 1,013,846,082 bytes (approximately 1.01 GB). File presence and size checks do not establish successful deserialization of every checkpoint.
- Three configurations, training histories, summaries and learning curves verified present; comparison CSV and figure verified present.
- Module README updated with the supplemental experiment (heading verified at line 134).
- Original `Toqa_GoogLeNet/notebooks/GoogLeNet_Complete.ipynb` preserved. Updated `Toqa_GoogLeNet/notebooks/GoogLeNet_Complete_Updated.ipynb` contains 45 cells (40 original plus five new); notebook schema validation passed during creation. The new analysis cells read saved results without retraining. The original `GoogLeNet_Experiments.ipynb` remains unchanged.

Reproduction script: `Toqa_GoogLeNet/run_weight_decay_experiments.py`. Output directory: `Toqa_GoogLeNet/results/weight_decay_study/`, containing `EXP05_frozen_baseline/`, `EXP06_finetune_control/`, `EXP07_finetune_weight_decay/`, `experiment_comparison.csv` and `weight_decay_comparison.png`. Each run directory contains `config.json`, `training_history.csv`, `summary.json`, `learning_curves.png` and `checkpoints/` (five numbered epochs, `best_model.pth`, `last_training_state.pth`). The runner refuses to overwrite an existing study directory. Do not rerun merely to review results; use the updated notebook's supplemental analysis cells.

### Evaluation protocol and current submission status

This additional experiment was performed after the original test evaluation and used training and validation data only. It supplies explicit additional hyperparameter evidence without changing the original selected GoogLeNet checkpoint, reported test results, probability exports or ensemble weights. The new checkpoints are not replacements for missing original experiment archives. The original GoogLeNet record contains 20 epochs; the supplemental record adds 15, for 35 documented epochs overall. The original 23 outstanding epoch/best files remain outstanding unless separately recovered.

No further training is currently planned. Remaining tasks: verify original VGG16, ResNet50 and GoogLeNet checkpoint archives or accessible links; confirm ensemble Markdown save if not already confirmed; prepare the technical report PDF; complete final packaging and submission audit. Remote accessibility, clean-environment execution and full checkpoint-content verification remain unconfirmed. The historical records below are preserved for chronology, including superseded pending statements.

---

## Current integration and audit update — 17 December 2026

This update supersedes earlier pending statements where explicitly indicated. The original 16 December integration record and all contributor records are retained below as historical evidence. Audit results are based on the team’s supplied local command outputs and saved evaluation results; a clean installation and full end-to-end rerun have not been performed.

### Standardized CNN inference benchmark

RTX 4050 Laptop GPU, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, FP32, batch 16, 10 warmup iterations, 3,712 test images. All four selected checkpoints loaded strictly. Compute timing excludes data loading and host transfers; wall timing includes the data pipeline and transfers but excludes warmup and model loading.

| Model | Parameters | Compute ms/image | Wall ms/image | Test accuracy (%) | Macro F1 (%) |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 4,767,560 | 2.3985 | 11.2406 | 82.2468 | 80.2102 |
| VGG16 | 14,768,040 | 4.8721 | 12.1110 | 88.8470 | 87.5699 |
| ResNet50 | 23,721,128 | 2.4544 | 7.1853 | 92.9418 | 93.0268 |
| GoogLeNet | 10,249,688 | 2.1207 | 6.9048 | 82.7317 | 80.4638 |
| Weighted ensemble | — | 8.8583 | 17.7597 | 93.0765 | 93.5914 |

The original Custom CNN evaluation remains 82.2198% accuracy and 80.1672% macro F1; the benchmark differs by one aggregate correct prediction, with cause unverified. Preserve both records. GoogLeNet is fastest under this benchmark, ResNet50 is the strongest individual model, and the weighted ensemble is strongest overall with approximately 3.61 times ResNet50 compute latency. Equal voting and Qwen-VL were not included in this standardized benchmark; their historical results must not be treated as controlled latency comparisons.

Benchmark artifacts: `CNN_Ensemble/results/inference_benchmark/`. Final comparison: `Final_Comparison/notebooks/Final_Model_Comparison_Updated.ipynb` (9/9 code cells with saved execution counts, no saved errors); 17 comparison output files verified nonempty. Original comparison retained.

### Dataset and evaluation audit

Original dataset: 16,465 RGB PNG images, 192×192, 104 classes. Fourteen training copies excluded after exact duplicate audit; final train/validation/test counts 10,191/2,548/3,712. Original test membership preserved, including its internal duplicate. No exact cross-split pixel-hash or ID overlap; near-duplicates not assessed. All seven shared manifest, mapping and split-index hashes matched configuration; eight pipeline verification checks passed. Custom CNN uses 160×160 ImageNet normalization; pretrained CNNs use 224×224. Qwen uses its own processor.

Qwen independent saved-prediction audit passed for basic validation, constrained validation and test: manifest alignment, invalid handling, counts and macro F1. Basic validation invalid outputs 1,207/2,548; constrained 4/2,548; test 8/3,712. Test correct 1,967; incorrect 1,745 including invalid outputs. Recorded test latency 1.1038335 s/image; peak allocated GPU memory 1.6190 GiB. Prompt selection chronology is documented, not independently reconstructed.

Ensemble correct/incorrect example figures generated and inspected (`CNN_Ensemble/results/figures/ensemble_correct_predictions.png`, `ensemble_incorrect_predictions.png`). Possible failure patterns include similar colors and petal shapes, buds, complex backgrounds, multiple flowers, viewpoint and lighting; these are qualitative observations, not proven causal explanations. Ensemble corrected 45 ResNet errors and introduced 40 new errors. Confirmation of saving the accompanying notebook Markdown remains pending.

### Training records and checkpoint availability

| Component | Verified training records | Local checkpoint status at audit |
|---|---|---|
| Custom CNN | 5 main runs × 30 epochs | All 155 required main-run files present by name and size; 29 additional files; selected model strictly loaded |
| VGG16 | 159 epochs across pilot and six stages | 25 actual-sized files; 141 expected files outstanding (137 epoch files and 4 best files); selected EXP01 fine-tuning epoch 32 strictly loaded |
| ResNet50 | 87 epochs across seven runs | Selected epoch 24 actual final copy strictly loaded; seven small Git LFS pointers are not weights; 86 other distinct epoch weights not locally verified |
| GoogLeNet | 20 epochs across four runs | Selected best strictly loaded; 23 expected epoch/best files outstanding |

VGG and ResNet selected checkpoint files have been restored locally. Do not confuse accessible best weights with complete epoch archives. Verify outstanding archives or accessible download links before submission. Custom CNN selection uses validation macro F1 (r3, epoch 28); VGG selection uses validation macro F1 (EXP01 fine-tuning, epoch 32); ResNet uses validation accuracy (extended run, epoch 24). GoogLeNet logs were transcribed from original console records, not rerun; see Appendix 9. Confirm whether GoogLeNet varied an additional hyperparameter beyond learning rate; augmentation alone may not satisfy the requirement. No new training was performed during this audit.

### Code and environment audit

19 Python scripts passed static syntax parsing. All 19 notebooks passed schema and code syntax checks with zero saved execution errors. This does not establish full runtime reproducibility: some cells have no saved execution counts (including the Custom CNN notebooks, VGG training notebook and one ensemble cell). Path scan found 16 Colab-related lines in VGG and two false positives; preserve the original Colab notebook and adapt paths only in a separate local copy if needed.

Current integration environment: Python 3.11.9, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, CUDA available; core imports passed. `pip check` reported two conflicts from unrelated installed sentence-transformers 6.1.0: installed transformers 4.57.1 versus required >=5.0.0,<6.0.0, and huggingface-hub 0.36.2 versus required >=1.3.0,<2.0.0. Do not upgrade the working environment indiscriminately. Qwen recorded environment uses PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 4.57.3 and huggingface-hub 0.36.2. Use separate environments; the root requirements union is documented but not installation-tested.

### Execution order and submission checklist

1. Preserve existing shared splits and raw dataset layout. Review shared notebooks 01–04; do not regenerate splits for final evaluation.
2. Use module-specific requirements and matching PyTorch/CUDA builds. VGG training notebook requires Colab and Drive paths. Qwen setup, validation and test notebooks are 04, 05 and 06 respectively; preserve the selected prompt.
3. Use `Sadek_Custum CNN/notebooks/05_custom_cnn.ipynb` rather than the old copy; `Zenab_ResNet/notebooks/Zenab_ResNet.ipynb`; `Toqa_GoogLeNet/notebooks/GoogLeNet_Complete.ipynb` with optional training disabled for review. Do not rerun training just to populate execution counts.
4. Use saved probabilities in `CNN_Ensemble/notebooks/CNN_Ensemble.ipynb`, selected checkpoints in `CNN_Inference_Benchmark.ipynb`, and saved outputs in `Final_Model_Comparison_Updated.ipynb`. Preserve existing results or use separate output directories for deliberate reproduction.
5. Remaining before final submission: confirm VGG/ResNet/GoogLeNet epoch archives or accessible links, GoogLeNet additional hyperparameter evidence, ensemble Markdown save, technical report PDF and final packaging verification. Remote access and fresh-environment execution remain unverified.

---

## Project overview

A 104-class flower classification system comparing a scratch-trained Custom CNN, three ImageNet transfer-learning CNNs, zero-shot Qwen-VL and two CNN soft-voting ensembles. The shared pipeline v0.6.0 fixes image membership, labels and class order. This master README combines the current team results with complete historical contributor documentation below. Historical pending statements are not current team status.

## Team responsibilities

| Member | Contribution |
|---|---|
| Hana | Shared pipeline, data quality, Qwen-VL |
| Sadek | Dataset exploration, Custom CNN, CNN ensemble |
| Basmala | VGG16 |
| Zenab | ResNet50 |
| Toqa | GoogLeNet, submission coordination |

## Shared experimental protocol

| Split | Images | Purpose |
|---|---:|---|
| Train | 10,191 | Fit models |
| Validation | 2,548 | Select checkpoints, prompts and ensemble weights |
| Test | 3,712 | Final reporting |
| Total | 16,451 | |

Seed 42; 104 shared class IDs; 14 exclusions from the original training pool; original test split preserved. Never regenerate splits or tune on test results. CNN inputs are architecture-specific (Custom CNN 160×160; transfer-learning CNNs 224×224); Qwen uses its own processor. Augmentation is training-only.

## Integrated results (16 December)

All metrics below are percentages, from the saved outputs of `Final_Model_Comparison(3).ipynb` and `CNN_Ensemble(1).ipynb` (uploaded review copies).

| Model | Val accuracy | Val macro F1 | Test accuracy | Test macro F1 | Test macro precision | Test macro recall |
|---|---:|---:|---:|---:|---:|---:|
| CustomCNN | 82.46 | 81.40 | 82.22 | 80.17 | 83.22 | 79.08 |
| VGG16 | 88.85 | 87.96 | 88.85 | 87.57 | 90.03 | 86.61 |
| ResNet50 | 91.56 | 89.85 | 92.94 | 93.03 | 94.00 | 92.52 |
| GoogLeNet | 81.87 | 80.01 | 82.73 | 80.46 | 83.29 | 79.36 |
| Qwen-VL | 52.08 | 31.70 | 52.99 | 32.48 | 41.19 | 39.19 |
| Equal soft voting | 91.68 | 90.83 | 92.67 | 92.77 | 93.95 | 92.11 |
| **Weighted ensemble** | **91.92** | **91.10** | **93.08** | **93.59** | **94.63** | **93.02** |

### Ensemble methodology and error analysis

Align probabilities by image ID and shared class index; validate labels, dimensions and probability sums. Equal voting averages four CNN probability vectors. Weighted voting searches nonnegative weights summing to one in increments of 0.05 on validation only, selecting macro F1 then accuracy. Save weights before test evaluation. Selected weights: CustomCNN 0.35, VGG16 0.25, ResNet50 0.30, GoogLeNet 0.10. Qwen is not part of the CNN ensemble.

The weighted ensemble correctly classifies 3,455 test images and misclassifies 257. Compared with ResNet50: 3,410 both correct, 45 corrected by ensemble, 40 new ensemble errors, 217 both incorrect. Net improvement: five images, 0.1347 percentage points accuracy and 0.5645 points macro F1. This is a modest observed gain, not evidence of statistical significance.

### Qwen-VL

`Qwen/Qwen3-VL-2B-Instruct`, revision `89644892e4d85e24eaac8bacfd4f463576704203`, 4-bit NF4. Basic validation prompt: 35.5573% accuracy, 24.5065% macro F1; constrained prompt: 52.0801% accuracy, 31.6953% macro F1, 37.7885% macro precision, 37.6823% macro recall. Constrained prompt selected before test. Invalid test outputs: 8/3,712 (0.2155%), counted as incorrect.

### Recorded latency (not a controlled cross-device benchmark)

| Model | ms/image | Scope |
|---|---:|---|
| CustomCNN | 1.0268 | RTX 4050, batched forward |
| VGG16 | 7.5513 | Tesla T4, batch 1 forward |
| ResNet50 | 1.8140 | RTX 4060, batched forward |
| GoogLeNet | 3.381275 | RTX 4060, batched inference |
| Qwen-VL | 1103.833509 | RTX 2050, batch 1, processor/generation/decoding |
| Equal / weighted ensemble | Not measured | Pending checkpoint-based benchmark |

Do not sum these heterogeneous timings or treat them as a fair speed ranking.

## Timeline and current status

- 14 December: shared pipeline delivered; historical baseline v0.4.1.
- 15 December: Hana completed Qwen evaluation and publication (commit `2c088f9`); consolidated documentation v0.5.5.
- By 16 December: individual CNN results and probability exports integrated; weighted ensemble and error analysis saved; final comparison includes Qwen validation and test metrics. GoogLeNet complete notebook prepared and reviewed with optional training disabled.
- Remaining: confirm original selected VGG and ResNet checkpoints on integration machine, preserve epoch checkpoint archives, measure ensemble inference, finalize combined PDF report and submission package. Remote repository completeness and fresh-environment execution are not independently verified here.

## Reproduction and packaging

Use the existing `Shared_Data_Pipeline` and module-specific notebooks and requirements. Preserve original checkpoints, logs and saved results. Do not Run All on training notebooks unless deliberately reproducing in a separate output directory. For GoogLeNet use `Toqa_GoogLeNet/notebooks/GoogLeNet_Complete.ipynb` with optional runs disabled for review. Ensemble and comparison notebooks consume saved probabilities. Include notebooks, logs, figures, selected checkpoints or accessible links, epoch checkpoint archives, and final report. Keep raw data and virtual environments out of public distribution unless permitted.

The accompanying dependency archive preserves all seven supplied requirements files without combining incompatible CUDA/PyTorch versions. Install the appropriate environment for each module; no fresh installation was tested in this merge.

## Detailed contributor records

The following appendices reproduce all six supplied README texts verbatim, including historical statuses, paths and internal links. Their original relative links and table-of-contents anchors are intended for their original module locations; use the original files in the accompanying archive for navigation. The integration summary above supersedes historical team-wide pending statements only where saved notebook evidence supports completion.


---

## Appendix 1: Hana — shared pipeline historical baseline (14 December)

Source: `README(20261216-194744).md`

# Flower Image Classification — Petals to the Metal

**Alexandria National University | Deep Learning Final Project**  
**Author:** Hana — Member 1, Shared Data Pipeline and Qwen-VL  
**Submission deadline:** 19 December 2026  
**Documentation version:** 0.4.1 — 14 December 2026  
**Shared Data Pipeline version:** 0.6.0  
**Status:** Phases 0–3 completed; Phase 4 shared loader and preprocessing implemented and locally smoke-tested successfully. The shared data pipeline folder has been delivered to the team by Hana. Individual member-side installation and execution verification remain pending confirmation. Qwen-VL experiments and final model evaluation pending.

## Table of contents

- [1. Project overview](#1-project-overview)
- [2. Responsibilities and experimental protocol](#2-responsibilities-and-experimental-protocol)
- [3. Repository structure](#3-repository-structure)
- [4. Phase 0 — Environment setup](#4-phase-0--environment-setup)
- [5. Phase 1 — Dataset inspection](#5-phase-1--dataset-inspection)
- [6. Phase 2 — Data quality and integrity audit](#6-phase-2--data-quality-and-integrity-audit)
- [7. Phase 3 — Shared data preparation](#7-phase-3--shared-data-preparation)
- [8. Shared data contract](#8-shared-data-contract)
- [9. Verification and reproducibility](#9-verification-and-reproducibility)
- [10. Team usage instructions](#10-team-usage-instructions)
- [11. Limitations and methodological decisions](#11-limitations-and-methodological-decisions)
- [12. Phase 4 — Shared data loader and preprocessing](#12-phase-4--shared-data-loader-and-preprocessing)
- [13. Upcoming phases](#13-upcoming-phases)
- [14. Progress and documentation log](#14-progress-and-documentation-log)

## 1. Project overview

The project develops a reproducible image classification system for 104 flower categories using the university-provided Petals to the Metal dataset. It compares a custom convolutional neural network (CNN), ImageNet-pretrained VGG, ResNet and GoogLeNet models, and a pretrained Qwen-VL vision-language model. It also evaluates whether an ensemble of the pretrained CNNs improves classification performance.

The shared data pipeline establishes one consistent source of truth for image paths, labels, training/validation/test membership and class ordering. This is essential for fair model comparison, reproducible experiments and class-probability alignment during ensemble evaluation.

This README documents Hana's implementation and the common data contract. It does not claim that other members' models have already been trained or evaluated.

## 2. Responsibilities and experimental protocol

| Member | Assigned responsibilities |
|---|---|
| Hana | Shared data inspection, preparation, loaders/transforms, team handover; Qwen-VL zero-shot experiments and evaluation |
| Sadek | Dataset visualization, class-distribution plots, custom CNN, CNN ensemble |
| Basmala | VGG transfer learning and evaluation |
| Zenab | ResNet transfer learning and evaluation |
| Toqa | GoogLeNet transfer learning and evaluation; final package coordination |

The project specification and team work plan require:

- A single 80/20 split of the supplied training data, with stratification where feasible, a fixed seed and saved indices. The original separate test set is reserved for final evaluation.
- Consistent 104-class identifiers across all models; architecture-appropriate image preprocessing; random augmentation only on the training split.
- A custom CNN trained from scratch, with and without augmentation. For each CNN architecture, compare at least two learning rates and one additional hyperparameter.
- ImageNet-pretrained VGG, ResNet and GoogLeNet, trained first with a frozen backbone and a new classification head, then with selected layers fine-tuned.
- CNN checkpoints saved after every training epoch and selected using validation performance only.
- Qwen-VL: compare a basic zero-shot prompt against a class-constrained prompt using validation data; select and freeze a prompt before final testing. The constrained prompt requests exactly one of the 104 allowed labels.
- Evaluate all five models and the CNN ensemble using accuracy, macro F1-score and inference time. Count invalid Qwen-VL outputs as incorrect and report their count/rate separately. Include confusion analysis, example predictions, CNN learning curves, resource requirements and limitations.
- Deliver notebooks, checkpoints or accessible links, the Qwen-VL checkpoint identifier, experiment logs, generated figures and a PDF technical report.

Reference documents: `DL_Final_Project_1(2).pdf` (university specification, pp. 1–3) and `Deep Learning Plan.pdf` (team plan, pp. 1–5).

## 3. Repository structure

Current data-preparation and shared-loader layout (generated files are listed under their intended project-relative locations):

```text
Flower_Classification/
├── README.md
├── requirements.txt               # Pinned direct dependencies; PyTorch installed separately
├── .venv/                         # Local Python environment; do not distribute
├── data/
│   ├── raw/                       # Original university dataset, unchanged
│   │   ├── Classes.txt
│   │   ├── train/                  # Numeric class directories 0–103
│   │   └── test/                   # Numeric class directories 0–103
│   └── processed/
│       └── audit/
│           ├── audited_manifest.csv
│           ├── class_inspection.csv
│           ├── class_distribution.csv
│           ├── dimension_distribution.csv
│           ├── invalid_images.csv
│           ├── file_duplicates.csv
│           ├── pixel_duplicates.csv
│           ├── duplicate_groups.csv
│           ├── label_conflicts.csv
│           ├── cross_split_duplicates.csv
│           └── inspection_summary.json
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_pipeline_verification.ipynb
├── shared/
│   ├── original_train_manifest.csv
│   ├── clean_train_pool.csv
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── excluded_images.csv
│   ├── split_class_distribution.csv
│   ├── train_indices.npy
│   ├── val_indices.npy
│   ├── class_to_idx.json
│   ├── idx_to_class.json
│   ├── config.json
│   ├── dataset.py
│   ├── transforms.py
│   ├── dataloaders.py
│   └── README.md
├── results/
│   ├── validation/
│   ├── test/
│   ├── figures/
│   │   └── training_augmentation_example.png
│   └── pipeline/
│       └── pipeline_verification.json
└── reports/
```

The uploaded review copies of the notebooks have suffixes `(1)` and `(2)`; the canonical project filenames above are recommended. The loader modules, shared usage README and pipeline verification notebook are implemented and included in the handover package delivered to the team, together with requirements and verification evidence. The root-level `requirements.txt` contains the pinned direct dependencies for the shared data pipeline. PyTorch and torchvision are installed separately according to the target hardware and CUDA compatibility. A complete transitive dependency lock is not yet available. Qwen-VL notebooks will be added only when implemented. Do not commit `.venv/` or the full raw dataset to a public repository without checking distribution permissions.

## 4. Phase 0 — Environment setup

**Status: Completed and verified.**

### 4.1 Development environment

| Component | Recorded version / configuration |
|---|---|
| Operating system | Windows |
| Python | 3.11.3 |
| IDE | Visual Studio Code |
| Virtual environment | `.venv` |
| Jupyter kernel | `Python 3.11 (Flower DL)` (`flower_dl`) |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Pillow | 13.0.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| scikit-learn | 1.9.1 |
| Jupyter | 1.1.1 |
| IPykernel | 7.4.0 |
| tqdm | 4.70.1 |
| pip | 26.3.1 |
| GPU | NVIDIA GeForce RTX 2050, 4,096 MiB VRAM |
| NVIDIA driver | 610.78 |
| CUDA version displayed by `nvidia-smi` | 13.3 (driver-reported support, not proof of toolkit installation) |
| PyTorch (Phase 4) | 2.11.0+cu128 |
| torchvision (Phase 4) | 0.26.0+cu128 |
| PyTorch CUDA runtime (Phase 4) | 12.8 |
| GPU compute capability (Phase 4) | 8.6 |

The original default Python was 3.9.0. The project environment was explicitly created with Python 3.11, without removing the existing installation. At the end of Phase 0, PyTorch, torchvision, Qwen-VL and GPU runtime compatibility had not yet been verified. Phase 4 subsequently verified the installed PyTorch/torchvision environment and basic CPU/CUDA execution (see Section 12). Qwen-VL compatibility and model-specific memory feasibility remain unverified.

### 4.2 Recreate the development environment (PowerShell)

For a fresh workspace on Windows with Python 3.11 installed:

```powershell
cd "$HOME\Downloads"
mkdir Flower_Classification
cd Flower_Classification
mkdir data, notebooks, shared, results, reports
mkdir data\raw, data\processed
mkdir results\validation, results\test, results\figures
py -0p
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install numpy==2.4.6 pandas==3.1.2 pillow==13.0.0 matplotlib==3.11.2 seaborn==0.13.2 scikit-learn==1.9.1 jupyter==1.1.1 ipykernel==7.4.0 tqdm==4.70.1
python -m ipykernel install --user --name flower_dl --display-name "Python 3.11 (Flower DL)"
python -m pip check
python -c "import numpy, pandas, PIL, matplotlib, seaborn, sklearn, tqdm; print('All libraries imported successfully')"
code .
```

If local policy blocks activation, the original session used `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` (current PowerShell process only). Select the `.venv` interpreter and the registered Jupyter kernel in VS Code.

Recorded terminal outputs:

```text
Python 3.11.3
No broken requirements found.
All libraries imported successfully
Installed kernelspec flower_dl
```

The versions above are the recorded direct dependencies, not a full transitive dependency lock. The PowerShell commands reproduce the original Phase 0 environment; use the root-level `requirements.txt` included with the delivered Phase 4 package for the additional loader dependencies and verify the recorded PyTorch/torchvision versions and CUDA execution. The final environment manifest should be updated after the remaining model dependencies are installed and verified.

### 4.3 Dataset acquisition and placement

Source: [University dataset folder](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing) / [DL_Final_Project.zip](https://drive.google.com/file/d/1wJuUoXL7dED3iZ17fE16jiYhXnvTTmp1/view?usp=drivesdk).

The archive contains the provided training set, separate test set and class-name definitions. Extract it and copy the contents of its `Data` directory into `data/raw/`, without renaming files or class directories. For the original extraction location:

```powershell
Copy-Item "$HOME\Downloads\DL_Final_Project\Data\*" -Destination "$HOME\Downloads\Flower_Classification\data\raw" -Recurse
```

No physical image files were deleted, relabeled, resized or overwritten during the audit or split preparation.

## 5. Phase 1 — Dataset inspection

**Status: Completed.**  
**Notebook:** `notebooks/01_dataset_inspection.ipynb` (16 total cells, 14 executed code cells; no recorded errors).

### 5.1 Dataset structure and sample counts

| Property | Observed value |
|---|---:|
| Original training images | 12,753 |
| Original test images | 3,712 |
| Total images | 16,465 |
| Unique image IDs | 16,465 |
| Classes | 104 |
| Training class directories | 104 |
| Test class directories | 104 |
| Missing or unexpected class IDs | 0 |
| Image format | PNG |
| Original image dimensions | 192 × 192 pixels (all images) |
| Color mode | RGB (all images) |
| Empty training/test classes | 0 / 0 |

Training and test directory names are identical sets of numeric class identifiers from 0 to 103. The original dataset is already labeled by folder membership.

### 5.2 Class label extraction and normalization

The `CLASSES` list in `Classes.txt` was parsed using `ast.parse` and `ast.literal_eval`, rather than executing the file. The original list order defines the numeric identifiers. All 104 labels were non-empty and unique after trimming surrounding whitespace with `str.strip()`.

| Class ID | Original label (quoted to show spaces) | Canonical label |
|---:|---|---|
| 87 | `"cyclamen "` | `cyclamen` |
| 90 | `"hippeastrum "` | `hippeastrum` |

No other label changes were applied. The original `Classes.txt` was preserved. Examples of canonical mapping: 0 = pink primrose, 5 = tiger lily, 53 = sunflower, 67 = iris, 103 = wild rose.

**Important:** numeric folder names sorted as strings produce `0, 1, 10, 100, ...`, not numeric order. Default torchvision `ImageFolder` class indexing can therefore disagree with the original class IDs. Every model must use the shared CSV labels and mapping rather than independently infer labels or sort class names alphabetically.

### 5.3 Original manifest creation

The inspection notebook iterates over class directories in numeric order and image paths in sorted order. Every record receives a stable `image_id` equal to its path relative to `data/raw`, such as `train/0/01d73c99c732ea313428ab.png`. Relative paths use forward slashes and avoid machine-specific absolute paths.

The initial manifest records `image_id`, `relative_path`, `filename`, `class_id`, `class_name`, `source_split` (`original_train` or `original_test`) and `extension`. The integrity audit extends this manifest with image properties and hashes.

## 6. Phase 2 — Data quality and integrity audit

**Status: Completed.**  
**Notebook:** `01_dataset_inspection.ipynb`, cells 9–16.  
**Output directory:** `data/processed/audit/`.

### 6.1 Image verification methodology

Each image was inspected without changing the raw dataset:

1. Read the original file bytes and compute SHA-256 (`file_hash`).
2. Check image structure with Pillow `Image.verify()`.
3. Reopen the image and force complete decoding with `Image.load()`.
4. Record format, color mode and file size; apply EXIF orientation correction and convert to RGB in memory.
5. Record oriented width and height. Compute SHA-256 over a dimension/mode prefix (`width x height|RGB|`, without spaces around `x`) and the decoded RGB pixel bytes (`pixel_hash`).
6. Record validity and any exception in the audited manifest.

`file_hash` detects byte-identical files; `pixel_hash` detects identical decoded RGB images with matching dimensions, even if file metadata differs. Neither method guarantees detection of resized, cropped, visually similar or otherwise transformed near-duplicates.

### 6.2 Audit findings

| Quality check | Observed result |
|---|---:|
| Valid images | 16,465 (100%) |
| Corrupted or unreadable images | 0 |
| Empty class folders | 0 |
| Images involved in file-hash duplicate groups | 30 |
| Images involved in pixel-hash duplicate groups | 30 |
| Exact pixel duplicate groups | 15 |
| Conflicting-label duplicate groups | 0 |
| Within-original-training duplicate groups | 11 |
| Original train–test duplicate groups | 3 |
| Within-original-test duplicate groups | 1 |
| Unique training image dimensions | 1 |

Every duplicate group contained two images. The three cross-split groups affected class IDs 5 (tiger lily), 53 (sunflower) and 68 (windflower). The single within-test group belongs to class 69 (tree poppy).

### 6.3 Class distribution and imbalance

The original training distribution is highly imbalanced:

| Statistic | Value |
|---|---:|
| Minimum images per class | 18 |
| Maximum images per class | 782 |
| Mean | 122.62 |
| Median | 88 |
| Sample standard deviation | 148.21 |
| Maximum/minimum ratio | 43.44:1 |

| Largest training classes | Count | Smallest training classes | Count |
|---|---:|---|---:|
| Iris | 782 | Moon orchid | 18 |
| Wild rose | 743 | Alpine sea holly | 18 |
| Wild geranium | 703 | Bolero deep blue | 18 |
| Common dandelion | 563 | Fire lily | 19 |
| Sunflower | 460 | Red ginger | 19 |

Stratification is used to retain approximate class proportions, not to balance classes. No oversampling, undersampling, class weighting or synthetic augmentation was performed during preparation. The imbalance motivates reporting macro F1 alongside accuracy. Training-only imbalance treatments may be evaluated as separate model experiments, without altering the frozen split.

Dataset image grids and class distribution plots are assigned to Sadek; numerical inspection tables are available to support that work.

### 6.4 Audit artifacts

| File | Contents |
|---|---|
| `audited_manifest.csv` | 16,465 rows; original identity/label/path metadata, dimensions, mode, format, size, file and pixel hashes, validity, errors |
| `class_inspection.csv` | 104 rows; original/canonical class names and whitespace-correction flag |
| `class_distribution.csv` | Original train, test and total counts for each of 104 classes |
| `dimension_distribution.csv` | Training dimension frequencies; one row: 192 × 192, 12,753 images |
| `invalid_images.csv` | Invalid-image records; header only (zero rows) |
| `file_duplicates.csv` | 30 records involved in exact file-hash duplicates |
| `pixel_duplicates.csv` | 30 records involved in exact decoded-pixel duplicates |
| `duplicate_groups.csv` | 15 groups with hash, image count, unique-label count and unique-split count |
| `label_conflicts.csv` | Conflicting-label groups; header only (zero rows) |
| `cross_split_duplicates.csv` | Three groups shared by the original training and test sets |
| `inspection_summary.json` | Machine-readable audit counts and summary statistics |

## 7. Phase 3 — Shared data preparation

**Status: Completed and independently checked against the exported records.**  
**Notebook:** `notebooks/02_data_preparation.ipynb` (14 cells, 7 executed code cells; no recorded errors).  
**Output directory:** `shared/`.

### 7.1 Duplicate-handling policy

To reduce exact duplicate leakage while retaining the provided test set:

1. Sort original training records by `class_id` and `relative_path`; assign zero-based `original_train_index` values.
2. Collect the original test pixel hashes. Exclude all training records whose pixel hash occurs in the test set (three records).
3. Among the remaining training records, keep the first canonical record per pixel hash and exclude later copies (11 records).
4. Preserve the complete original test manifest, including its one internal duplicate pair.
5. Record all exclusions in `excluded_images.csv`; do not delete raw images.

| Exclusion reason | Count |
|---|---:|
| `exact_train_test_overlap` | 3 |
| `exact_duplicate_within_training` | 11 |
| Total | 14 |

Excluded training paths for the cross-split groups:

```text
train/5/8ed9939cd8870da3471d68.png
train/53/c49647f49482adc55a65e1.png
train/68/ba48cc160f855958431e76.png
```

The preserved test pair consists of `test/69/71fec8271708a526fbefd6.png` and `test/69/fa3937546e5052eb186fa5.png`. Keeping both preserves the university-defined test set, but gives that exact image two observations in final metrics. This is a documented evaluation limitation.

The exclusion policy is an implementation decision to address the observed duplicates, not an additional explicit university requirement. It uses test hashes only for integrity checking and training-side exclusions; no test performance or prediction results were used.

### 7.2 Reproducible stratified splitting

The clean training pool contains 12,739 records (12,753 − 14). The split uses scikit-learn `train_test_split` with seed 42, a validation fraction of 0.20 and class IDs as the stratification target:

```python
pool_positions = np.arange(len(clean_pool))
train_positions, val_positions = train_test_split(
    pool_positions,
    test_size=0.20,
    random_state=42,
    stratify=clean_pool["class_id"],
)
train_df = clean_pool.iloc[np.sort(train_positions)].copy().reset_index(drop=True)
val_df = clean_pool.iloc[np.sort(val_positions)].copy().reset_index(drop=True)
train_indices = train_df["original_train_index"].to_numpy(dtype=np.int64)
val_indices = val_df["original_train_index"].to_numpy(dtype=np.int64)
```

The index arrays refer to zero-based **row positions in `original_train_manifest.csv`**, not positions in the clean pool or individual class folders. The saved split CSVs are the authoritative membership and order for all downstream models.

### 7.3 Final sample counts

| Stage | Images | Classes |
|---|---:|---:|
| Original training | 12,753 | 104 |
| Excluded training copies | 14 | — |
| Clean training pool | 12,739 | 104 |
| Final training | 10,191 | 104 |
| Final validation | 2,548 | 104 |
| Original test (preserved) | 3,712 | 104 |
| Total included | 16,451 | 104 |

Training accounts for 79.9984% of the clean training pool and validation for 20.0016%. Minor rounding deviations are expected with integer image counts. The per-class validation fraction ranges from 16.67% to 22.22%; all classes are represented in every split.

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Minimum class count | 14 | 3 | 5 |
| Maximum class count | 625 | 156 | 228 |
| Mean class count | 97.99 | 24.50 | 35.69 |
| Median class count | 70.5 | 17.5 | 25.5 |
| Missing classes | 0 | 0 | 0 |

Examples of the final per-class distribution:

| Class ID / name | Original train | Excluded | Train | Val | Test |
|---|---:|---:|---:|---:|---:|
| 67 / Iris | 782 | 1 | 625 | 156 | 228 |
| 103 / Wild rose | 743 | 0 | 594 | 149 | 216 |
| 4 / Wild geranium | 703 | 0 | 562 | 141 | 205 |
| 49 / Common dandelion | 563 | 0 | 450 | 113 | 164 |
| 53 / Sunflower | 460 | 2 | 366 | 92 | 134 |
| 6 / Moon orchid | 18 | 0 | 14 | 4 | 5 |
| 34 / Alpine sea holly | 18 | 0 | 15 | 3 | 5 |
| 44 / Bolero deep blue | 18 | 0 | 15 | 3 | 5 |

See `shared/split_class_distribution.csv` for all 104 classes.

## 8. Shared data contract

### 8.1 Artifacts

| File | Records / entries | Purpose |
|---|---:|---|
| `original_train_manifest.csv` | 12,753 | Canonical original training reference for saved indices |
| `clean_train_pool.csv` | 12,739 | Training pool after exclusions, before splitting |
| `train.csv` | 10,191 | Authoritative training membership and labels |
| `val.csv` | 2,548 | Authoritative validation membership and labels |
| `test.csv` | 3,712 | Original test membership and labels |
| `excluded_images.csv` | 14 | Training-side exclusions, original indices and reasons |
| `split_class_distribution.csv` | 104 | Counts and validation fractions per class |
| `train_indices.npy` | 10,191 | Original training row indices (`int64`) |
| `val_indices.npy` | 2,548 | Original validation row indices (`int64`) |
| `class_to_idx.json` | 104 | Canonical name → numeric ID |
| `idx_to_class.json` | 104 | Numeric ID (JSON string key) → canonical name |
| `config.json` | 1 object | Dataset parameters, counts, versions, exclusion policy and integrity hashes |

### 8.2 Manifest schema

| Field | Meaning |
|---|---|
| `original_train_index` | Zero-based original training-manifest row position (training/validation records; absent from test) |
| `image_id` | Stable unique record ID, equal to `relative_path` |
| `relative_path` | Path relative to `data/raw/`; begins with original source folder `train/` or `test/` |
| `class_id` | Integer original class ID in range 0–103 |
| `class_name` | Canonical flower name, as defined by the saved mapping |
| `pixel_hash` | SHA-256 of oriented RGB image dimensions/mode and pixels |
| `split` | Final membership: `train`, `val` or `test` (present in final split CSVs) |
| `exclusion_reason` | Reason a training image was excluded (exclusions file only) |

A validation record still points into the original `train/` directory. Its final membership is `val`; the directory name does not determine final split membership. There is no physically copied validation directory.

`split_class_distribution.csv` additionally contains `class_id`, `class_name`, `original_train_count`, `excluded_count`, `train_count`, `val_count`, `test_count` and `val_fraction`.

### 8.3 Class-probability and prediction ordering

Every CNN must produce 104 output scores in the original ID order 0–103. For example, probability column 53 represents sunflower. During ensemble integration, align predictions by `image_id` and confirm identical class order before averaging probabilities. Evaluation should retain manifest row order or explicitly join by image ID.

The Qwen-VL pipeline will use the same allowed canonical class names and saved IDs. Its image processor will be model-specific rather than reusing the CNN tensor normalization.

## 9. Verification and reproducibility

### 9.1 Completed checks

| Verification | Result |
|---|---|
| All classes present in train, validation and test | 104 each |
| Image IDs unique within each split | Passed |
| Cross-split image ID overlap (all three pairs) | 0 |
| Cross-split pixel-hash overlap (all three pairs) | 0 |
| Duplicate pixel hashes within final train / validation | 0 / 0 |
| Internal test duplicate groups retained | 1 |
| Excluded training records absent from clean/train/val sets | Passed |
| Union of final train and val records equals clean pool | Passed |
| Saved indices resolve to corresponding original manifest records | Passed |
| Class mapping is bijective and agrees with CSV labels and folder IDs | Passed |
| Per-class counts match exported distribution table | Passed |
| Original test paths, labels and hashes preserved in exported test manifest | Passed |
| Repeating stratified split with seed 42 reproduces both saved index arrays | Passed in independent metadata check |
| Saved artifact fingerprints | 8/8 SHA-256 matches (seven split/mapping/index files plus audited manifest) |
| Original file paths exist | Passed in Hana's executed notebook |

Verification of the exported metadata was performed independently of the notebook output. The raw image files were not supplied for that independent review, so raw file existence and full image decoding are evidenced by the locally executed notebook and audit records, not by a second raw-image scan.

### 9.2 Verify artifact fingerprints before use

`config.json` records the SHA-256 fingerprints of `train.csv`, `val.csv`, `test.csv`, both mapping JSON files and both index arrays, plus `audit_sha256` for the audited manifest. These fingerprints detect unintended byte changes; they do not cover all auxiliary CSV files or raw images individually at load time.

Run this check from the project root (or set `root` explicitly):

```python
from pathlib import Path
import hashlib
import json

root = Path.cwd()
shared = root / "shared"
config = json.loads((shared / "config.json").read_text(encoding="utf-8"))
for filename, expected in config["split_sha256"].items():
    actual = hashlib.sha256((shared / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Integrity mismatch: {filename}")
print("All seven shared artifact hashes match.")

# Optional audit check when the audit directory is available:
audit_file = root / "data" / "processed" / "audit" / "audited_manifest.csv"
if audit_file.is_file():
    if hashlib.sha256(audit_file.read_bytes()).hexdigest() != config["audit_sha256"]:
        raise ValueError("Audit manifest integrity mismatch")
    print("Audit manifest hash matches.")
```

The preparation notebook refuses to overwrite an existing final split CSV if its ordered image IDs differ from the newly generated split. That guard protects membership/order, not every metadata field; the exported fingerprint checks provide an additional safeguard. Do not overwrite the shared files or regenerate split membership on another machine without coordinated review.

## 10. Team usage instructions

### 10.1 Use the existing shared split

1. Obtain the same original university dataset and preserve its relative folder structure under `data/raw/`.
2. Copy the complete `shared/` data-contract directory from Hana's frozen version. Keep all filenames unchanged.
3. Verify the saved fingerprints and expected counts. Use the exported `train.csv`, `val.csv` and `test.csv`, not a new random split or direct folder scan.
4. Do not use `ImageFolder` defaults to assign class indices or train on the original full training folder. Doing so can include excluded images and validation samples.
5. The shared loader is implemented and locally verified; use it with the relevant model's transforms after verifying the member-side installation of the delivered team package. Follow `shared/README.md` and Section 12. The following original example remains a metadata/path reading demonstration, not the final training loader.

```python
from pathlib import Path
import json
import pandas as pd
from PIL import Image, ImageOps

root = Path.cwd()  # Run from Flower_Classification, or set your own root.
raw = root / "data" / "raw"
shared = root / "shared"
train_df = pd.read_csv(shared / "train.csv")
val_df = pd.read_csv(shared / "val.csv")
idx_to_class = json.loads((shared / "idx_to_class.json").read_text(encoding="utf-8"))
assert len(train_df) == 10191 and len(val_df) == 2548
row = train_df.iloc[0]
label = int(row["class_id"])
with Image.open(raw / row["relative_path"]) as image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    print(rgb.size, label, idx_to_class[str(label)])
```

Keep the test split reserved for final evaluation. Any model or prompt changes must be selected using training/validation data only.

### 10.2 Quick start — shared CNN DataLoaders

Run the following from the project root (or set `ROOT` explicitly when working from a notebook directory). The example uses the implemented shared modules rather than scanning raw class folders or creating a new split.

```python
from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
assert (ROOT / "shared" / "config.json").is_file()
assert (ROOT / "data" / "raw" / "train").is_dir()
sys.path.insert(0, str(ROOT / "shared"))

from dataset import verify_contract
from dataloaders import make_loader, seed_everything

verify_contract(ROOT / "shared")
seed_everything(42)

# ImageNet-pretrained CNNs: VGG, ResNet and GoogLeNet.
train_loader = make_loader(
    ROOT, "train", batch_size=16, augment=True,
    normalization="imagenet", seed=42, num_workers=0,
    return_image_id=True,
)
val_loader = make_loader(
    ROOT, "val", batch_size=16, augment=False,
    normalization="imagenet", seed=42, num_workers=0,
    return_image_id=True,
)

images, labels, image_ids = next(iter(train_loader))
print(images.shape)
print(labels.dtype)
print(len(image_ids))
```

Expected first-batch output for the documented configuration:

```text
torch.Size([16, 3, 224, 224])
torch.int64
16
```

For the custom CNN, use `normalization="none"` consistently across training, validation and final test. Compare `augment=False` and `augment=True` on the training split only, resetting the seed and recreating loaders for each independent run. Batch size 16 is a verified loading configuration, not a guaranteed model training capacity; adjust it to the available memory.

For Qwen-VL, use `FlowerDataset(ROOT, "val", transform=None, return_image_id=True)` (import `FlowerDataset` from `dataset`) and apply the selected model's own image processor. Do not apply CNN normalization to Qwen-VL inputs.

Do not run test inference until the final checkpoint or prompt and evaluation settings have been frozen. For ensemble integration, preserve the original 104-class output order and align predictions by `image_id`.

### 10.3 Regenerate data preparation for audit purposes

The normal team workflow is to consume the existing split, not rerun the split notebook. If regeneration is necessary in a separate workspace:

- Open the original `01_dataset_inspection.ipynb` and run all cells with the correct kernel. Its project path was configured for `~/Downloads/Flower_Classification`; adjust that path when using a different workspace.
- Confirm the expected audit summary and the duplicate-handling assumptions before running `02_data_preparation.ipynb`. The latter locates the project root by searching the working directory and its parents for the audited manifest.
- Run the second notebook and compare all split IDs, indices, mapping and hashes against the frozen version. A change to the dataset or dependency versions may alter results; never silently replace the shared split.

## 11. Limitations and methodological decisions

- **Exact duplicate detection only:** zero cross-split pixel-hash overlap does not establish absence of near-duplicates or all forms of leakage. No perceptual hash or image-embedding similarity audit was implemented.
- **Preserved test duplicate:** the original test set retains a pair of identical images from class 69. All 3,712 test rows remain part of the planned official evaluation.
- **Class imbalance:** the 43.44:1 original training imbalance remains substantial; small-class validation estimates may be unstable. Macro F1 and per-class confusion analysis are important.
- **Label quality:** numeric IDs and label consistency were validated; botanical correctness of every supplied label was not manually verified.
- **Preprocessing:** during the audit, images were decoded and normalized to RGB in memory for audit only. Phase 4 subsequently implemented and locally smoke-tested model-ready tensor resizing, scaling, normalization and training-only random augmentation. These are baseline settings, not validation-optimized or exhaustive checks; architecture owners must document deviations from weight-specific inference recipes. Images are never rewritten on disk.
- **Reproducibility scope:** the saved manifests and indices are authoritative; a fixed seed alone does not guarantee identical future results across library versions or hardware. Full model-level reproducibility is pending.
- **Resource constraints:** the local RTX 2050 has 4 GB VRAM. Qwen-VL checkpoint size, quantization, device placement and runtime feasibility must be tested before choosing the final model setup.
- **No model results yet:** accuracy, macro F1, inference time, Qwen invalid-output rate and ensemble performance are pending actual experiments. No estimated or fabricated model scores are reported.

## 12. Phase 4 — Shared data loader and preprocessing

**Status:** Implemented and locally smoke-tested successfully on Hana's RTX 2050. The shared folder has been delivered to the team; member-side installation and execution verification remain pending confirmation.

**Date:** 2026-12-14

### Step 4.1 — PyTorch runtime verification

Python 3.11.3, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 were used on Windows. PyTorch reported CUDA 12.8, an NVIDIA GeForce RTX 2050 with 4.0 GiB VRAM and compute capability 8.6. `pip check` reported no broken requirements. CPU and CUDA matrix multiplication both matched the reference tensor `[[19, 22], [43, 50]]`. CUDA batch transfer was subsequently verified. These observed matrix multiplication outputs are recorded in `03_pipeline_verification.ipynb`, cells 2–3; the GPU result resided on `cuda:0`. This confirms basic CUDA execution, not that every model fits in 4 GiB.

#### Reproduce the verified PyTorch environment

From the project root with the Python 3.11 virtual environment activated:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

The pinned PyTorch and torchvision commands target the CUDA 12.8 configuration verified on Hana's Windows RTX 2050 environment. Other team members may need different compatible builds depending on their hardware, operating system and NVIDIA driver. After installation, run the CPU/CUDA execution checks in cells 2–3 of `notebooks/03_pipeline_verification.ipynb` (adjust the project path for local setup where necessary). The direct dependency pins do not constitute a complete transitive dependency lock.

### Step 4.2 — Manifest-based dataset loader

`shared/dataset.py` implements `FlowerDataset` and `verify_contract`. It preserves frozen CSV row order, numeric IDs 0–103, relative paths and optional image IDs. Images are loaded as RGB PIL images with EXIF orientation handling; transformations are optional. All seven frozen artifact fingerprints matched. Dataset initialization returned 10,191 training, 2,548 validation and 3,712 test records with 104 classes each. Six selected train/validation images decoded correctly as 192 × 192 RGB and all 16,451 paths existed. No cross-split image-ID or recorded pixel-hash intersections were detected. The test split was not decoded during Phase 4. These checks were recorded in notebook cells 4–9. Pixel hashes are reused from the earlier audit rather than recalculated; the original dataset and frozen splits remain unchanged.

### Steps 4.3–4.4 — Preprocessing and augmentation

`shared/transforms.py` exposes `build_transform`. The default CNN input size is 224 × 224 (bilinear interpolation, antialiasing enabled). `ToTensor` converts RGB images to float32 CHW tensors scaled to [0, 1]. The selected sample produced shape `(3, 224, 224)`, scaled range [0, 1] and ImageNet-normalized range approximately [-2.1179, 2.6400]. Channel means are (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Custom CNN baseline uses scaling without ImageNet normalization; pretrained CNNs use ImageNet normalization. Qwen-VL uses its own processor. The documented callable is `build_transform(split, augment=False, normalization='imagenet', image_size=224)`; the custom CNN can use `normalization='none'`. VGG, ResNet and GoogLeNet use ImageNet normalization. This shared baseline is not an exact reproduction of every weight-specific inference recipe; architecture owners must document any necessary deviations.

Optional training-only augmentation applies horizontal flipping (p=0.5), rotation (±15°, bilinear interpolation, zero fill), brightness, contrast and saturation jitter (±10% each), with hue and vertical flips disabled. Validation and test augmentation requests raise `ValueError`. The same seed reproduced identical augmented tensors, and different seeds produced variation on the selected sample. Validation and test transforms were equal and deterministic when applied to a training image. The gaura example with seeds 42–45 was saved to `results/figures/training_augmentation_example.png`. These are baseline settings, not empirically optimized or validation-selected augmentation parameters. Images are transformed in memory, never rewritten on disk.

### Step 4.5 — Shared batch loaders

`shared/dataloaders.py` implements `make_loader`, `seed_everything` and `seed_worker`. The smoke test uses batch size 16, zero workers, seed 42, shuffle only for training, `drop_last=False`, and stable image IDs. Evaluation loaders preserve manifest order. All loaders use a seeded generator, optional image IDs, and configurable batch size, normalization and worker count. Worker count defaults to zero for Windows notebook compatibility. Batch size 16 is an initial smoke-test setting, not a proven training setting for all models. Global RNG seeding and worker seeding support repeatability; exact reproducibility across devices, library versions or training operations is not guaranteed.

| Split | Images | Batches | Final batch | Shuffle |
|---|---:|---:|---:|---|
| Train | 10,191 | 637 | 15 | Yes |
| Validation | 2,548 | 160 | 4 | No |
| Test | 3,712 | 232 | 16 | No |

Train, validation, custom CNN without augmentation, and custom CNN with augmentation all returned verified `(16, 3, 224, 224)` float32 tensors, int64 labels and 16 unique image IDs per sampled batch. Labels matched the CSV metadata. Recreated training loaders produced identical initial shuffled ID order with the same seed. A validation batch transferred successfully to `cuda:0`.

### Step 4.6 — Verification evidence

**Earlier independent implementation checks (before local original-image verification):** CPU tests using the actual uploaded manifests and synthetic RGB images passed artifact checks, shape/scaling/normalization, augmentation restrictions, seeded augmentation, sampler selection and small-batch loading. The original image files and CUDA device were unavailable in that independent test environment. At that interim stage, Steps 4.3–4.5 were implemented but pending local verification, and notebook cells 10–18 were required to verify original-image transformations and actual batch transfer before handover. The two expected artifacts were `results/figures/training_augmentation_example.png` and `results/pipeline/pipeline_verification.json`.

**Subsequent local verification (final Phase 4 update):** The earlier pending status was superseded by successful local smoke testing; both expected artifacts are now documented as generated. The earlier independent CPU checks and subsequent local checks are distinct evidence, not two independent original-image or CUDA audits.

Executed notebook: `notebooks/03_pipeline_verification.ipynb` (18 cells; 15 executed code cells, no recorded errors). Eight checks in `results/pipeline/pipeline_verification.json` are marked passed: scaling/normalization, evaluation determinism, augmentation guards, seeded augmentation, loader configuration, train/validation batches, seeded initial batch order, and device transfer. The test loader configuration was inspected without decoding test images. The package contains the saved notebook output and an extracted copy of its JSON and augmentation figure.

**Limitations:** These are smoke tests, not exhaustive checks of every transformed sample, model training capacity, complete epoch reproducibility or near-duplicate leakage. A fixed seed does not guarantee deterministic training across devices. Rotation introduces zero-filled corners; augmentation usefulness must be assessed on validation. The original 3,712 test images remain reserved for final evaluation.

### Step 4.7 — Team handover and delivery

**Status:** Delivered to the team (confirmed by Hana on 14 December 2026). Member-side setup and verification are pending confirmation.

**Handover version:** Shared Data Pipeline v0.6.0.

A portable package contains the unchanged shared manifests, class mappings, indices, configuration, loader modules, requirements, executed notebooks, audit tables, verification evidence and `shared/README.md`. Raw images are not included; members must use the original dataset under `data/raw`. All seven frozen artifact fingerprints were checked again during packaging. The team must use the saved split rather than rerun the splitting notebook or scan class folders directly. Each member should verify their installation, fingerprints and image paths. Hana confirmed that the shared project folder was delivered to the team on 14 December 2026. This completes the delivery step. Successful installation, execution and verification on each teammate's machine have not yet been confirmed; these are separate follow-up checks and are not claimed as completed.

**Next:** Proceed with Qwen-VL checkpoint and resource feasibility selection while team members verify their local setups. No model scores have been generated yet. Do not regenerate the frozen splits or use test images to choose settings.

### 12.1 Original Phase 4 acceptance plan (historical reference)

The following requirements were documented before implementation. The observed results above supersede the original proposed/pending implementation status; package delivery is complete; member-side verification remains outstanding.

- Install compatible PyTorch/torchvision builds and verify CPU/GPU execution.
- Implement `shared/dataset.py`, `shared/transforms.py` and `shared/dataloaders.py` (proposed filenames).
- Use saved manifests, explicit class IDs and RGB decoding; verify integrity and enforce the training/evaluation augmentation boundary.
- Proposed common CNN size: 224 × 224; proposed pretrained normalization: ImageNet mean `[0.485, 0.456, 0.406]`, standard deviation `[0.229, 0.224, 0.225]`. Confirm architecture-specific requirements before freezing transforms. Provide optional training augmentation and configurable custom CNN normalization.
- Verify tensor shapes, dtypes, label ranges, deterministic validation/test transforms, training augmentation behavior, batch handling and split membership in `03_pipeline_verification.ipynb`.
- Document exact dependencies, settings, examples and limitations; deliver the shared data package and usage note to the team.

## 13. Upcoming phases

The following remaining actions are plans, not records of completed implementation.

### Team handover — remaining verification

- Shared folder delivery: completed by Hana on 14 December 2026.
- Confirm each member can access the delivered files and complete local setup.
- Each member must verify their installation, frozen fingerprints and original image paths before consuming the shared loader and split.
- Keep the test set reserved for final evaluation and document architecture-specific preprocessing changes.

### Phase 5 — Qwen-VL zero-shot classification

- Select and record the exact pretrained checkpoint ID, revision (where available), processor, runtime/device and resource requirements.
- Conduct a training/validation-only smoke test, then compare basic and class-constrained zero-shot prompts on the same validation records.
- Define and freeze label parsing, generation parameters and invalid-output handling. Store raw responses, parsed labels, ground truth, image IDs and per-image inference times.
- Compare prompt validation metrics; select and freeze the final prompt and evaluation configuration before touching the test set for inference.
- Run final test evaluation and report accuracy, macro F1 over the 104 classes, inference time, invalid output count/rate, confusion analysis and representative correct/incorrect predictions.
- Document the exact timing protocol, hardware and limitations. Do not tune using final test results.

## 14. Progress and documentation log

| Phase | Status | Evidence |
|---|---|---|
| 0 — Project/environment setup | Complete | Terminal installation and import checks |
| 1 — Dataset inspection | Complete | Executed inspection notebook and manifest |
| 2 — Data quality audit | Complete | Eleven audit files and recorded checks |
| 3 — Shared data preparation | Complete | Executed preparation notebook and twelve shared artifacts |
| 4 — Shared loader and preprocessing | Complete (local smoke tests) | Implemented modules; executed verification notebook; eight passed checks; augmentation figure; CPU/CUDA checks |
| Team handover | Delivered; member-side setup and execution verification pending confirmation | Hana confirmed delivery on 2026-12-14; frozen data contract, loader modules, requirements, executed notebooks, audit tables, evidence and shared usage README; all seven fingerprints rechecked during packaging |
| 5 — Qwen-VL experiments | Pending | No checkpoint selected or evaluated yet |
| Final technical report | Pending | Methodology documented to date; results sections still pending |

### Changelog

| Version | Date | Changes |
|---|---|---|
| 0.1.0 | 2026-12-14 | Environment setup, project structure, original dataset acquisition and inspection |
| 0.2.0 | 2026-12-14 | Image verification, label normalization, class imbalance analysis, duplicate and leakage audit |
| 0.3.0 | 2026-12-14 | Documented training-side duplicate exclusions, frozen stratified split, shared data contract and independent metadata integrity checks |
| 0.4.0 | 2026-12-14 | Integrated Phase 4 interim and final updates; documented installed runtime, manifest loader, CNN transforms, seeded batch loaders, independent CPU and local CUDA verification, generated artifacts and prepared handover package |
| 0.4.1 | 2026-12-14 | Distinguished documentation and pipeline versions; verified requirements location and direct dependencies; added pinned PyTorch installation instructions and shared DataLoader quick start; recorded completed team delivery and remaining member-side verification |

These version entries are documentation milestones, not claims of existing Git tags or separate repository releases.

### Documentation update convention

After every implemented and verified step, append its documentation to the relevant section and update the status/changelog. Use the following template. Keep planned actions separate from observed outputs; do not mark a step complete until its checks pass.

```markdown
### Phase X / Step Y — Descriptive title

**Status:** Completed / In progress / Blocked
**Date:** YYYY-MM-DD
**Objective:** What the step achieves and why it is necessary.

**Implementation:** Files, functions, commands, algorithms and exact settings.

**Inputs:** Data files, model identifiers or dependencies used.

**Outputs:** Generated files, observed counts, metrics or logs.

**Verification:** Tests performed, expected vs. actual results, and pass/fail status.

**Decisions and limitations:** Rationale, assumptions, unresolved issues and impact.

**Reproduction:** Commands or notebook cells required to reproduce the step.

**Next step:** The next dependency or experiment, without claiming completion.
```



---

## Appendix 2: Hana — consolidated pipeline and Qwen-VL (15 December)

Source: `README(20261216-194728).md`

# Flower Image Classification — Petals to the Metal

**Alexandria National University | Deep Learning Final Project**  
**Author:** Hana — Member 1, Shared Data Pipeline and Qwen-VL  
**Submission deadline:** 19 December 2026  
**Documentation version:** 0.5.5 — 15 December 2026 (successful main-branch publication and verification; previous versions retained in the changelog)  
**Shared Data Pipeline version:** 0.6.0  
**Status:** Phases 0–4 complete; shared pipeline delivered to the team on 14 December 2026 (member-side verification remains unconfirmed). Phase 5 Steps 5.1–5.10 completed locally on 15 December. Step 5.11: independent artifact review completed, post-install dependency snapshot created locally, and Hana’s 20-page technical PDF report prepared. Publication to the shared GitHub repository main branch and remote-tree verification completed on 15 December 2026 (commit `2c088f9`, 34 files); final Qwen-VL handover to Toqa remains pending. Full team CNN/ensemble comparison and combined report are outside the scope of this individual documentation.

**Timeline basis:** This README integrates the Phase 0–4 baseline (14 December 2026) and the consolidated Phase 5 updates (15 December 2026), followed by the completed final-test and visual-analysis update on the same date. Historical plans and interim statuses are retained as historical records; only documented completion is marked complete. No separate dates are assumed for undated intermediate Phase 5 steps. The shared pipeline version remains 0.6.0; the documentation version is an editorial revision, not a new pipeline release.

## Table of contents

- [1. Project overview](#1-project-overview)
- [2. Responsibilities and experimental protocol](#2-responsibilities-and-experimental-protocol)
- [3. Repository structure](#3-repository-structure)
- [4. Phase 0 — Environment setup](#4-phase-0--environment-setup)
- [5. Phase 1 — Dataset inspection](#5-phase-1--dataset-inspection)
- [6. Phase 2 — Data quality and integrity audit](#6-phase-2--data-quality-and-integrity-audit)
- [7. Phase 3 — Shared data preparation](#7-phase-3--shared-data-preparation)
- [8. Shared data contract](#8-shared-data-contract)
- [9. Verification and reproducibility](#9-verification-and-reproducibility)
- [10. Team usage instructions](#10-team-usage-instructions)
- [11. Limitations and methodological decisions](#11-limitations-and-methodological-decisions)
- [12. Phase 4 — Shared data loader and preprocessing](#12-phase-4--shared-data-loader-and-preprocessing)
- [13. Phase 5 — Qwen-VL Zero-Shot Flower Classification](#13-phase-5--qwen-vl-zero-shot-flower-classification)
- [14. Upcoming phases](#14-upcoming-phases)
- [15. Progress and documentation log](#15-progress-and-documentation-log)
- [16. Final independent artifact verification and publication](#16-final-independent-artifact-verification-and-publication)

## 1. Project overview

The project develops a reproducible image classification system for 104 flower categories using the university-provided Petals to the Metal dataset. It compares a custom convolutional neural network (CNN), ImageNet-pretrained VGG, ResNet and GoogLeNet models, and a pretrained Qwen-VL vision-language model. It also evaluates whether an ensemble of the pretrained CNNs improves classification performance.

The shared data pipeline establishes one consistent source of truth for image paths, labels, training/validation/test membership and class ordering. This is essential for fair model comparison, reproducible experiments and class-probability alignment during ensemble evaluation.

This README documents Hana's implementation and the common data contract. It does not claim that other members' models have already been trained or evaluated.

## 2. Responsibilities and experimental protocol

| Member | Assigned responsibilities |
|---|---|
| Hana | Shared data inspection, preparation, loaders/transforms, team handover; Qwen-VL zero-shot experiments and evaluation |
| Sadek | Dataset visualization, class-distribution plots, custom CNN, CNN ensemble |
| Basmala | VGG transfer learning and evaluation |
| Zenab | ResNet transfer learning and evaluation |
| Toqa | GoogLeNet transfer learning and evaluation; final package coordination |

The project specification and team work plan require:

- A single 80/20 split of the supplied training data, with stratification where feasible, a fixed seed and saved indices. The original separate test set is reserved for final evaluation.
- Consistent 104-class identifiers across all models; architecture-appropriate image preprocessing; random augmentation only on the training split.
- A custom CNN trained from scratch, with and without augmentation. For each CNN architecture, compare at least two learning rates and one additional hyperparameter.
- ImageNet-pretrained VGG, ResNet and GoogLeNet, trained first with a frozen backbone and a new classification head, then with selected layers fine-tuned.
- CNN checkpoints saved after every training epoch and selected using validation performance only.
- Qwen-VL: compare a basic zero-shot prompt against a class-constrained prompt using validation data; select and freeze a prompt before final testing. The constrained prompt requests exactly one of the 104 allowed labels.
- Evaluate all five models and the CNN ensemble using accuracy, macro F1-score and inference time. Count invalid Qwen-VL outputs as incorrect and report their count/rate separately. Include confusion analysis, example predictions, CNN learning curves, resource requirements and limitations.
- Deliver notebooks, checkpoints or accessible links, the Qwen-VL checkpoint identifier, experiment logs, generated figures and a PDF technical report.

Reference documents: `DL_Final_Project_1(2).pdf` (university specification, pp. 1–3) and `Deep Learning Plan.pdf` (team plan, pp. 1–5).

## 3. Repository structure

Local experimental workspace layout (distinct from the published GitHub folder layout). Final test outputs were generated locally and subsequently independently reviewed on 15 December 2026 (Section 16). The existing shared pipeline was not duplicated in the published Qwen-VL folder (Sections 16.5 and 16.7):

```text
Flower_Classification/
├── README.md
├── requirements.txt               # Pinned direct dependencies; PyTorch installed separately
├── requirements_before_qwen.txt   # Local pre-install snapshot
├── requirements_after_qwen.txt    # Local post-install snapshot; existence confirmed
├── .venv/                         # Local Python environment; do not distribute
├── data/
│   ├── raw/                       # Original university dataset, unchanged
│   │   ├── Classes.txt
│   │   ├── train/                  # Numeric class directories 0–103
│   │   └── test/                   # Numeric class directories 0–103
│   └── processed/
│       └── audit/
│           ├── audited_manifest.csv
│           ├── class_inspection.csv
│           ├── class_distribution.csv
│           ├── dimension_distribution.csv
│           ├── invalid_images.csv
│           ├── file_duplicates.csv
│           ├── pixel_duplicates.csv
│           ├── duplicate_groups.csv
│           ├── label_conflicts.csv
│           ├── cross_split_duplicates.csv
│           └── inspection_summary.json
├── notebooks/
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_pipeline_verification.ipynb
│   ├── 04_qwen_vl_setup.ipynb
│   ├── 05_qwen_vl_validation.ipynb
│   └── 06_qwen_vl_test_evaluation.ipynb  # Executed locally; all nine code cells completed
├── shared/
│   ├── original_train_manifest.csv
│   ├── clean_train_pool.csv
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   ├── excluded_images.csv
│   ├── split_class_distribution.csv
│   ├── train_indices.npy
│   ├── val_indices.npy
│   ├── class_to_idx.json
│   ├── idx_to_class.json
│   ├── config.json
│   ├── dataset.py
│   ├── transforms.py
│   ├── dataloaders.py
│   └── README.md
├── results/
│   ├── validation/
│   ├── test/
│   ├── figures/
│   │   └── training_augmentation_example.png
│   ├── pipeline/
│   │   └── pipeline_verification.json
│   └── qwen_vl/
│       ├── setup/                  # Generated locally
│       │   ├── smoke_predictions.csv
│       │   ├── setup_report.json
│       │   └── provisional_prompts.json
│       ├── validation/             # Generated locally
│       │   ├── validation_protocol.json
│       │   ├── validation_progress.sqlite3
│       │   ├── basic_predictions.csv
│       │   ├── constrained_predictions.csv
│       │   ├── prompt_comparison.csv
│       │   ├── validation_metrics.json
│       │   └── selected_prompt.json
│       ├── test/                   # Generated locally; independently reviewed (Section 16)
│       │   ├── test_protocol.json
│       │   ├── test_progress.sqlite3
│       │   ├── test_predictions.csv
│       │   ├── test_metrics.json
│       │   ├── classification_report.csv
│       │   ├── confusion_matrix.csv
│       │   ├── confused_classes.csv
│       │   └── runtime_resources.json
│       └── figures/                # Six figures generated/displayed; file readability verified (Section 16)
│           ├── confusion_matrix.png
│           ├── most_confused_classes.png
│           ├── prompt_comparison.png
│           ├── inference_time.png
│           ├── correct_predictions.png
│           └── incorrect_predictions.png
└── reports/
    └── Hana_Final_Technical_Report.pdf  # Prepared individual report
```

The uploaded review copies of the notebooks have suffixes `(1)` and `(2)`; the canonical project filenames above are recommended. The loader modules, shared usage README and pipeline verification notebook are implemented and included in the handover package delivered to the team, together with requirements and verification evidence. The root-level `requirements.txt` contains the pinned direct dependencies for the shared data pipeline. PyTorch and torchvision are installed separately according to the target hardware and CUDA compatibility. A complete transitive dependency lock is not yet available. The Phase 4 plan was to add Qwen-VL notebooks only when implemented. Phase 5 implemented and locally executed notebooks 04–06. Notebook 06 first underwent implementation/mock checks and subsequently completed actual test inference and visual analysis on 15 December (see Section 13). At the original final-test documentation checkpoint, the individual exports had not been independently inspected. This review was subsequently completed on 15 December 2026 (Section 16.1). Do not commit `.venv/` or the full raw dataset to a public repository without checking distribution permissions.

## 4. Phase 0 — Environment setup

**Status: Completed and verified.**

### 4.1 Development environment

| Component | Recorded version / configuration |
|---|---|
| Operating system | Windows |
| Python | 3.11.3 |
| IDE | Visual Studio Code |
| Virtual environment | `.venv` |
| Jupyter kernel | `Python 3.11 (Flower DL)` (`flower_dl`) |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Pillow | 13.0.0 |
| Matplotlib | 3.11.2 |
| Seaborn | 0.13.2 |
| scikit-learn | 1.9.1 |
| Jupyter | 1.1.1 |
| IPykernel | 7.4.0 |
| tqdm | 4.70.1 |
| pip | 26.3.1 |
| GPU | NVIDIA GeForce RTX 2050, 4,096 MiB VRAM |
| NVIDIA driver | 610.78 |
| CUDA version displayed by `nvidia-smi` | 13.3 (driver-reported support, not proof of toolkit installation) |
| PyTorch (Phase 4) | 2.11.0+cu128 |
| torchvision (Phase 4) | 0.26.0+cu128 |
| PyTorch CUDA runtime (Phase 4) | 12.8 |
| GPU compute capability (Phase 4) | 8.6 |
| Transformers (Phase 5) | 4.57.3 |
| Accelerate (Phase 5) | 1.13.0 |
| bitsandbytes (Phase 5) | 0.49.2 |
| huggingface-hub (Phase 5) | 0.36.2 |

The original default Python was 3.9.0. The project environment was explicitly created with Python 3.11, without removing the existing installation. At the end of Phase 0, PyTorch, torchvision, Qwen-VL and GPU runtime compatibility had not yet been verified. Phase 4 subsequently verified the installed PyTorch/torchvision environment and basic CPU/CUDA execution (see Section 12). At the end of Phase 4, Qwen-VL compatibility and model-specific memory feasibility remained unverified. Phase 5 subsequently verified the selected 4-bit NF4 checkpoint and actual local inference (see Section 13, Steps 5.2–5.8).

### 4.2 Recreate the development environment (PowerShell)

For a fresh workspace on Windows with Python 3.11 installed:

```powershell
cd "$HOME\Downloads"
mkdir Flower_Classification
cd Flower_Classification
mkdir data, notebooks, shared, results, reports
mkdir data\raw, data\processed
mkdir results\validation, results\test, results\figures
py -0p
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install numpy==2.4.6 pandas==3.1.2 pillow==13.0.0 matplotlib==3.11.2 seaborn==0.13.2 scikit-learn==1.9.1 jupyter==1.1.1 ipykernel==7.4.0 tqdm==4.70.1
python -m ipykernel install --user --name flower_dl --display-name "Python 3.11 (Flower DL)"
python -m pip check
python -c "import numpy, pandas, PIL, matplotlib, seaborn, sklearn, tqdm; print('All libraries imported successfully')"
code .
```

If local policy blocks activation, the original session used `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` (current PowerShell process only). Select the `.venv` interpreter and the registered Jupyter kernel in VS Code.

Recorded terminal outputs:

```text
Python 3.11.3
No broken requirements found.
All libraries imported successfully
Installed kernelspec flower_dl
```

The versions above are the recorded direct dependencies, not a full transitive dependency lock. The PowerShell commands reproduce the original Phase 0 environment; use the root-level `requirements.txt` included with the delivered Phase 4 package for the additional loader dependencies and verify the recorded PyTorch/torchvision versions and CUDA execution. The final environment manifest was originally to be updated after the remaining model dependencies were installed and verified. Phase 5 confirms the Qwen-VL dependency versions above and a pre-install snapshot. The post-install snapshot was subsequently created locally and its existence confirmed on 15 December 2026; its contents were not separately supplied for review (see Step 5.2 and Section 16.4).

### 4.3 Dataset acquisition and placement

Source: [University dataset folder](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing) / [DL_Final_Project.zip](https://drive.google.com/file/d/1wJuUoXL7dED3iZ17fE16jiYhXnvTTmp1/view?usp=drivesdk).

The archive contains the provided training set, separate test set and class-name definitions. Extract it and copy the contents of its `Data` directory into `data/raw/`, without renaming files or class directories. For the original extraction location:

```powershell
Copy-Item "$HOME\Downloads\DL_Final_Project\Data\*" -Destination "$HOME\Downloads\Flower_Classification\data\raw" -Recurse
```

No physical image files were deleted, relabeled, resized or overwritten during the audit or split preparation.

## 5. Phase 1 — Dataset inspection

**Status: Completed.**  
**Notebook:** `notebooks/01_dataset_inspection.ipynb` (16 total cells, 14 executed code cells; no recorded errors).

### 5.1 Dataset structure and sample counts

| Property | Observed value |
|---|---:|
| Original training images | 12,753 |
| Original test images | 3,712 |
| Total images | 16,465 |
| Unique image IDs | 16,465 |
| Classes | 104 |
| Training class directories | 104 |
| Test class directories | 104 |
| Missing or unexpected class IDs | 0 |
| Image format | PNG |
| Original image dimensions | 192 × 192 pixels (all images) |
| Color mode | RGB (all images) |
| Empty training/test classes | 0 / 0 |

Training and test directory names are identical sets of numeric class identifiers from 0 to 103. The original dataset is already labeled by folder membership.

### 5.2 Class label extraction and normalization

The `CLASSES` list in `Classes.txt` was parsed using `ast.parse` and `ast.literal_eval`, rather than executing the file. The original list order defines the numeric identifiers. All 104 labels were non-empty and unique after trimming surrounding whitespace with `str.strip()`.

| Class ID | Original label (quoted to show spaces) | Canonical label |
|---:|---|---|
| 87 | `"cyclamen "` | `cyclamen` |
| 90 | `"hippeastrum "` | `hippeastrum` |

No other label changes were applied. The original `Classes.txt` was preserved. Examples of canonical mapping: 0 = pink primrose, 5 = tiger lily, 53 = sunflower, 67 = iris, 103 = wild rose.

**Important:** numeric folder names sorted as strings produce `0, 1, 10, 100, ...`, not numeric order. Default torchvision `ImageFolder` class indexing can therefore disagree with the original class IDs. Every model must use the shared CSV labels and mapping rather than independently infer labels or sort class names alphabetically.

### 5.3 Original manifest creation

The inspection notebook iterates over class directories in numeric order and image paths in sorted order. Every record receives a stable `image_id` equal to its path relative to `data/raw`, such as `train/0/01d73c99c732ea313428ab.png`. Relative paths use forward slashes and avoid machine-specific absolute paths.

The initial manifest records `image_id`, `relative_path`, `filename`, `class_id`, `class_name`, `source_split` (`original_train` or `original_test`) and `extension`. The integrity audit extends this manifest with image properties and hashes.

## 6. Phase 2 — Data quality and integrity audit

**Status: Completed.**  
**Notebook:** `01_dataset_inspection.ipynb`, cells 9–16.  
**Output directory:** `data/processed/audit/`.

### 6.1 Image verification methodology

Each image was inspected without changing the raw dataset:

1. Read the original file bytes and compute SHA-256 (`file_hash`).
2. Check image structure with Pillow `Image.verify()`.
3. Reopen the image and force complete decoding with `Image.load()`.
4. Record format, color mode and file size; apply EXIF orientation correction and convert to RGB in memory.
5. Record oriented width and height. Compute SHA-256 over a dimension/mode prefix (`width x height|RGB|`, without spaces around `x`) and the decoded RGB pixel bytes (`pixel_hash`).
6. Record validity and any exception in the audited manifest.

`file_hash` detects byte-identical files; `pixel_hash` detects identical decoded RGB images with matching dimensions, even if file metadata differs. Neither method guarantees detection of resized, cropped, visually similar or otherwise transformed near-duplicates.

### 6.2 Audit findings

| Quality check | Observed result |
|---|---:|
| Valid images | 16,465 (100%) |
| Corrupted or unreadable images | 0 |
| Empty class folders | 0 |
| Images involved in file-hash duplicate groups | 30 |
| Images involved in pixel-hash duplicate groups | 30 |
| Exact pixel duplicate groups | 15 |
| Conflicting-label duplicate groups | 0 |
| Within-original-training duplicate groups | 11 |
| Original train–test duplicate groups | 3 |
| Within-original-test duplicate groups | 1 |
| Unique training image dimensions | 1 |

Every duplicate group contained two images. The three cross-split groups affected class IDs 5 (tiger lily), 53 (sunflower) and 68 (windflower). The single within-test group belongs to class 69 (tree poppy).

### 6.3 Class distribution and imbalance

The original training distribution is highly imbalanced:

| Statistic | Value |
|---|---:|
| Minimum images per class | 18 |
| Maximum images per class | 782 |
| Mean | 122.62 |
| Median | 88 |
| Sample standard deviation | 148.21 |
| Maximum/minimum ratio | 43.44:1 |

| Largest training classes | Count | Smallest training classes | Count |
|---|---:|---|---:|
| Iris | 782 | Moon orchid | 18 |
| Wild rose | 743 | Alpine sea holly | 18 |
| Wild geranium | 703 | Bolero deep blue | 18 |
| Common dandelion | 563 | Fire lily | 19 |
| Sunflower | 460 | Red ginger | 19 |

Stratification is used to retain approximate class proportions, not to balance classes. No oversampling, undersampling, class weighting or synthetic augmentation was performed during preparation. The imbalance motivates reporting macro F1 alongside accuracy. Training-only imbalance treatments may be evaluated as separate model experiments, without altering the frozen split.

Dataset image grids and class distribution plots are assigned to Sadek; numerical inspection tables are available to support that work.

### 6.4 Audit artifacts

| File | Contents |
|---|---|
| `audited_manifest.csv` | 16,465 rows; original identity/label/path metadata, dimensions, mode, format, size, file and pixel hashes, validity, errors |
| `class_inspection.csv` | 104 rows; original/canonical class names and whitespace-correction flag |
| `class_distribution.csv` | Original train, test and total counts for each of 104 classes |
| `dimension_distribution.csv` | Training dimension frequencies; one row: 192 × 192, 12,753 images |
| `invalid_images.csv` | Invalid-image records; header only (zero rows) |
| `file_duplicates.csv` | 30 records involved in exact file-hash duplicates |
| `pixel_duplicates.csv` | 30 records involved in exact decoded-pixel duplicates |
| `duplicate_groups.csv` | 15 groups with hash, image count, unique-label count and unique-split count |
| `label_conflicts.csv` | Conflicting-label groups; header only (zero rows) |
| `cross_split_duplicates.csv` | Three groups shared by the original training and test sets |
| `inspection_summary.json` | Machine-readable audit counts and summary statistics |

## 7. Phase 3 — Shared data preparation

**Status: Completed and independently checked against the exported records.**  
**Notebook:** `notebooks/02_data_preparation.ipynb` (14 cells, 7 executed code cells; no recorded errors).  
**Output directory:** `shared/`.

### 7.1 Duplicate-handling policy

To reduce exact duplicate leakage while retaining the provided test set:

1. Sort original training records by `class_id` and `relative_path`; assign zero-based `original_train_index` values.
2. Collect the original test pixel hashes. Exclude all training records whose pixel hash occurs in the test set (three records).
3. Among the remaining training records, keep the first canonical record per pixel hash and exclude later copies (11 records).
4. Preserve the complete original test manifest, including its one internal duplicate pair.
5. Record all exclusions in `excluded_images.csv`; do not delete raw images.

| Exclusion reason | Count |
|---|---:|
| `exact_train_test_overlap` | 3 |
| `exact_duplicate_within_training` | 11 |
| Total | 14 |

Excluded training paths for the cross-split groups:

```text
train/5/8ed9939cd8870da3471d68.png
train/53/c49647f49482adc55a65e1.png
train/68/ba48cc160f855958431e76.png
```

The preserved test pair consists of `test/69/71fec8271708a526fbefd6.png` and `test/69/fa3937546e5052eb186fa5.png`. Keeping both preserves the university-defined test set, but gives that exact image two observations in final metrics. This is a documented evaluation limitation.

The exclusion policy is an implementation decision to address the observed duplicates, not an additional explicit university requirement. It uses test hashes only for integrity checking and training-side exclusions; no test performance or prediction results were used.

### 7.2 Reproducible stratified splitting

The clean training pool contains 12,739 records (12,753 − 14). The split uses scikit-learn `train_test_split` with seed 42, a validation fraction of 0.20 and class IDs as the stratification target:

```python
pool_positions = np.arange(len(clean_pool))
train_positions, val_positions = train_test_split(
    pool_positions,
    test_size=0.20,
    random_state=42,
    stratify=clean_pool["class_id"],
)
train_df = clean_pool.iloc[np.sort(train_positions)].copy().reset_index(drop=True)
val_df = clean_pool.iloc[np.sort(val_positions)].copy().reset_index(drop=True)
train_indices = train_df["original_train_index"].to_numpy(dtype=np.int64)
val_indices = val_df["original_train_index"].to_numpy(dtype=np.int64)
```

The index arrays refer to zero-based **row positions in `original_train_manifest.csv`**, not positions in the clean pool or individual class folders. The saved split CSVs are the authoritative membership and order for all downstream models.

### 7.3 Final sample counts

| Stage | Images | Classes |
|---|---:|---:|
| Original training | 12,753 | 104 |
| Excluded training copies | 14 | — |
| Clean training pool | 12,739 | 104 |
| Final training | 10,191 | 104 |
| Final validation | 2,548 | 104 |
| Original test (preserved) | 3,712 | 104 |
| Total included | 16,451 | 104 |

Training accounts for 79.9984% of the clean training pool and validation for 20.0016%. Minor rounding deviations are expected with integer image counts. The per-class validation fraction ranges from 16.67% to 22.22%; all classes are represented in every split.

| Metric | Train | Validation | Test |
|---|---:|---:|---:|
| Minimum class count | 14 | 3 | 5 |
| Maximum class count | 625 | 156 | 228 |
| Mean class count | 97.99 | 24.50 | 35.69 |
| Median class count | 70.5 | 17.5 | 25.5 |
| Missing classes | 0 | 0 | 0 |

Examples of the final per-class distribution:

| Class ID / name | Original train | Excluded | Train | Val | Test |
|---|---:|---:|---:|---:|---:|
| 67 / Iris | 782 | 1 | 625 | 156 | 228 |
| 103 / Wild rose | 743 | 0 | 594 | 149 | 216 |
| 4 / Wild geranium | 703 | 0 | 562 | 141 | 205 |
| 49 / Common dandelion | 563 | 0 | 450 | 113 | 164 |
| 53 / Sunflower | 460 | 2 | 366 | 92 | 134 |
| 6 / Moon orchid | 18 | 0 | 14 | 4 | 5 |
| 34 / Alpine sea holly | 18 | 0 | 15 | 3 | 5 |
| 44 / Bolero deep blue | 18 | 0 | 15 | 3 | 5 |

See `shared/split_class_distribution.csv` for all 104 classes.

## 8. Shared data contract

### 8.1 Artifacts

| File | Records / entries | Purpose |
|---|---:|---|
| `original_train_manifest.csv` | 12,753 | Canonical original training reference for saved indices |
| `clean_train_pool.csv` | 12,739 | Training pool after exclusions, before splitting |
| `train.csv` | 10,191 | Authoritative training membership and labels |
| `val.csv` | 2,548 | Authoritative validation membership and labels |
| `test.csv` | 3,712 | Original test membership and labels |
| `excluded_images.csv` | 14 | Training-side exclusions, original indices and reasons |
| `split_class_distribution.csv` | 104 | Counts and validation fractions per class |
| `train_indices.npy` | 10,191 | Original training row indices (`int64`) |
| `val_indices.npy` | 2,548 | Original validation row indices (`int64`) |
| `class_to_idx.json` | 104 | Canonical name → numeric ID |
| `idx_to_class.json` | 104 | Numeric ID (JSON string key) → canonical name |
| `config.json` | 1 object | Dataset parameters, counts, versions, exclusion policy and integrity hashes |

### 8.2 Manifest schema

| Field | Meaning |
|---|---|
| `original_train_index` | Zero-based original training-manifest row position (training/validation records; absent from test) |
| `image_id` | Stable unique record ID, equal to `relative_path` |
| `relative_path` | Path relative to `data/raw/`; begins with original source folder `train/` or `test/` |
| `class_id` | Integer original class ID in range 0–103 |
| `class_name` | Canonical flower name, as defined by the saved mapping |
| `pixel_hash` | SHA-256 of oriented RGB image dimensions/mode and pixels |
| `split` | Final membership: `train`, `val` or `test` (present in final split CSVs) |
| `exclusion_reason` | Reason a training image was excluded (exclusions file only) |

A validation record still points into the original `train/` directory. Its final membership is `val`; the directory name does not determine final split membership. There is no physically copied validation directory.

`split_class_distribution.csv` additionally contains `class_id`, `class_name`, `original_train_count`, `excluded_count`, `train_count`, `val_count`, `test_count` and `val_fraction`.

### 8.3 Class-probability and prediction ordering

Every CNN must produce 104 output scores in the original ID order 0–103. For example, probability column 53 represents sunflower. During ensemble integration, align predictions by `image_id` and confirm identical class order before averaging probabilities. Evaluation should retain manifest row order or explicitly join by image ID.

The Qwen-VL pipeline was planned to use the same allowed canonical class names and saved IDs, with a model-specific image processor rather than CNN tensor normalization. This was implemented and verified during Phase 5 setup and validation, and used unchanged for final testing (see Section 13).

## 9. Verification and reproducibility

### 9.1 Completed checks

| Verification | Result |
|---|---|
| All classes present in train, validation and test | 104 each |
| Image IDs unique within each split | Passed |
| Cross-split image ID overlap (all three pairs) | 0 |
| Cross-split pixel-hash overlap (all three pairs) | 0 |
| Duplicate pixel hashes within final train / validation | 0 / 0 |
| Internal test duplicate groups retained | 1 |
| Excluded training records absent from clean/train/val sets | Passed |
| Union of final train and val records equals clean pool | Passed |
| Saved indices resolve to corresponding original manifest records | Passed |
| Class mapping is bijective and agrees with CSV labels and folder IDs | Passed |
| Per-class counts match exported distribution table | Passed |
| Original test paths, labels and hashes preserved in exported test manifest | Passed |
| Repeating stratified split with seed 42 reproduces both saved index arrays | Passed in independent metadata check |
| Saved artifact fingerprints | 8/8 SHA-256 matches (seven split/mapping/index files plus audited manifest) |
| Original file paths exist | Passed in Hana's executed notebook |

Verification of the exported metadata was performed independently of the notebook output. The raw image files were not supplied for that independent review, so raw file existence and full image decoding are evidenced by the locally executed notebook and audit records, not by a second raw-image scan.

### 9.2 Verify artifact fingerprints before use

`config.json` records the SHA-256 fingerprints of `train.csv`, `val.csv`, `test.csv`, both mapping JSON files and both index arrays, plus `audit_sha256` for the audited manifest. These fingerprints detect unintended byte changes; they do not cover all auxiliary CSV files or raw images individually at load time.

Run this check from the project root (or set `root` explicitly):

```python
from pathlib import Path
import hashlib
import json

root = Path.cwd()
shared = root / "shared"
config = json.loads((shared / "config.json").read_text(encoding="utf-8"))
for filename, expected in config["split_sha256"].items():
    actual = hashlib.sha256((shared / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Integrity mismatch: {filename}")
print("All seven shared artifact hashes match.")

# Optional audit check when the audit directory is available:
audit_file = root / "data" / "processed" / "audit" / "audited_manifest.csv"
if audit_file.is_file():
    if hashlib.sha256(audit_file.read_bytes()).hexdigest() != config["audit_sha256"]:
        raise ValueError("Audit manifest integrity mismatch")
    print("Audit manifest hash matches.")
```

The preparation notebook refuses to overwrite an existing final split CSV if its ordered image IDs differ from the newly generated split. That guard protects membership/order, not every metadata field; the exported fingerprint checks provide an additional safeguard. Do not overwrite the shared files or regenerate split membership on another machine without coordinated review.

## 10. Team usage instructions

### 10.1 Use the existing shared split

1. Obtain the same original university dataset and preserve its relative folder structure under `data/raw/`.
2. Copy the complete `shared/` data-contract directory from Hana's frozen version. Keep all filenames unchanged.
3. Verify the saved fingerprints and expected counts. Use the exported `train.csv`, `val.csv` and `test.csv`, not a new random split or direct folder scan.
4. Do not use `ImageFolder` defaults to assign class indices or train on the original full training folder. Doing so can include excluded images and validation samples.
5. The shared loader is implemented and locally verified; use it with the relevant model's transforms after verifying the member-side installation of the delivered team package. Follow `shared/README.md` and Section 12. The following original example remains a metadata/path reading demonstration, not the final training loader.

```python
from pathlib import Path
import json
import pandas as pd
from PIL import Image, ImageOps

root = Path.cwd()  # Run from Flower_Classification, or set your own root.
raw = root / "data" / "raw"
shared = root / "shared"
train_df = pd.read_csv(shared / "train.csv")
val_df = pd.read_csv(shared / "val.csv")
idx_to_class = json.loads((shared / "idx_to_class.json").read_text(encoding="utf-8"))
assert len(train_df) == 10191 and len(val_df) == 2548
row = train_df.iloc[0]
label = int(row["class_id"])
with Image.open(raw / row["relative_path"]) as image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    print(rgb.size, label, idx_to_class[str(label)])
```

Keep the test split reserved for final evaluation. Any model or prompt changes must be selected using training/validation data only.

### 10.2 Quick start — shared CNN DataLoaders

Run the following from the project root (or set `ROOT` explicitly when working from a notebook directory). The example uses the implemented shared modules rather than scanning raw class folders or creating a new split.

```python
from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
assert (ROOT / "shared" / "config.json").is_file()
assert (ROOT / "data" / "raw" / "train").is_dir()
sys.path.insert(0, str(ROOT / "shared"))

from dataset import verify_contract
from dataloaders import make_loader, seed_everything

verify_contract(ROOT / "shared")
seed_everything(42)

# ImageNet-pretrained CNNs: VGG, ResNet and GoogLeNet.
train_loader = make_loader(
    ROOT, "train", batch_size=16, augment=True,
    normalization="imagenet", seed=42, num_workers=0,
    return_image_id=True,
)
val_loader = make_loader(
    ROOT, "val", batch_size=16, augment=False,
    normalization="imagenet", seed=42, num_workers=0,
    return_image_id=True,
)

images, labels, image_ids = next(iter(train_loader))
print(images.shape)
print(labels.dtype)
print(len(image_ids))
```

Expected first-batch output for the documented configuration:

```text
torch.Size([16, 3, 224, 224])
torch.int64
16
```

For the custom CNN, use `normalization="none"` consistently across training, validation and final test. Compare `augment=False` and `augment=True` on the training split only, resetting the seed and recreating loaders for each independent run. Batch size 16 is a verified loading configuration, not a guaranteed model training capacity; adjust it to the available memory.

For Qwen-VL, use `FlowerDataset(ROOT, "val", transform=None, return_image_id=True)` (import `FlowerDataset` from `dataset`) and apply the selected model's own image processor. Do not apply CNN normalization to Qwen-VL inputs.

Do not run test inference until the final checkpoint or prompt and evaluation settings have been frozen. For ensemble integration, preserve the original 104-class output order and align predictions by `image_id`.

### 10.3 Regenerate data preparation for audit purposes

The normal team workflow is to consume the existing split, not rerun the split notebook. If regeneration is necessary in a separate workspace:

- Open the original `01_dataset_inspection.ipynb` and run all cells with the correct kernel. Its project path was configured for `~/Downloads/Flower_Classification`; adjust that path when using a different workspace.
- Confirm the expected audit summary and the duplicate-handling assumptions before running `02_data_preparation.ipynb`. The latter locates the project root by searching the working directory and its parents for the audited manifest.
- Run the second notebook and compare all split IDs, indices, mapping and hashes against the frozen version. A change to the dataset or dependency versions may alter results; never silently replace the shared split.

## 11. Limitations and methodological decisions

- **Exact duplicate detection only:** zero cross-split pixel-hash overlap does not establish absence of near-duplicates or all forms of leakage. No perceptual hash or image-embedding similarity audit was implemented.
- **Preserved test duplicate:** the original test set retains a pair of identical images from class 69. All 3,712 test rows were retained for the official evaluation and included in the completed Qwen-VL final test.
- **Class imbalance:** the 43.44:1 original training imbalance remains substantial; small-class validation estimates may be unstable. Macro F1 and per-class confusion analysis are important.
- **Label quality:** numeric IDs and label consistency were validated; botanical correctness of every supplied label was not manually verified.
- **Preprocessing:** during the audit, images were decoded and normalized to RGB in memory for audit only. Phase 4 subsequently implemented and locally smoke-tested model-ready tensor resizing, scaling, normalization and training-only random augmentation. These are baseline settings, not validation-optimized or exhaustive checks; architecture owners must document deviations from weight-specific inference recipes. Images are never rewritten on disk.
- **Reproducibility scope:** the saved manifests and indices are authoritative; a fixed seed alone does not guarantee identical future results across library versions or hardware. Full model-level reproducibility is pending.
- **Resource constraints:** the local RTX 2050 has 4 GB VRAM. At the end of Phase 4, Qwen-VL checkpoint size, quantization, device placement and runtime feasibility still had to be tested before choosing the final model setup. Phase 5 verified the selected checkpoint locally using 4-bit NF4, double quantization, FP16 compute and GPU-only placement; full validation and final test completed. Resource measurements and limitations are recorded in Section 13. Final-test resource measurements were recorded in `runtime_resources.json`; exact peak memory values were subsequently independently inspected and are reported in Section 16.2.
- **Model results and evaluation scope:** as of Phase 4 (14 December), accuracy, macro F1, inference time, Qwen invalid-output rate and ensemble performance were pending actual experiments. Phase 5 now records preliminary training-only smoke results, measured full Qwen-VL validation results and final held-out test results (15 December). Final Qwen-VL accuracy, macro F1, inference time and invalid-output rate are documented in Step 5.9; complete cross-model/ensemble evaluation remains pending in this README. No estimated or fabricated model scores are reported.

## 12. Phase 4 — Shared data loader and preprocessing

**Status:** Implemented and locally smoke-tested successfully on Hana's RTX 2050. The shared folder has been delivered to the team; member-side installation and execution verification remain pending confirmation.

**Date:** 2026-12-14

### Step 4.1 — PyTorch runtime verification

Python 3.11.3, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 were used on Windows. PyTorch reported CUDA 12.8, an NVIDIA GeForce RTX 2050 with 4.0 GiB VRAM and compute capability 8.6. `pip check` reported no broken requirements. CPU and CUDA matrix multiplication both matched the reference tensor `[[19, 22], [43, 50]]`. CUDA batch transfer was subsequently verified. These observed matrix multiplication outputs are recorded in `03_pipeline_verification.ipynb`, cells 2–3; the GPU result resided on `cuda:0`. This confirms basic CUDA execution, not that every model fits in 4 GiB.

#### Reproduce the verified PyTorch environment

From the project root with the Python 3.11 virtual environment activated:

```powershell
python -m pip install -r requirements.txt
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip check
```

The pinned PyTorch and torchvision commands target the CUDA 12.8 configuration verified on Hana's Windows RTX 2050 environment. Other team members may need different compatible builds depending on their hardware, operating system and NVIDIA driver. After installation, run the CPU/CUDA execution checks in cells 2–3 of `notebooks/03_pipeline_verification.ipynb` (adjust the project path for local setup where necessary). The direct dependency pins do not constitute a complete transitive dependency lock.

### Step 4.2 — Manifest-based dataset loader

`shared/dataset.py` implements `FlowerDataset` and `verify_contract`. It preserves frozen CSV row order, numeric IDs 0–103, relative paths and optional image IDs. Images are loaded as RGB PIL images with EXIF orientation handling; transformations are optional. All seven frozen artifact fingerprints matched. Dataset initialization returned 10,191 training, 2,548 validation and 3,712 test records with 104 classes each. Six selected train/validation images decoded correctly as 192 × 192 RGB and all 16,451 paths existed. No cross-split image-ID or recorded pixel-hash intersections were detected. The test split was not decoded during Phase 4. These checks were recorded in notebook cells 4–9. Pixel hashes are reused from the earlier audit rather than recalculated; the original dataset and frozen splits remain unchanged.

### Steps 4.3–4.4 — Preprocessing and augmentation

`shared/transforms.py` exposes `build_transform`. The default CNN input size is 224 × 224 (bilinear interpolation, antialiasing enabled). `ToTensor` converts RGB images to float32 CHW tensors scaled to [0, 1]. The selected sample produced shape `(3, 224, 224)`, scaled range [0, 1] and ImageNet-normalized range approximately [-2.1179, 2.6400]. Channel means are (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Custom CNN baseline uses scaling without ImageNet normalization; pretrained CNNs use ImageNet normalization. Qwen-VL uses its own processor. The documented callable is `build_transform(split, augment=False, normalization='imagenet', image_size=224)`; the custom CNN can use `normalization='none'`. VGG, ResNet and GoogLeNet use ImageNet normalization. This shared baseline is not an exact reproduction of every weight-specific inference recipe; architecture owners must document any necessary deviations.

Optional training-only augmentation applies horizontal flipping (p=0.5), rotation (±15°, bilinear interpolation, zero fill), brightness, contrast and saturation jitter (±10% each), with hue and vertical flips disabled. Validation and test augmentation requests raise `ValueError`. The same seed reproduced identical augmented tensors, and different seeds produced variation on the selected sample. Validation and test transforms were equal and deterministic when applied to a training image. The gaura example with seeds 42–45 was saved to `results/figures/training_augmentation_example.png`. These are baseline settings, not empirically optimized or validation-selected augmentation parameters. Images are transformed in memory, never rewritten on disk.

### Step 4.5 — Shared batch loaders

`shared/dataloaders.py` implements `make_loader`, `seed_everything` and `seed_worker`. The smoke test uses batch size 16, zero workers, seed 42, shuffle only for training, `drop_last=False`, and stable image IDs. Evaluation loaders preserve manifest order. All loaders use a seeded generator, optional image IDs, and configurable batch size, normalization and worker count. Worker count defaults to zero for Windows notebook compatibility. Batch size 16 is an initial smoke-test setting, not a proven training setting for all models. Global RNG seeding and worker seeding support repeatability; exact reproducibility across devices, library versions or training operations is not guaranteed.

| Split | Images | Batches | Final batch | Shuffle |
|---|---:|---:|---:|---|
| Train | 10,191 | 637 | 15 | Yes |
| Validation | 2,548 | 160 | 4 | No |
| Test | 3,712 | 232 | 16 | No |

Train, validation, custom CNN without augmentation, and custom CNN with augmentation all returned verified `(16, 3, 224, 224)` float32 tensors, int64 labels and 16 unique image IDs per sampled batch. Labels matched the CSV metadata. Recreated training loaders produced identical initial shuffled ID order with the same seed. A validation batch transferred successfully to `cuda:0`.

### Step 4.6 — Verification evidence

**Earlier independent implementation checks (before local original-image verification):** CPU tests using the actual uploaded manifests and synthetic RGB images passed artifact checks, shape/scaling/normalization, augmentation restrictions, seeded augmentation, sampler selection and small-batch loading. The original image files and CUDA device were unavailable in that independent test environment. At that interim stage, Steps 4.3–4.5 were implemented but pending local verification, and notebook cells 10–18 were required to verify original-image transformations and actual batch transfer before handover. The two expected artifacts were `results/figures/training_augmentation_example.png` and `results/pipeline/pipeline_verification.json`.

**Subsequent local verification (final Phase 4 update):** The earlier pending status was superseded by successful local smoke testing; both expected artifacts are now documented as generated. The earlier independent CPU checks and subsequent local checks are distinct evidence, not two independent original-image or CUDA audits.

Executed notebook: `notebooks/03_pipeline_verification.ipynb` (18 cells; 15 executed code cells, no recorded errors). Eight checks in `results/pipeline/pipeline_verification.json` are marked passed: scaling/normalization, evaluation determinism, augmentation guards, seeded augmentation, loader configuration, train/validation batches, seeded initial batch order, and device transfer. The test loader configuration was inspected without decoding test images. The package contains the saved notebook output and an extracted copy of its JSON and augmentation figure.

**Limitations:** These are smoke tests, not exhaustive checks of every transformed sample, model training capacity, complete epoch reproducibility or near-duplicate leakage. A fixed seed does not guarantee deterministic training across devices. Rotation introduces zero-filled corners; augmentation usefulness must be assessed on validation. At the Phase 4 checkpoint, the original 3,712 test images remained reserved for final evaluation; the later frozen Qwen-VL test used all of them.

### Step 4.7 — Team handover and delivery

**Status:** Delivered to the team (confirmed by Hana on 14 December 2026). Member-side setup and verification are pending confirmation.

**Handover version:** Shared Data Pipeline v0.6.0.

A portable package contains the unchanged shared manifests, class mappings, indices, configuration, loader modules, requirements, executed notebooks, audit tables, verification evidence and `shared/README.md`. Raw images are not included; members must use the original dataset under `data/raw`. All seven frozen artifact fingerprints were checked again during packaging. The team must use the saved split rather than rerun the splitting notebook or scan class folders directly. Each member should verify their installation, fingerprints and image paths. Hana confirmed that the shared project folder was delivered to the team on 14 December 2026. This completes the delivery step. Successful installation, execution and verification on each teammate's machine have not yet been confirmed; these are separate follow-up checks and are not claimed as completed.

**Next (as recorded at Phase 4 handover on 14 December):** Proceed with Qwen-VL checkpoint and resource feasibility selection while team members verify their local setups. No model scores had been generated at that point. Phase 5 subsequently completed selection, feasibility and validation (Section 13); member-side verification is still unconfirmed. Do not regenerate the frozen splits or use test images to choose settings.

### 12.1 Original Phase 4 acceptance plan (historical reference)

The following requirements were documented before implementation. The observed results above supersede the original proposed/pending implementation status; package delivery is complete; member-side verification remains outstanding.

- Install compatible PyTorch/torchvision builds and verify CPU/GPU execution.
- Implement `shared/dataset.py`, `shared/transforms.py` and `shared/dataloaders.py` (proposed filenames).
- Use saved manifests, explicit class IDs and RGB decoding; verify integrity and enforce the training/evaluation augmentation boundary.
- Proposed common CNN size: 224 × 224; proposed pretrained normalization: ImageNet mean `[0.485, 0.456, 0.406]`, standard deviation `[0.229, 0.224, 0.225]`. Confirm architecture-specific requirements before freezing transforms. Provide optional training augmentation and configurable custom CNN normalization.
- Verify tensor shapes, dtypes, label ranges, deterministic validation/test transforms, training augmentation behavior, batch handling and split membership in `03_pipeline_verification.ipynb`.
- Document exact dependencies, settings, examples and limitations; deliver the shared data package and usage note to the team.

## 13. Phase 5 — Qwen-VL Zero-Shot Flower Classification

**Author:** Hana

**Start date:** 2026-12-15

**Current status (latest supplied update: 2026-12-15):** Steps 5.1–5.10 completed locally. Step 5.11 independent artifact verification and individual technical report completed; the post-install dependency snapshot was created locally. GitHub publication and remote-tree verification are complete; Qwen-VL handover to Toqa remains pending. See Section 16 for the latest evidence. Earlier pending statuses below are historical checkpoints.

### Phase 5 timeline and status

The following sequence preserves the order of the three Phase 5 updates consolidated in the supplied Phase 5 merged document. The final-test update follows those three earlier updates. The phase start, completed validation and completed final test have explicit dates; no separate dates or clock times are assumed for intermediate steps.

| Sequence | Milestone | Latest documented status |
|---|---|---|
| 1 | Step 5.1 — Model candidate selection (phase start: 2026-12-15) | Selected; runtime feasibility subsequently verified |
| 2 | Step 5.2 — Environment setup and verification | Completed; post-install snapshot subsequently created locally (Section 16.4) |
| 3 | Step 5.3 — Checkpoint loading and resource feasibility | Completed on local RTX 2050 |
| 4 | Steps 5.4–5.6 — Preliminary prompts, parsing and training-only smoke benchmark | Completed; preliminary results only |
| 5 | Steps 5.7–5.8 — Validation notebook implementation and mocked checks | Completed before actual validation |
| 6 | Steps 5.7–5.8 — Full paired validation and prompt selection (2026-12-15) | Completed; `class_constrained` frozen |
| 7 | Steps 5.9–5.10 — Final test notebook implementation and mocked checks | Implemented; real test inference and analysis pending at this historical checkpoint |
| 8 | Step 5.9 — Full held-out test execution (2026-12-15) | Completed locally; 3,712 predictions |
| 9 | Step 5.10 — Confusion analysis and visual evidence | Completed; six figures generated and displayed |
| 10 | Step 5.11 — Final documentation and Qwen-VL handover | Core experiments, independent artifact review and individual technical report complete; GitHub publication and remote-tree verification complete; delivery to Toqa pending (Section 16) |

Historical plans, estimates and verification states are retained below in their original sequence and distinguished from the latest measured outcomes.

### Step 5.1 — Model Candidate Selection


**Status:** Candidate selected; runtime feasibility subsequently verified in Step 5.3.

**Initial status:** Candidate selected; runtime verification pending.

**Selected model:** Qwen/Qwen3-VL-2B-Instruct

**Objective:** Perform zero-shot flower classification
across the 104 canonical dataset classes.

**Selection rationale:**
- Pretrained multimodal vision-language architecture.
- Supports image inputs and instruction-based generation.
- Relatively small parameter count.
- Suitable candidate for memory-constrained inference.
- No model training or fine-tuning required.

**Proposed configuration:**
- Quantization: 4-bit NF4.
- Compute precision: FP16.
- Target GPU: NVIDIA GeForce RTX 2050.
- Available VRAM: 4 GB.

**Model source:**
https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct

**Limitations at the time of candidate selection:**
Model accuracy, inference latency and local memory
feasibility have not yet been established.

### Step 5.2 — Environment Setup


**Initial status:** Pending local execution and verification (subsequently completed; see final environment verification below).

**Required additional dependencies:**
- transformers==4.57.3
- accelerate==1.13.0
- bitsandbytes==0.49.2

**Environment preservation:**
The existing Python 3.11.3 virtual environment is reused.
A dependency snapshot is saved before installing
the Qwen-VL packages.

**Verification criteria:**
- Successful dependency installation.
- No broken package requirements.
- Successful Qwen3-VL class imports.
- CUDA availability.
- Successful 4-bit NF4 CUDA operation.

**Next step identified at this stage (subsequently completed in Steps 5.3–5.6):**
Load the pretrained checkpoint and verify actual
image-to-text inference, GPU memory consumption
and inference latency using training samples only.

#### Final environment verification

**Status:** Completed (dependency installation, imports and NF4 CUDA execution).

The existing Python 3.11.3 environment was retained. PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Transformers 4.57.3, Accelerate 1.13.0, bitsandbytes 0.49.2 and huggingface-hub 0.36.2 were confirmed. `pip check` reported no broken requirements. The NF4 `Linear4bit` CUDA test returned a finite tensor with shape `[1, 64]` on `cuda:0`. Missing Triton FLOP-counting support and `_check_is_size` future-deprecation warnings did not prevent the test. The pre-install dependency snapshot was created; the post-install snapshot was subsequently created locally as `requirements_after_qwen.txt` and its existence confirmed on 15 December 2026. Its contents were not separately supplied for review (Section 16.4).

### Step 5.3 — Checkpoint loading and resource feasibility

**Status:** Completed on the local RTX 2050.

**Evidence:** `notebooks/04_qwen_vl_setup.ipynb` (10 cells, 6 executed code cells; no recorded errors).

- Model ID: `Qwen/Qwen3-VL-2B-Instruct`
- Revision: `89644892e4d85e24eaac8bacfd4f463576704203`
- Quantization: 4-bit NF4, double quantization, FP16 compute
- Attention: SDPA; GPU-only device map `{'': 0}`
- Batch size: 1; greedy decoding (`do_sample=False`); maximum new tokens: 24; KV cache enabled
- Model weight download: approximately 4.26 GB
- Model and processor loading including first download: 2,415.074 seconds (40.25 minutes)
- Initial free/total VRAM: 3.23/4.00 GiB
- Allocated VRAM after loading: 1.471 GiB
- Peak load allocated VRAM: 1.524 GiB
- Peak inference allocated VRAM: 1.619 GiB
- Peak inference reserved VRAM: 1.711 GiB

All seven shared artifact fingerprints were verified and the 104 canonical labels were loaded. The model-specific processor received original RGB images without CNN preprocessing. Cache symlink and optional `hf_xet` warnings were non-blocking. Greedy generation ignored sampling-only flags. PyTorch allocation/reservation statistics are not total system GPU consumption.

### Steps 5.4–5.6 — Preliminary prompts, label parsing and training-only smoke benchmark

**Status:** Smoke test completed. At this stage, validation comparison was pending; it was subsequently completed in Steps 5.7–5.8.

The basic prompt requests a single flower name without explanation. The class-constrained prompt additionally lists all 104 canonical labels in original ID order and requests exactly one of them. Both use the same model and generation configuration. The parser accepts only a complete canonical label after casefolding and whitespace normalization; all other responses map to -1. No fuzzy matching or botanical synonym substitution is applied. Thus a botanical synonym such as `Plumeria` for `frangipani` can be counted as invalid under the strict benchmark contract.

One training image was used for unmeasured warm-up with both prompts. Eight distinct additional training images were sampled without replacement with seed 42, producing 16 measured predictions. No validation or test images were decoded in the setup notebook.

| Metric | Basic | Class-constrained |
|---|---:|---:|
| Images | 8 | 8 |
| Correct | 1 | 4 |
| Preliminary accuracy | 12.5% | 50.0% |
| Invalid count | 6 | 0 |
| Invalid rate | 75.0% | 0.0% |
| Mean latency (s/image) | 1.554063 | 2.086555 |
| Median latency (s/image) | 1.009610 | 1.389504 |

These small training-only results establish operational feasibility, not validation performance or the winning prompt. Timing includes processing, device transfer, generation and decoding; it excludes image file reading, warm-up and model loading. The original smoke-test-based estimates were 2.577 hours for full validation and 1.602 hours for final test inference if basic was selected or 2.151 hours if class-constrained was selected. Estimates may change on a long run. These are historical estimates, superseded for planning by the observed full validation timing and the updated test estimate in Steps 5.7–5.10, and ultimately by the measured final test runtime in Step 5.9.

**Generated local evidence:** `results/qwen_vl/setup/smoke_predictions.csv`, `setup_report.json`, and `provisional_prompts.json`. The executed notebook records the saved output and directory.

### Steps 5.7–5.8 — Full validation and prompt selection

#### Validation notebook implementation and pre-execution verification


**Status at this stage:** Notebook implemented; actual local execution and validation results pending (subsequently completed as documented below).

**Implementation:** `notebooks/05_qwen_vl_validation.ipynb` uses the exact checkpoint revision, two smoke-tested prompts, strict parser, frozen manifests, runtime versions and inference settings above. It performs 5,096 validation predictions (2,548 per prompt), alternating prompt order by image. The protocol is recorded and fingerprinted before evaluation. A SQLite journal commits each prediction and prevents duplicate image/prompt pairs on resumption. Existing entries are checked against the manifest, parser and protocol fingerprint. Technical execution errors are not treated as invalid model responses; the run must be resumed after resolving them.

Metrics include accuracy, macro F1 over all 104 flower labels, invalid count/rate, mean/median/p95 latency and total inference time. Invalid labels count as incorrect. The predeclared selection rule is highest validation accuracy, then highest macro F1, then lowest invalid count, then basic on an exact tie. This is an implementation decision; the university requires validation-based selection but does not prescribe this exact tie-breaking rule.

The winning prompt and complete settings will be frozen in `selected_prompt.json`. Test inference is excluded from this notebook. Model syntax and notebook structure were checked, and the journal, full-size result export, metrics, selection and resume logic were exercised using the actual validation manifest with mocked predictions. No actual Qwen-VL validation predictions have been produced by those independent tests.

**Expected artifacts:** `results/qwen_vl/validation/validation_protocol.json`, `validation_progress.sqlite3`, `basic_predictions.csv`, `constrained_predictions.csv`, `prompt_comparison.csv`, `validation_metrics.json`, and `selected_prompt.json`.

**Next step identified at this stage:** Execute full paired validation locally, inspect the actual results, and only then proceed to the frozen final test evaluation. The paired validation run and prompt selection were subsequently completed.

#### Completed full validation experiments and frozen prompt selection

**Date:** 2026-12-15  
**Status at this checkpoint:** Completed on Hana's local RTX 2050; final test evaluation was pending and subsequently completed as documented in Step 5.9.  
**Evidence:** `notebooks/05_qwen_vl_validation.ipynb` (13 cells, seven executed code cells, no recorded errors). The notebook outputs are the source of the reported aggregate metrics; at this checkpoint the exported per-image prediction files had not yet been independently reviewed outside the local run. The subsequent independent review matched all 5,096 records and recomputed the saved metrics (Section 16.1).

**Objective:** Compare the basic and class-constrained zero-shot prompts on all 2,548 validation images using the same pretrained model, data, image processor, quantization, generation settings and label parser. Choose and freeze a prompt before final test inference.

**Frozen configuration**

- Model: `Qwen/Qwen3-VL-2B-Instruct`.
- Revision: `89644892e4d85e24eaac8bacfd4f463576704203`.
- GPU: NVIDIA GeForce RTX 2050 (4 GiB), CUDA runtime 12.8.
- Quantization: 4-bit NF4 with double quantization and FP16 computation; GPU-only device placement.
- Attention: SDPA; batch size 1; greedy decoding (`do_sample=False`); KV cache enabled; maximum 24 new tokens.
- Random seed: 42; exact saved shared manifests and 104 canonical classes.
- Parser: whole canonical name after casefolding and whitespace normalization; otherwise class ID -1. No fuzzy matching or synonym replacement.
- Validation protocol SHA-256: `22f9b7ed838f0af5dd1368b448aa9f31964aaf969e81d3800a791abef8a77c56`.

**Implementation:** Both prompts were evaluated on every validation image, in frozen manifest order, alternating the first prompt by row parity to reduce ordering effects. A SQLite journal saved each completed image/prompt pair immediately and verified each stored record against the protocol, manifest and parser. Technical execution failures were not classified as model-invalid outputs. Two unmeasured warm-up calls used a training image only. Test images were not used for inference or prompt selection. All 5,096 validation predictions completed.

**Results** (rounded for presentation; retain full precision in exported metrics):

| Metric | Basic | Class-constrained |
|---|---:|---:|
| Images | 2,548 | 2,548 |
| Correct predictions | 906 | 1,327 |
| Total incorrect | 1,642 | 1,221 |
| Valid but incorrect | 435 | 1,217 |
| Accuracy | 35.5573% | 52.0801% |
| Macro F1 (104 classes) | 0.245065 | 0.316953 |
| Invalid count | 1,207 | 4 |
| Invalid rate | 47.3705% | 0.1570% |
| Mean inference time (s/image) | 1.045954 | 1.230963 |
| Median inference time (s/image) | 0.961677 | 1.103016 |
| P95 inference time (s/image) | 1.939054 | 2.161397 |
| Total measured inference time (s) | 2,665.090743 | 3,136.493247 |

Combined measured inference time: 5,801.583990 seconds (approximately 96.69 minutes), excluding file decoding, warm-up, model loading, journaling and other overhead outside the measured inference function. Cached model and processor loading took 60.22 seconds. Allocated model memory was 1.471 GiB, with peak allocated loading memory 1.524 GiB. These are PyTorch allocation figures, not total system GPU usage. The warning about sampling-only flags (`temperature`, `top_p`, `top_k`) did not prevent greedy decoding. The previously observed Triton FLOP-counting and bitsandbytes future-deprecation warnings did not prevent successful validation.

**Interpretation:** Class-constrained prompting improved accuracy by 16.5228 percentage points, macro F1 by 0.071888 (7.1888 percentage points), and yielded 421 additional correct predictions. Invalid outputs fell from 1,207 to four, a relative reduction of approximately 99.67%. Mean latency increased by approximately 0.185 seconds per image (17.69%). The improved compliance with the allowed label vocabulary does not imply near-perfect classification: 1,217 constrained predictions were valid but incorrect. The gap between accuracy and macro F1 motivates per-class error analysis, particularly given the dataset imbalance. Strict label matching can reject botanical synonyms; this is a documented benchmark choice. The validation outcomes are not final test metrics.

**Selection:** The predeclared rule selects the highest validation accuracy, then highest macro F1, then lowest invalid count, then the basic prompt on an exact tie. `class_constrained` won on accuracy and was frozen in `selected_prompt.json`. No further prompt engineering, model tuning, quantization changes or parser modifications are allowed using test results.

**Generated validation artifacts** (local run):

- `results/qwen_vl/validation/validation_protocol.json`
- `results/qwen_vl/validation/validation_progress.sqlite3`
- `results/qwen_vl/validation/basic_predictions.csv`
- `results/qwen_vl/validation/constrained_predictions.csv`
- `results/qwen_vl/validation/prompt_comparison.csv`
- `results/qwen_vl/validation/validation_metrics.json`
- `results/qwen_vl/validation/selected_prompt.json`

### Steps 5.9–5.10 — Final test notebook implementation and mock verification (historical checkpoint)

**Status at this stage:** Notebook implemented; actual final test inference and analysis pending at that time (subsequently completed, see Steps 5.9 and 5.10 below).

**Implementation:** `notebooks/06_qwen_vl_test_evaluation.ipynb` verifies the frozen protocol fingerprint, original data-contract hashes, complete validation CSVs, recomputed validation metrics, and saved winning prompt before inference. It then loads the same cached model revision with identical generation and quantization settings. A separate SQLite journal permits interrupted runs to resume without duplicating committed predictions. Exactly one frozen prompt is evaluated on each of the original 3,712 test records; the original within-test duplicate is retained. Warm-up uses a training image. No test-based model or prompt selection is permitted.

**Evaluation:** Accuracy, macro F1 over exactly 104 canonical classes, invalid count/rate, mean/median/P95 inference latency, total measured inference time, per-class precision/recall/F1/support, and confusion analysis. Invalid predictions are counted as incorrect, and the confusion matrix contains 104 actual-class rows and 105 prediction columns (104 real classes plus INVALID). The latency definition matches validation: processing, transfer, generation and decoding, excluding file reading, warm-up and model loading. The test notebook also records runtime GPU allocation/reservation peaks per session.

**Expected artifacts at the implementation checkpoint (subsequently generated locally):**

- `results/qwen_vl/test/test_protocol.json`
- `results/qwen_vl/test/test_progress.sqlite3`
- `results/qwen_vl/test/test_predictions.csv`
- `results/qwen_vl/test/test_metrics.json`
- `results/qwen_vl/test/classification_report.csv`
- `results/qwen_vl/test/confusion_matrix.csv`
- `results/qwen_vl/test/confused_classes.csv`
- `results/qwen_vl/test/runtime_resources.json`
- `results/qwen_vl/figures/confusion_matrix.png`, `most_confused_classes.png`, `prompt_comparison.png`, `inference_time.png`, `correct_predictions.png`, `incorrect_predictions.png` (examples generated where applicable).

**Verification scope:** Notebook syntax and structure were checked. The validation selection reconstruction, test journal, full-size metrics export, and completed-run resume logic were exercised with the actual shared manifest metadata and mocked predictions in a temporary workspace, not with real flower image inference. A final guard pins the reviewed validation protocol hash. At this checkpoint, actual test execution and figure verification still had to be performed locally; no test scores were claimed by the mocked checks. The actual local results are documented separately below.

**Original pre-execution reproduction instructions (historical):** Save and restart the validation notebook kernel, place the new notebook in `notebooks/`, select the existing Python 3.11.3 virtual environment, and run all cells in order. Preserve the validation outputs and local Hugging Face model cache. Do not run concurrent notebook copies. On interruption, retain the test journal and rerun all cells under the identical protocol.

**Historical estimated inference time:** 3,712 × 1.230963 seconds ≈ 4,569 seconds (1.269 hours, approximately 76 minutes) based on the measured constrained-validation mean. Actual elapsed time had not yet been observed at this checkpoint; the observed final-test times are recorded below.

**Next step identified at this stage:** Execute the final test notebook, inspect the observed test metrics, resource log and figures, then finalize the Qwen-VL report subsection and handover to Toqa. The test execution and visual analysis subsequently completed, followed by independent artifact review and individual technical report preparation (Section 16). GitHub publication and remote-tree verification subsequently completed; final handover to Toqa remains pending.

### Step 5.9 — Final Held-Out Test Evaluation

**Date:** 2026-12-15  
**Status:** Completed successfully on Hana's local Windows environment.  
**Notebook:** `notebooks/06_qwen_vl_test_evaluation.ipynb` (14 cells; all nine code cells executed; no recorded execution errors).

#### Objective and frozen experimental protocol

Evaluate the validation-selected Qwen-VL configuration on the complete original, held-out test set of 3,712 images across all 104 classes. No fine-tuning, parameter updates or test-based prompt selection were performed. The model and processor used original RGB images through the model-specific processor, without the shared CNN transforms.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-VL-2B-Instruct` |
| Checkpoint revision | `89644892e4d85e24eaac8bacfd4f463576704203` |
| Selected prompt | `class_constrained` |
| Quantization | 4-bit NF4, double quantization, FP16 compute |
| Attention | SDPA |
| Device | NVIDIA GeForce RTX 2050, CUDA device 0, 4 GiB total VRAM |
| Batch size | 1 |
| Maximum new tokens | 24 |
| Generation | Greedy (`do_sample=False`), KV cache enabled |
| Seed | 42 |
| Test order | Frozen test manifest order |
| Parser | Whole canonical label after case folding and whitespace normalization; otherwise `-1` (INVALID) |
| Training / fine-tuning | None |

The prompt requests exactly one flower name from the ordered list of all 104 canonical labels. The list is supplied as text, not as a hard decoding constraint. Invalid answers count as incorrect; macro F1 is calculated across exactly the 104 actual classes with `zero_division=0`.

#### Pre-test verification

The notebook verified the seven frozen shared artifact fingerprints, mapping consistency, class coverage, validation protocol identity, environment versions, model revision, prompts, generation settings and parser. Both saved validation CSVs were checked for complete unique image IDs, original labels, parsed responses, invalid flags and finite nonnegative inference timings. Accuracy, macro F1, correct counts and invalid counts were recomputed from all 5,096 validation predictions and matched the recorded metrics. The selection rule (highest accuracy, then macro F1, then lowest invalid count, then basic prompt) again selected the class-constrained prompt. This verification occurred before test inference.

- Validation protocol SHA-256: `22f9b7ed838f0af5dd1368b448aa9f31964aaf969e81d3800a791abef8a77c56`
- Test protocol SHA-256: `e717e2e0f1645f2631f897df3e8e4438606d8a58126e93f46944a686463b06e2`
- Test manifest: 3,712 unique IDs; all 104 labels; no ID or recorded pixel-hash overlap with train or validation.
- Journal initial state: 0/3,712 saved predictions. All 3,712 subsequently completed.

The SQLite test journal uses image ID as the primary key and commits each successful prediction. On resumption, the protocol and existing records are checked and completed IDs are skipped. Technical failures stop the run rather than being silently counted as invalid model answers. After inference, the notebook checked completeness, uniqueness, label/ID alignment and confusion-matrix totals before exporting results.

#### Runtime and resource observations

| Component | Recorded value |
|---|---|
| Python | 3.11.3 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| Transformers | 4.57.3 |
| Accelerate | 1.13.0 |
| bitsandbytes | 0.49.2 |
| huggingface-hub | 0.36.2 |
| CUDA runtime | 12.8 |
| Free / total GPU memory before loading | 3.23 / 4.00 GiB |
| Free home-drive space before loading | 52.33 GiB |
| Cached model load time | 38.22 s |
| Model placement | `{'': 0}`; 4-bit loading passed |
| Full test inference loop wall time | 69 min 27 s (observed progress display) |

The earlier setup smoke test measured approximately 1.471 GiB allocated after model loading, 1.619 GiB peak allocated during inference and 1.711 GiB peak reserved during inference. These are smoke-test measurements, not final-test peak VRAM measurements. The final-test notebook records session resource measurements in `runtime_resources.json`; this file was subsequently inspected for exact final-test peak memory (Section 16.2). The previously observed Triton FLOP-counting warning, bitsandbytes future-deprecation warnings and ignored sampling flags did not prevent successful greedy generation. A training-image warm-up was excluded from the measured test timings.

#### Final test results

| Metric | Observed value |
|---|---:|
| Test samples | 3,712 |
| Correct | 1,967 |
| Incorrect (including invalid) | 1,745 |
| Valid but incorrect | 1,737 |
| Invalid | 8 |
| Accuracy | 52.9903017% |
| Macro F1 | 32.4821248% |
| Invalid rate | 0.2155172% |
| Valid-output rate | 99.7844828% |
| Mean latency | 1.1038335 s/image |
| Median latency | 0.8552872 s/image |
| P95 latency | 3.3254835 s/image |
| Total measured inference time | 4,097.4299837 s (68.29 min) |

Timing starts before chat-template construction and preprocessing, includes processor execution, GPU transfer, generation, decoding and CUDA synchronization, and excludes file loading, model loading, warm-up, journal writes and plotting. Total measured inference time is the sum of per-image durations, not total experiment wall time. The final test used one frozen prompt only.

#### Validation and test comparison

| Experiment | Samples | Correct | Accuracy | Macro F1 | Invalid count | Invalid rate | Mean latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic validation | 2,548 | 906 | 35.5573% | 24.5065% | 1,207 | 47.3705% | 1.045954 |
| Class-constrained validation | 2,548 | 1,327 | 52.0801% | 31.6953% | 4 | 0.1570% | 1.230963 |
| Frozen class-constrained test | 3,712 | 1,967 | 52.9903% | 32.4821% | 8 | 0.2155% | 1.103834 |

Class-constrained prompting improved validation accuracy by 16.52 percentage points and macro F1 by approximately 7.19 percentage points; it reduced invalid outputs from 1,207 to 4 (99.67% relative reduction). This was achieved without changing model weights. The final test accuracy is 0.91 percentage points above the selected prompt's validation accuracy, and macro F1 is 0.79 points higher. These observed differences indicate similar aggregate performance across splits, not proof of generalization to unrelated datasets or absence of pretraining overlap.

### Step 5.10 — Confusion Analysis and Visual Evidence

**Status:** Completed; six figures generated and displayed in the executed notebook.

The confusion matrix has 104 true-class rows and 105 prediction columns (104 canonical labels plus INVALID). Its sum is 3,712, its real-class diagonal sums to 1,967, and its INVALID column sums to 8. These assertions passed in the executed notebook. The counts below are the most frequent valid-label confusions, not class-normalized error rates.

| Actual label | Predicted label | Errors |
|---|---|---:|
| spear thistle | globe thistle | 74 |
| buttercup | yellow iris | 60 |
| iris | yellow iris | 59 |
| morning glory | moon orchid | 39 |
| frangipani | globe-flower | 39 |
| morning glory | purple coneflower | 37 |
| thorn apple | moon orchid | 30 |
| rose | wild rose | 26 |
| wild rose | wild geranium | 25 |
| windflower | japanese anemone | 24 |
| grape hyacinth | globe-flower | 21 |
| artichoke | globe thistle | 20 |
| sweet william | pink primrose | 20 |
| windflower | common dandelion | 20 |
| tree poppy | globe-flower | 19 |

The observed errors suggest several plausible failure modes: similar flower structures (spear thistle vs globe thistle), fine-grained class distinctions (iris vs yellow iris, rose vs wild rose), shared colors or shapes, and difficult image composition or backgrounds. These are hypotheses from the displayed examples, not experimentally established causes. Some unrelated labels are also confused, so visual similarity alone cannot explain all mistakes. Several categories repeatedly receive incorrect predictions; full class-level support, precision and recall should be consulted before claiming systematic bias or the weakest classes.

The notebook produced a fixed-seed sample of 12 correct and 12 incorrect examples, with actual and predicted labels. Correct examples include sunflower, lotus, daisy, rose, poinsettia and common tulip; incorrect examples include sweet william → pink primrose, artichoke → globe thistle, foxglove → canterbury bells and hard-leaved pocket orchid → moon orchid. Visual examples were chosen after final inference for interpretation only. The latency histogram shows a concentration near one second and a slower right tail; its exact median and P95 are reported above.

#### Generated artifacts

```text
results/qwen_vl/test/
├── test_protocol.json
├── test_progress.sqlite3
├── test_predictions.csv
├── test_metrics.json
├── classification_report.csv
├── confusion_matrix.csv
├── confused_classes.csv
└── runtime_resources.json
results/qwen_vl/figures/
├── confusion_matrix.png
├── most_confused_classes.png
├── prompt_comparison.png
├── inference_time.png
├── correct_predictions.png
└── incorrect_predictions.png
```

The executed notebook confirms that the export and plotting cells completed. At the initial notebook-review checkpoint, the individual exported files and the full test prediction journal had not been separately supplied; their contents and exact final-test peak memory required independent artifact inspection. The subsequent results archive review completed these checks on 15 December 2026 (Sections 16.1–16.2). The notebook output contains the aggregate metrics and all six displayed figures. Do not regenerate the test predictions or tune the prompt using these results.

#### Limitations and interpretation

- The class-constrained prompt enforces label format only through instructions, not token-level constrained decoding. Eight final-test answers were still invalid.
- Canonical exact matching after case/whitespace normalization can reject botanical synonyms (e.g., Plumeria for frangipani). The same frozen parser was used throughout; no post-test aliases were introduced.
- Macro F1 (32.48%) is substantially below accuracy (52.99%); performance across the 104 categories is uneven. The original class imbalance and small classes should be considered when interpreting results.
- The 192 × 192 source resolution, visual similarity and image variability may contribute to classification errors. No causal ablation of these factors or quantization was performed.
- The test set retains one original exact duplicate pair; near-duplicate leakage and potential overlap with Qwen-VL pretraining data have not been ruled out.
- Only one checkpoint and precision configuration were evaluated. Results do not establish superiority over other Qwen variants or unquantized models.
- Latency is hardware- and protocol-dependent. Cross-model timing comparisons should disclose any different hardware, batch sizes or timing scopes.

### Step 5.11 — Final Documentation and Team Handover

**Status at the pre-review checkpoint (historical):** Core implementation, validation, final test and visual error analysis completed. Final artifact review, technical report subsection and Qwen-VL delivery to Toqa were pending. Section 16 records the subsequent completed review and report preparation; publication subsequently completed and was verified (Section 16.5); handover remains pending.

The Qwen-VL handover should include the executed setup, validation and test notebooks; checkpoint identifier and revision; frozen protocols and selected prompt; all setup/validation/test exports; six figures; pre- and post-install environment snapshots (created locally; see Section 16.4); and a concise methodology/results/limitations section for the final PDF report. No trained adapter weights or epoch checkpoints are needed because this experiment uses zero-shot inference without training. Preserve the existing shared data pipeline v0.6.0 and its already completed team delivery record. The local model cache and raw data need not be distributed when the official model identifier and dataset source are provided.

**Final comparison row for Toqa:** Qwen3-VL-2B-Instruct (4-bit NF4, class-constrained zero-shot) | accuracy 52.9903% | macro F1 32.4821% | mean latency 1.1038 s/image | invalid rate 0.2155% (8/3,712) | RTX 2050 4 GiB, batch size 1.

**Next action at the historical pre-review checkpoint:** Verify all saved artifacts against the notebook results, finalize the report subsection, and deliver the Qwen-VL folder to Toqa. The artifact verification and individual technical report are now complete (Section 16). Non-duplicative GitHub publication on `main` and remote-tree verification subsequently completed (Section 16.5); final Qwen-VL handover to Toqa remains outstanding. No further tuning on the test set.

## 14. Upcoming phases

Team-side verification and final Qwen-VL handover are pending. GitHub publication and remote-tree verification completed on 15 December 2026. The original Phase 5 plan and pre-artifact-review actions below are retained as historical references, with subsequent completion states explicitly identified. The individual technical report, artifact review and local dependency snapshot are complete; see Section 16.

### Team handover — remaining verification

- Shared folder delivery: completed by Hana on 14 December 2026.
- Confirm each member can access the delivered files and complete local setup.
- Each member must verify their installation, frozen fingerprints and original image paths before consuming the shared loader and split.
- Keep the test set reserved for final evaluation and document architecture-specific preprocessing changes.

### Phase 5 — Qwen-VL zero-shot classification: original plan (historical reference)

This plan was recorded at the end of Phase 4. The selection, setup, smoke benchmark, paired validation, prompt-freeze, final test execution and visual error analysis items were subsequently completed; final artifact review and individual technical report preparation were also subsequently completed. GitHub publication and remote-tree verification subsequently completed; Qwen-VL delivery to Toqa remains pending. See Sections 13 and 16 for the observed results and latest status.

- Select and record the exact pretrained checkpoint ID, revision (where available), processor, runtime/device and resource requirements.
- Conduct a training/validation-only smoke test, then compare basic and class-constrained zero-shot prompts on the same validation records.
- Define and freeze label parsing, generation parameters and invalid-output handling. Store raw responses, parsed labels, ground truth, image IDs and per-image inference times.
- Compare prompt validation metrics; select and freeze the final prompt and evaluation configuration before touching the test set for inference.
- Run final test evaluation and report accuracy, macro F1 over the 104 classes, inference time, invalid output count/rate, confusion analysis and representative correct/incorrect predictions.
- Document the exact timing protocol, hardware and limitations. Do not tune using final test results.

### Remaining Phase 5 actions (historical pre-artifact-review checkpoint: 15 December 2026)

- **Subsequently completed:** Confirm and retain the post-install dependency snapshot. Its local creation and existence are confirmed; contents were not separately reviewed (Section 16.4).
- **Completed locally:** Executed `notebooks/06_qwen_vl_test_evaluation.ipynb` under the frozen protocol using only `class_constrained` on all 3,712 original test records. Preserve the completed test journal; do not regenerate predictions.
- **Completed locally:** Aggregate metrics, confusion analysis and six figures were produced and displayed.
- **Subsequently completed:** Independently inspect the saved test exports, resource log (including exact final-test peak VRAM), per-class errors, confusion analysis and generated figures against the notebook results (Sections 16.1–16.3); no test-based tuning or prompt/parser changes.
- **Partially superseded:** Finalize the Qwen-VL report subsection and hand over to Toqa. The 20-page individual technical report was prepared (Section 16.4); publication and remote-tree verification subsequently completed; final Qwen-VL delivery to Toqa remains pending. Complete the combined team technical report and common evaluation deliverables as team results become available; these are separate from the completed individual report.

## 15. Progress and documentation log

| Phase | Status | Evidence |
|---|---|---|
| 0 — Project/environment setup | Complete | Terminal installation and import checks |
| 1 — Dataset inspection | Complete | Executed inspection notebook and manifest |
| 2 — Data quality audit | Complete | Eleven audit files and recorded checks |
| 3 — Shared data preparation | Complete | Executed preparation notebook and twelve shared artifacts |
| 4 — Shared loader and preprocessing | Complete (local smoke tests) | Implemented modules; executed verification notebook; eight passed checks; augmentation figure; CPU/CUDA checks |
| Team handover | Delivered; member-side setup and execution verification pending confirmation | Hana confirmed delivery on 2026-12-14; frozen data contract, loader modules, requirements, executed notebooks, audit tables, evidence and shared usage README; all seven fingerprints rechecked during packaging |
| 5 — Qwen-VL model selection, environment, feasibility, smoke benchmark (Steps 5.1–5.6) | Complete; post-install snapshot created locally (Section 16.4) | Qwen3-VL-2B-Instruct selected, NF4 CUDA test passed, local setup notebook executed and 16 training-only predictions measured |
| 5 — Paired validation and prompt selection (Steps 5.7–5.8) | Complete (2026-12-15) | 5,096 predictions across 2,548 validation images; `class_constrained` frozen; validation artifacts generated |
| 5 — Final test and error analysis (Steps 5.9–5.10) | Implemented and mock-verified, then completed locally (2026-12-15); independent artifact review completed (Section 16.1) | All nine code cells executed; 3,712 predictions, 1,967 correct, 8 invalid; accuracy 52.9903017%, macro F1 32.4821248%, mean latency 1.1038335 s/image; six figures generated and displayed |
| 5 — Final documentation and Qwen-VL handover (Step 5.11) | Independent verification, individual report, publication and remote-tree verification complete; delivery pending | 24-entry results archive, verified metrics, 20-page individual technical report; see Section 16 |
| Individual technical report | Complete | Hana_Final_Technical_Report.pdf (20 pages); combined team report and other model/ensemble results remain outside this individual scope |

At the 14 December 2026 documentation checkpoint, the Phase 5 progress row was pending: no checkpoint had been selected or evaluated yet. That historical state was superseded by the 15 December updates above.

### Changelog

| Version | Date | Changes |
|---|---|---|
| 0.1.0 | 2026-12-14 | Environment setup, project structure, original dataset acquisition and inspection |
| 0.2.0 | 2026-12-14 | Image verification, label normalization, class imbalance analysis, duplicate and leakage audit |
| 0.3.0 | 2026-12-14 | Documented training-side duplicate exclusions, frozen stratified split, shared data contract and independent metadata integrity checks |
| 0.4.0 | 2026-12-14 | Integrated Phase 4 interim and final updates; documented installed runtime, manifest loader, CNN transforms, seeded batch loaders, independent CPU and local CUDA verification, generated artifacts and prepared handover package |
| 0.4.1 | 2026-12-14 | Distinguished documentation and pipeline versions; verified requirements location and direct dependencies; added pinned PyTorch installation instructions and shared DataLoader quick start; recorded completed team delivery and remaining member-side verification |
| 0.5.0 | 2026-12-15 | Merged the Phase 0–4 baseline and consolidated Phase 5 updates; documented checkpoint/runtime, smoke benchmark, validation implementation and completed results, frozen prompt, test notebook implementation and outstanding execution; reconciled historical/current status and updated repository layout and contents |
| 0.5.1 | 2026-12-15 | Integrated the completed final held-out test, frozen protocol checks, exact metrics and runtime, visual error analysis, six figures and Step 5.11 handover requirements; updated current statuses and preserved historical implementation/mock-check milestones and runtime estimates |
| 0.5.2 | 2026-12-15 | Independently verified all exported prediction records, journals, metrics, frozen protocols, class-level results and figure readability; recorded final test GPU resource measurements and local dependency snapshot; prepared individual technical PDF and documented main-branch publication plan |
| 0.5.3 | 2026-12-15 | Clarified official checkpoint access, absence of trained weights, reuse of the already published shared pipeline, and local reproduction prerequisites without duplicating files on GitHub |
| 0.5.4 | 2026-12-15 | Reconciled superseded artifact-review, dependency-snapshot and individual-report statuses; preserved historical checkpoints, all measured results and code examples; aligned the direct-main publication plan with reuse of the existing shared pipeline |

| 0.5.5 | 2026-12-15 | Recorded successful direct-main publication of 34 files, commit `2c088f9`, verified remote tree and clean working tree, documented shared loader normalization and frozen fingerprint checks; final delivery remains pending |

These version entries are documentation milestones, not claims of existing Git tags or separate repository releases. Version 0.5.5 is editorial; the Shared Data Pipeline remains v0.6.0.

### Documentation update convention

After every implemented and verified step, append its documentation to the relevant section and update the status/changelog. Use the following template. Keep planned actions separate from observed outputs; do not mark a step complete until its checks pass.

```markdown
### Phase X / Step Y — Descriptive title

**Status:** Completed / In progress / Blocked
**Date:** YYYY-MM-DD
**Objective:** What the step achieves and why it is necessary.

**Implementation:** Files, functions, commands, algorithms and exact settings.

**Inputs:** Data files, model identifiers or dependencies used.

**Outputs:** Generated files, observed counts, metrics or logs.

**Verification:** Tests performed, expected vs. actual results, and pass/fail status.

**Decisions and limitations:** Rationale, assumptions, unresolved issues and impact.

**Reproduction:** Commands or notebook cells required to reproduce the step.

**Next step:** The next dependency or experiment, without claiming completion.
```


## 16. Final independent artifact verification and publication

**Date:** 2026-12-15. This section supersedes historical pending-review and pending-snapshot statements in earlier sections without changing the recorded chronology or experimental results.

### 16.1 Independent exported-artifact review — completed

The supplied `Hana_Qwen_VL_Results.zip` contains 24 entries: 3 setup artifacts, 7 validation artifacts, 8 test artifacts and 6 PNG figures. ZIP CRC verification passed. The exported predictions were read independently and compared against the frozen manifests and the original canonical mapping. No model inference was rerun and no prompt, parser, checkpoint, raw image or frozen split was changed.

| Check | Result |
|---|---|
| Seven shared artifact fingerprints and audit hash | 8/8 matched |
| Training-only smoke predictions | 16 rows; 8 distinct training IDs, 2 prompts each; labels and parser verified |
| Validation prediction CSVs | 2,548 rows per prompt; 5,096 total; ordered IDs and ground truth matched |
| Test prediction CSV | 3,712 unique records; ordered IDs and ground truth matched |
| Parser, predicted labels, invalid flags, timings | Matched raw responses; finite positive times |
| SQLite journals | Both integrity checks returned `ok`; all 5,096 validation and 3,712 test rows matched corresponding CSVs |
| Protocol hashes and selected prompt | Both canonical JSON fingerprints and selected-prompt file hash matched; same model revision and frozen constrained prompt |
| Recomputed metrics | All saved validation/test metrics matched within floating-point tolerance |
| Classification report | All 104 class rows matched recomputed precision, recall, F1 and support |
| Confusion matrix | 104 × 105; every entry matched; 3,712 total, 1,967 correct, 8 invalid |
| Confusion pairs | 349 nonzero off-diagonal pairs totaling 1,745 errors, including invalid predictions |
| Figure files | All six PNGs opened and passed image-file verification |

This review establishes internal consistency of supplied exports and their relationship to the frozen metadata; it is not a second independent run of the model or a fresh scan of all raw images.

### 16.2 Verified final-test resource log

The supplied `runtime_resources.json` records one completed test session on NVIDIA GeForce RTX 2050:

| Resource | Actual value |
|---|---:|
| Cached model and processor loading | 38.2246505 s |
| Allocated after warm-up | 1.4800839424 GiB |
| Peak allocated | 1.6190099716 GiB |
| Peak reserved | 1.701171875 GiB |
| Saved predictions | 3,712 |

These are PyTorch memory statistics, not total system VRAM usage. Earlier smoke-test peak reserved memory was 1.7109375 GiB and is a separate measurement.

### 16.3 Additional class-level analysis (descriptive; no tuning)

- 44 of 104 classes have zero recall; 32 were never predicted; eight have perfect recall.
- Mean class recall: 39.1886%; mean class precision: 41.1864%.
- Highest F1: passion flower (0.985915; support 35), daffodil (0.982456; 28), sunflower (0.973783; 134), king protea (0.961538; 27), bougainvillea (0.961039; 38).
- Invalid outputs: primula → `primrose` (4); barberton daisy → `pink geranium` (2); corn poppy → `pink poppy` (1); azalea → `pink azalea` (1).

Final accuracy remains 52.9903017%; macro F1 remains 32.4821248%; invalid rate remains 0.2155172%; mean latency remains 1.1038335 s/image. The low macro F1 and zero-recall classes indicate uneven performance; the results do not establish a dependable classifier for every flower category.

### 16.4 Final environment snapshot and report

Hana executed `python -m pip freeze | Set-Content -Encoding utf8 requirements_after_qwen.txt`; the subsequent root directory listing confirmed the file exists, and `pip check` reported no broken requirements. The snapshot contents were not separately supplied for review. Git 2.47.1.windows.1 was also confirmed locally.

The 20-page individual technical report `reports/Hana_Final_Technical_Report.pdf` was prepared from the verified exports, notebooks and this README. It contains methodology, pipeline diagrams, all seven figures (including the pipeline augmentation example), final resource usage, limitations, references and an appendix of all 104 per-class results. The full team report requires the other model owners’ results and remains separate.

### 16.5 Git publication — completed; team delivery pending

**Historical publication plan (recorded before the successful upload):** Hana requested direct publication to the existing `AhmedSadek9/Image-Classification-System` repository on `main`, without creating a new branch. The earlier proposed folder `Hana_Shared_Pipeline_QwenVL/` was superseded after Hana confirmed that the shared pipeline had already been uploaded. The new isolated publication folder is `Hana_QwenVL/`, with no new branch or pull request planned. Reuse the existing `Shared_Data_Pipeline/` folder without duplicating its loader modules, manifests, mappings, saved indices, audit files, or notebooks 01–03 (see Section 16.7). Clone or update the repository, verify the existing shared contract, add only `Hana_QwenVL/`, review staged paths, and commit and push to `main` without force. Preserve byte-exact protocol and selected-prompt files using folder-local `.gitattributes` rules; verify the existing shared manifest fingerprints without editing those files. Do not alter existing team folders or regenerate predictions. Exclude the virtual environment, raw dataset, model cache/weights, credentials and temporary files. Because the repository is public, confirm permission to publish dataset-derived images and metadata and review notebook outputs before uploading. At that historical planning checkpoint, publication, remote verification and final Qwen-VL delivery to Toqa were not yet confirmed.

**GitHub layout (planned and subsequently published as verified below):**

```text
Image-Classification-System/
├── Shared_Data_Pipeline/             # Existing team folder; reuse unchanged
└── Hana_QwenVL/                      # New folder on main
    ├── README.md                     # This complete individual documentation
    ├── requirements.txt              # Relevant direct dependencies
    ├── requirements_before_qwen.txt
    ├── requirements_after_qwen.txt
    ├── .gitignore
    ├── .gitattributes
    ├── notebooks/
    │   ├── 04_qwen_vl_setup.ipynb
    │   ├── 05_qwen_vl_validation.ipynb
    │   └── 06_qwen_vl_test_evaluation.ipynb
    ├── results/qwen_vl/
    │   ├── setup/
    │   ├── validation/
    │   ├── test/
    │   └── figures/
    └── reports/
        └── Hana_Final_Technical_Report.pdf
```

The historical publication plan included the Qwen-VL notebooks and reviewed exports, the report and documentation, and relevant environment files, subject to the public-repository permission and privacy checks above. It excludes the original images, pretrained weights, virtual environment, shared pipeline and previously uploaded audit/preparation artifacts. The plan required confirmation of the existing folder name and contents from the clone before publication; these checks subsequently passed as documented below. The complete local workspace layout in Section 3 is retained for reproducibility.


**Observed publication outcome — 15 December 2026 (Hana’s PowerShell/Git output):**

| Verification | Observed result |
|---|---|
| Existing shared configuration and frozen fingerprints | Configuration equal; all seven artifact SHA-256 checks passed |
| Shared loader source files | All three (`dataset.py`, `transforms.py`, `dataloaders.py`) identical after UTF-8 BOM and newline normalization; raw byte hashes differed |
| Local submission folder | 34 files; 36.37 MiB (PowerShell size divided by 1MB) |
| Staged scope | 34 new files, all under `Hana_QwenVL/`; no paths outside that folder |
| Preliminary credential-pattern scan | No matching files reported by `git grep` (not an exhaustive privacy or secret audit) |
| Publication commit | `2c088f9`; 34 files changed, 14,251 insertions |
| Branch synchronization | `git pull --rebase origin main` succeeded; no conflicts |
| Push | `d919d6f..2c088f9 main -> main`; 29.16 MiB transferred |
| Remote-tracking tree verification | `git ls-tree -r --name-only origin/main -- Hana_QwenVL/` counted 34 files |
| Final Git status | `HEAD`, `main`, `origin/main` and `origin/HEAD` at `2c088f9`; working tree clean |

The initial publication succeeded without a new branch, pull request or force push. No existing team files were included in the commit. The full shared pipeline, raw images, model weights and virtual environment were not duplicated. Folder-local `.gitignore` and `.gitattributes` were included. The user-provided terminal output confirms publication and Git remote-tracking tree verification; this is not a separate browser-side inspection. Public distribution permission for dataset-derived images/metadata and a comprehensive privacy review were not independently confirmed in the supplied evidence. Final delivery to Toqa and teammate-side reproduction remain unconfirmed.

- [Published folder](https://github.com/AhmedSadek9/Image-Classification-System/tree/main/Hana_QwenVL)
- [Initial publication commit](https://github.com/AhmedSadek9/Image-Classification-System/commit/2c088f9)
- [Individual technical report](https://github.com/AhmedSadek9/Image-Classification-System/blob/main/Hana_QwenVL/reports/Hana_Final_Technical_Report.pdf)

The 34-file verification refers to the initial publication commit, before this documentation-only update. No inference, metrics, frozen protocol, source notebook or report changes were made for this editorial revision.

### 16.6 Pretrained checkpoint availability and submission scope

The Qwen-VL experiments use the official pretrained `Qwen/Qwen3-VL-2B-Instruct` checkpoint, without training, fine-tuning, or adapter training. No custom trained weights, adapters, or epoch checkpoints were produced. The approximately 4.26 GB original weight file (`model.safetensors`) is therefore not included in Hana's GitHub submission. The official weights and processor files remain accessible on Hugging Face:

- [Official model repository](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- [Exact checkpoint revision used in the experiments](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)
- Revision: `89644892e4d85e24eaac8bacfd4f463576704203`

The supplied notebooks load the recorded revision and apply 4-bit NF4 quantization with double quantization and FP16 computation at load time. An internet connection is required for the first download unless the exact checkpoint is already present in the local Hugging Face cache. No separately exported quantized checkpoint is required. This is consistent with the university submission requirement for a Qwen-VL model identifier and any trained adapter weights; none were trained in this work.

### 16.7 Reuse of the existing shared data pipeline

Hana confirmed that the shared data pipeline had already been uploaded to the team repository. The new `Hana_QwenVL/` submission folder did not duplicate that pipeline, its audit artifacts, or the data-preparation notebooks that are already present. It contains the Qwen-VL notebooks, result artifacts, individual report, README and relevant environment requirements. The existing team folder was left unchanged by Hana’s publication commit. The local project layout documented earlier describes the workspace used for the experiments, not a requirement to duplicate its entire contents in the new GitHub folder.

**Reproduction prerequisite:** the executed Qwen-VL notebooks expect `shared/config.json`, the frozen shared manifests and mapping, `shared/dataset.py`, the original images under `data/raw/`, and `results/qwen_vl/` under one project root. For reproduction, first verify that the existing team pipeline matches the frozen v0.6.0 contract (including all seven SHA-256 fingerprints), then assemble these dependencies locally with the Qwen-VL notebooks and results. Local copies of shared files and raw images are runtime dependencies, not additional files to commit in the Qwen-VL folder. Run the notebooks from that assembled project root; do not regenerate the splits. The repository folder and fingerprint matches were verified after cloning, before the successful upload (Section 16.5). Future users should repeat the checks on their own clones.



---

## Appendix 3: Sadek — Custom CNN

Source: `Sadek_Custom_CNN_README(1).md`

# Sadek — Custom CNN and Dataset Exploration

**Project:** Flower Image Classification — Petals to the Metal  
**Course:** Deep Learning Final Project, Alexandria National University  
**Member:** Sadek  
**Status:** Dataset exploration, five Custom CNN experiments, and final test evaluation are complete. CNN ensemble integration is pending the other team models' test probabilities.

## 1. Contribution overview

Sadek's contribution covers:

- Visual exploration of the training images and class distribution.
- A Custom CNN trained from scratch on the shared 104-class dataset.
- Comparisons of training with and without augmentation, two learning rates, and two dropout settings.
- Learning curves and a validation-only experiment comparison.
- One final test evaluation of the selected checkpoint, with confusion analysis, example predictions, and saved probability outputs for the ensemble.

The shared data pipeline is the source of truth for dataset membership, labels, class order, image loading, and transforms. The notebooks use its saved train/validation/test manifests and mappings; they must not create a new split.

## 2. Dataset and split

The project uses the university-provided Petals to the Metal dataset with 104 flower classes. The frozen split contains:

| Split | Images | Use |
|---|---:|---|
| Training | 10,191 | Model fitting; augmentation is enabled only for designated runs |
| Validation | 2,548 | Checkpoint and experiment selection |
| Test | 3,712 | Final evaluation after selecting the experiment |

The class distribution is substantially imbalanced: the training split ranges from 14 to 625 images per class. The class-name mapping and class IDs 0–103 come from the shared pipeline. All probability columns follow this same class order.

## 3. Dataset exploration

The exploration uses training images and labels to:

- Display sample images from multiple flower classes.
- Plot the number of training images in each class.
- Show the imbalance across the 104 classes.

Generated figures:

- `Shared_Data_Pipeline/results/figures/sadek_train_class_distribution.png`
- `Shared_Data_Pipeline/results/figures/sample_training_images.png`

Notebook: `Shared_Data_Pipeline/notebooks/04_data_exploration.ipynb`.

## 4. Custom CNN and training protocol

The model is initialized from scratch. It has five convolutional blocks with widths **32, 64, 128, 256, and 512**. Each block uses two 3×3 convolutions with batch normalization and ReLU, followed by max pooling. Adaptive average pooling, dropout, and a linear layer produce 104 class scores.

Shared settings across the five runs:

| Setting | Value |
|---|---|
| Random seed | 42 |
| Input size | 160 × 160 |
| Batch size | 32 for training; 64 for final test inference |
| Epochs | 30 per run |
| Optimizer and schedule | AdamW with OneCycleLR |
| Weight decay | 0.01 |
| Training label smoothing | 0.1 |
| Normalization | ImageNet mean and standard deviation |
| Mixed precision | Enabled when running on CUDA |
| Checkpoint selection | Highest validation macro-F1 |

Augmentation is applied to training data only. Validation and test data use deterministic transforms. Each epoch checkpoint is saved, and each run also saves its best validation macro-F1 checkpoint.

## 5. Experiment results

The best epoch in this table is selected by validation macro-F1. All validation metrics are from the frozen validation split.

| Run | Augmentation | Learning rate | Dropout | Best epoch | Validation accuracy | Validation macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `r1_noaug_lr1e-3` | No | 0.001 | 0.3 | 30 | 0.8093 | 0.7953 |
| `r2_noaug_lr3e-4` | No | 0.0003 | 0.3 | 30 | 0.7916 | 0.7848 |
| `r3_aug_lr1e-3` | Yes | 0.001 | 0.3 | 28 | **0.8246** | **0.8140** |
| `r4_aug_lr3e-4` | Yes | 0.0003 | 0.3 | 30 | 0.8073 | 0.7811 |
| `r5_best_dropout0.5` | Yes | 0.001 | 0.5 | 29 | 0.8206 | 0.8040 |

`r3_aug_lr1e-3` is selected because it achieved the highest validation macro-F1. The dropout 0.5 run was the additional hyperparameter comparison and did not outperform `r3` on validation macro-F1.

## 6. Final test evaluation

The selected checkpoint, `r3_aug_lr1e-3_best.pth` from epoch 28, was evaluated once on the held-out test split:

| Metric | Test result |
|---|---:|
| Accuracy | **0.8222** |
| Macro-F1 | **0.8017** |
| Average batched forward time | **1.03 ms/image** |
| Total forward time | 3.8 seconds for 3,712 images |

Inference timing is the average per image during batched GPU inference on an NVIDIA GeForce RTX 4050 Laptop GPU. It should not be interpreted as single-image end-to-end latency.

The confusion matrix is mostly diagonal, while several visually similar flower classes remain challenging. Some low-support classes have unstable per-class accuracy; for example, `sweet pea` had 0 correct predictions out of 6 test images. Accuracy and macro-F1 are both reported because the class distribution is imbalanced.

## 7. Saved artifacts

Current repository paths are relative to the repository root:

```text
Shared_Data_Pipeline/
├── notebooks/
│   ├── 04_data_exploration.ipynb
│   └── 05_custom_cnn.ipynb
└── results/
    ├── figures/
    │   ├── sadek_train_class_distribution.png
    │   └── sample_training_images.png
    └── custom_cnn/
        ├── checkpoints/       # Per-epoch and best checkpoints for all five runs
        ├── logs/              # Per-run metrics and configuration JSON files
        ├── figures/           # Curves, confusion matrix, and test examples
        ├── custom_cnn_experiment_summary.csv
        ├── custom_cnn_test_results.json
        ├── custom_cnn_test_predictions.csv
        ├── custom_cnn_test_probs.npy
        ├── custom_cnn_test_labels.npy
        └── custom_cnn_most_confused.csv
```

The test probability array has shape `(3712, 104)`. Column `i` corresponds to shared class ID `i`; preserve this order and align images by `image_id` when building the ensemble.

Large `.pth` checkpoints and raw images should be tracked with Git LFS if they are included in the public repository. Check that the dataset's distribution terms permit public redistribution.

## 8. Reproduction notes

The notebooks were developed in the shared pipeline environment with PyTorch 2.5.1+cu121 and CUDA on an NVIDIA GeForce RTX 4050 Laptop GPU. Run them with the same frozen `shared/` manifests, class mappings, and data files.

The training notebook currently lives under `Shared_Data_Pipeline/notebooks/` and finds the pipeline root by searching the current directory and its parents for `shared/train.csv`. If the notebook is moved into `Sadek_Custom_CNN/`, set `project_root` explicitly to the `Shared_Data_Pipeline` directory before running it.

To regenerate the final test artifacts, first restore the selected `r3_aug_lr1e-3_best.pth` checkpoint and use the same preprocessing and class ordering. Do not use test results to choose a different experiment or adjust hyperparameters.

## 9. Ensemble handoff and remaining work

The Custom CNN test probabilities and labels are saved for ensemble use. Ensemble evaluation is not reported as complete here: it requires compatible test probabilities from VGG, ResNet, and GoogLeNet, all aligned to the same 3,712 test image IDs and the shared 104-class order. Once those files are available, compare the agreed ensemble rule with each individual CNN and document the result.

## 10. Limitations

- The class distribution is imbalanced, and per-class results for classes with few test examples have high uncertainty.
- The test set contains 3,712 images; the reported test result is an evaluation of the selected run, not a tuning target.
- The reported inference time measures batched forward passes and excludes data loading and any application-level overhead.
- Training accuracy becomes very high in some runs; validation macro-F1 and the held-out test metrics are therefore more informative for model selection than training accuracy alone.



---

## Appendix 4: Basmala — VGG16

Source: `README(20261216-194719).md`

# VGG16 — Flower Image Classification

**Contributor:** Basmala | **Project:** Petals to the Metal, Alexandria National University | **Classes:** 104

**Final integration status (16 December 2026):** training and evaluation complete; notebooks, experiment logs, final analysis, ensemble handoff and selected model transferred to VS Code. Local artifact verification passed. Local inference execution and team submission are separate remaining steps.

## Overview

This module implements ImageNet transfer learning for fine-grained flower classification. Local VS Code work verifies the architecture and forward pass; Google Colab executes the three official training experiments, final evaluation and analysis. The shared data pipeline remains unchanged. No additional training is needed to use the selected checkpoint. Exact numerical results and latency can vary with runtime, device and precision.

## Development history

| Phase | Work completed |
|---|---|
| Local VS Code preparation | Established the VGG module in the existing shared project; checked the data contract, loader, model architecture and forward pass. |
| Exploratory pilot | Five frozen-backbone epochs in `results/EXP01_Baseline/`; separate from the official comparison. |
| Official baseline | Fifteen frozen epochs in `results/EXP01_Baseline_15Frozen/`, followed by 39 fine-tuning epochs in `VGG_Complete_v1/EXP01_Baseline/`. |
| Learning-rate experiment | EXP02: 15 frozen + 40 fine-tuning epochs; restored the interrupted run from epoch 15 and resumed at epoch 16. |
| Dropout experiment | EXP03: 15 frozen + 30 fine-tuning epochs. |
| Validation selection | Compared the three experiments, selected EXP01 fine-tuning epoch 32 by validation Macro F1, saved model metadata and SHA256 before testing. |
| Final evaluation | Test metrics, confusion matrices, per-class metrics, example predictions, error analysis and inference latency. |
| Handoff and audit | Verified checkpoint inventory, exported validation/test probabilities, and audited final artifacts. |
| Notebook preparation | Added English Markdown explanations; kept training, evaluation outputs and figures; excluded the documentation-generation cell from the submission notebook and removed incompatible saved Colab widget views for VS Code display. |
| Local integration | Preserved the original architecture notebook; transferred experiment configurations, metrics, final analysis and one selected checkpoint. Verified local files against the recorded inventory and model SHA256. |

The official training ran in Colab because the local environment was not configured for CUDA training. The executed Colab record is distinct from the local architecture-verification notebook. Recovery cells document interrupted sessions and must not be interpreted as new independent experiments.

## Dataset and preprocessing

| Split | Images | Purpose |
|---|---:|---|
| Training | 10,191 | Parameter optimization |
| Validation | 2,548 | Checkpoint and configuration selection |
| Test | 3,712 | Final evaluation only |
| Total | 16,451 | |

The supplied training pool originally contained 12,753 images. The shared pipeline excluded 14 training images, leaving 12,739 eligible images. Its recorded duplicate policy excludes exact train–test overlaps on the training side and retains one canonical training copy for the remaining duplicate pixel hashes, preserving the supplied test split. The cleaned pool is split approximately 80/20 by the shared pipeline (seed 42). The original test split is retained. The shared CSV manifests and class-to-index mapping are reused across models. All images use 224 × 224 inputs and ImageNet normalization; random augmentation is applied only to training. Batch size is 32. The training environment was Google Colab with a Tesla T4 GPU, PyTorch 2.14.1+cu130 and torchvision 0.29.1+cu130 (as recorded in the uploaded notebook).

### Shared contract and deterministic evaluation

The shared `config.json` records the split counts, class count, seed, relative path base and hashes of seven contract artifacts: `train.csv`, `val.csv`, `test.csv`, `class_to_idx.json`, `idx_to_class.json`, `train_indices.npy`, and `val_indices.npy`. `verify_contract()` checks the saved contract; the notebook verified all 16,451 paths without missing images and successfully tested a GPU DataLoader. No new split is created by the VGG module.

The shared `dataset.py`, `transforms.py` and `dataloaders.py` provide the input pipeline. Images are RGB, with EXIF orientation handled by the shared loader. The transform sequence is:

| Operation | Training | Validation / test |
|---|---|---|
| Resize | 224 × 224, bilinear, antialiasing | Same |
| Horizontal flip | Probability 0.5 | Disabled |
| Rotation | ±15°, bilinear, fill 0 | Disabled |
| Color jitter | Brightness, contrast, saturation 0.1; hue 0 | Disabled |
| Tensor conversion | Float tensor, CHW | Same |
| Normalization | ImageNet mean (0.485, 0.456, 0.406); std (0.229, 0.224, 0.225) | Same |

DataLoaders use batch size 32, `num_workers=0`, GPU pinning in Colab, `drop_last=False`, and image identifiers. Only the training loader shuffles. There are 319 training, 80 validation and 116 test batches; evaluation follows manifest order. Python, NumPy and PyTorch seeds are set. Frozen runs use `SEED + epoch - 1` for epoch-level seeding; fine-tuning uses `SEED + epoch`. This supports repeatable runs but is not a guarantee of bitwise reproducibility across devices, software versions or resumed sessions.

## Architecture

ImageNet-pretrained VGG16 (`IMAGENET1K_V1`) supplies five convolutional blocks. The original pooling/classifier are replaced by adaptive average pooling to 1 × 1, flattening, dropout and a linear 512-to-104 classifier. The output consists of 104 logits; cross-entropy is used directly on logits during training and softmax is used to export probabilities.

| Parameter count | Value |
|---|---:|
| Total | 14,768,040 |
| Frozen-stage trainable | 53,352 |
| Fine-tuning trainable | 7,132,776 |

### Layer structure and rationale

The five convolutional blocks have channel progressions 64, 128, 256, 512 and 512. Each uses 3 × 3 convolutions, ReLU activations and block-ending max pooling. At input size 224 × 224 the final feature map has shape `[B, 512, 7, 7]`. Adaptive average pooling produces `[B, 512, 1, 1]`, flattening produces `[B, 512]`, and the dropout/linear head outputs `[B, 104]`. The redesigned head avoids the much larger original VGG fully connected classifier.

- Frozen stage: all 14,714,688 convolutional parameters are frozen; the linear head contains `512 × 104 + 104 = 53,352` parameters. Dropout has no trainable parameters.
- Fine-tuning: the final convolutional block and the classifier are trainable; the earlier four blocks remain frozen (7,635,264 frozen parameters). This adapts higher-level flower features while retaining earlier pretrained representations.
- The final model produces logits, not normalized scores. `CrossEntropyLoss` handles the multiclass objective; `softmax(dim=1)` is used only for probabilities and prediction confidence.

## Experimental protocol

- A separate five-epoch exploratory pilot preceded the official experiments and is excluded from the comparison.
- Stage 1: freeze all convolutional blocks, train the new head for 15 epochs using Adam, cross-entropy and mixed precision.
- Stage 2: restore the highest-validation-Macro-F1 frozen checkpoint; unfreeze Block 5 (`features[24:]`) and the head while preserving Blocks 1–4. Use Adam, up to 40 epochs, early stopping patience 7, and ReduceLROnPlateau (factor 0.5, patience 3, minimum LR 1e-7).
- Save every completed epoch and the best checkpoint; log losses, accuracies, Macro F1 and elapsed training/validation time. Select the final configuration by validation Macro F1, never test results.

### Common training configuration

| Setting | Value |
|---|---|
| Pretraining | torchvision VGG16 ImageNet weights `IMAGENET1K_V1` |
| Optimizer / objective | Adam / CrossEntropyLoss |
| Training precision | CUDA automatic mixed precision (FP16 autocast and GradScaler) |
| Model selection | Highest validation macro-averaged F1 over the 104 class indices |
| Batch size / seed | 32 / 42 |
| Frozen stage budget | 15 epochs per official experiment |
| Fine-tuning budget | Up to 40 epochs per experiment |
| Fine-tuning scheduler | ReduceLROnPlateau, mode max, validation Macro F1 |
| Scheduler settings | Factor 0.5, patience 3, minimum LR 0.0000001 |
| Early stopping | Seven epochs without a new best validation Macro F1 |
| Checkpoint policy | Every completed epoch, plus best checkpoint per stage |

The exploratory five-epoch run is a pilot, not a fourth official configuration. The official experiments compare two learning-rate schedules and two dropout values. Each fine-tuning run starts from its own selected frozen checkpoint, not the best checkpoint of a different experiment.

### Frozen stage (best checkpoint)

| Experiment | Initial LR | Dropout | Best epoch | Val accuracy | Val Macro F1 |
|---|---:|---:|---:|---:|---:|
| EXP01 Baseline | 0.001 | 0.5 | 15 | 73.70% | 0.723891 |
| EXP02 Lower LR | 0.0001 | 0.5 | 15 | 54.40% | 0.364339 |
| EXP03 Lower Dropout | 0.001 | 0.3 | 15 | 75.67% | 0.747847 |

The baseline frozen stage logged 25.48 minutes of training and 4.20 minutes of validation. Its final epoch had training accuracy 64.49%, training loss 1.3391, validation loss 1.1000. EXP02 final frozen training accuracy was 43.89% with validation loss 2.2239; EXP03 reached 72.33% training accuracy and 1.0090 validation loss. The lower training accuracies relative to validation during frozen training are consistent with training-only augmentation and dropout, not proof of a data issue.

### Fine-tuning stage (best checkpoint)

| Experiment | Initial LR | Completed epochs | Best epoch | Train accuracy | Val accuracy | Val Macro F1 | Val loss | Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP01 Baseline | 0.0001 | 39 | 32 | 99.16% | 88.85% | 0.879562 | 0.785334 | 10.30 |
| EXP02 Lower LR | 0.00001 | 40 | 40 | 89.82% | 85.52% | 0.822997 | 0.603390 | 4.31 |
| EXP03 Lower Dropout | 0.0001 | 30 | 23 | 99.57% | 88.15% | 0.871676 | 0.923125 | 11.42 |

Logged fine-tuning training time (excluding validation): EXP01 68.49 min; EXP02 73.95 min; EXP03 52.59 min. EXP01 and EXP03 stopped early. EXP02 changed both stage learning rates, so the comparison cannot isolate their separate effects. EXP03 changed dropout; single-seed runs and possible differences in random-number progression limit causal conclusions. EXP01 is selected for the highest validation Macro F1, not the smallest validation loss. High training accuracy and validation gaps in EXP01/EXP03 indicate overfitting.

### Training completion and interpretation

| Experiment | Frozen completed | Fine-tuning completed | Official epoch checkpoints | Fine-tuning outcome |
|---|---:|---:|---:|---|
| EXP01 | 15 | 39 | 54 | Early stopping, best epoch 32 |
| EXP02 | 15 | 40 | 55 | Reached budget, best epoch 40 |
| EXP03 | 15 | 30 | 45 | Early stopping, best epoch 23 |
| Total | 45 | 109 | 154 | Three official experiments |

The five pilot epochs are excluded from the 154 official epoch checkpoints. Training time in the tables refers to training loops, not validation or interruptions. The learning curves plot loss, accuracy and Macro F1 for training and validation, separately for each stage. The reported fine-tuning training accuracies are from the selected epoch, not necessarily the last epoch. Accuracy gaps are percentage-point differences between training and validation accuracy at the selected epoch; training augmentation and dropout mean the two metrics are not measured under identical conditions.

EXP03 leads in the frozen stage, but EXP01 has the highest final validation Macro F1. EXP02 has the smallest selected-epoch validation loss and accuracy gap but its lower validation Macro F1 makes it unsuitable as the winner under the predefined metric. The study uses one seed and three configurations, not a full factorial hyperparameter search. Lower dropout is associated with higher training accuracy and a larger validation gap in these results; it is not a proven causal effect across independent repeats.

## Final test results

Selected: **EXP01 Baseline, fine-tuning epoch 32**, frozen before testing. FP32 inference; no test augmentation.

| Metric | Value |
|---|---:|
| Test accuracy | 88.85% (3,298 / 3,712) |
| Macro F1 | 0.875699 |
| Macro precision | 0.900292 |
| Macro recall | 0.866123 |
| Weighted F1 | 0.887689 |
| Cross-entropy loss | 0.7464 |
| Incorrect predictions | 414 (11.15%) |
| Full test evaluation time | 35.80 s |
| Mean single-image GPU forward pass | 7.5513 ms |
| Median / P95 latency | 7.4097 / 8.6806 ms |

Latency benchmark: Tesla T4, FP32, batch 1, 20 warm-up runs, 100 distinct test images, CUDA events; preprocessing, transfer and postprocessing excluded. Estimated serial forward-pass rate: 132.43 images/s (not end-to-end throughput).

### Full latency statistics

| Statistic | Milliseconds |
|---|---:|
| Mean | 7.5513 |
| Median | 7.4097 |
| Minimum | 6.1876 |
| Maximum | 15.6042 |
| Standard deviation | 1.0749 |
| 95th percentile | 8.6806 |

The final test pass used the saved winner, with `model.eval()` and `torch.inference_mode()`. It checked 3,712 unique image IDs, a finite 3,712 × 104 probability matrix, normalized rows and agreement between argmax and predicted labels. The 35.80-second evaluation includes more work than the isolated GPU benchmark. The 7.55 ms measurement is device-specific, not a Windows CPU benchmark or an end-to-end application latency. No test results were used to select the VGG configuration.

## Error analysis

The 104 × 104 raw and row-normalized confusion matrices identify the most common directed error pairs: rose → common tulip, windflower → wild geranium, and pink primrose → wild geranium (5 errors each). Weakest F1 classes include siam tulip (0.3333, 5 test images), sweet pea (0.4000, 6) and sword lily (0.5600, 18). The saved figures show 12 random correct, 12 random incorrect and 12 highest-confidence errors (groups may overlap).

Mean softmax confidence is 98.08% for correct predictions and 79.51% for errors. Of 414 errors, 183 have confidence ≥90%, 139 ≥95% and 75 ≥99%. High-confidence errors warrant calibration analysis; confidence is not a guarantee of correctness. Training class sizes range from 14 to 625. Spearman correlation between class size and test F1 is −0.0825 (p = 0.405091), providing no significant evidence of a monotonic relationship. Similar petals/colors, backgrounds, distant views, unusual viewpoints and potential annotation issues are plausible explanations, not established causes. Small test supports make some class metrics unstable.

### Frequent directed confusions

| Actual | Predicted | Errors | Actual support |
|---|---|---:|---:|
| rose | common tulip | 5 | 134 |
| windflower | wild geranium | 5 | 76 |
| pink primrose | wild geranium | 5 | 79 |
| wild pansy | wild geranium | 4 | 30 |
| wild rose | wallflower | 4 | 216 |
| grape hyacinth | iris | 4 | 24 |
| snapdragon | rose | 4 | 40 |
| camellia | rose | 4 | 37 |
| wild rose | windflower | 3 | 216 |
| wild rose | wild geranium | 3 | 216 |
| yellow iris | iris | 3 | 66 |
| sunflower | black-eyed susan | 3 | 134 |
| balloon flower | morning glory | 3 | 26 |
| artichoke | spear thistle | 3 | 34 |
| gaura | wild geranium | 3 | 26 |

Raw matrix rows are actual classes and columns are predicted classes; the diagonal sums to 3,298 and off-diagonal entries sum to 414. Row-normalized values are divided by actual support. Per-class precision, recall, F1 and support are saved in the classification report.

### Weak-class examples and confidence limitations

| Class | Training support | Test support | Test errors | Error rate | F1 |
|---|---:|---:|---:|---:|---:|
| siam tulip | 15 | 5 | 4 | 80.00% | 0.333333 |
| sweet pea | 17 | 6 | 4 | 66.67% | 0.400000 |
| sword lily | 50 | 18 | 11 | 61.11% | 0.560000 |
| camellia | 102 | 37 | 13 | 35.14% | 0.716418 |
| red ginger | 15 | 6 | 2 | 33.33% | 0.800000 |
| primula | 92 | 33 | 11 | 33.33% | 0.676923 |
| canterbury bells | 16 | 6 | 2 | 33.33% | 0.727273 |

Of the errors, 44.20% had confidence at least 90%. This is a fraction of incorrect predictions, not all test predictions. Visual review suggests similar petal arrangement (camellia → rose), similar radial petals (gazania → daisy), distant framing (daffodil → common tulip), complex backgrounds (poinsettia → rose), unusual viewpoints (pincushion flower → columbine), and non-flowering growth stages (iris → wild rose). A possible annotation issue involving cyclamen → common tulip needs human verification; no dataset labels were changed. These are qualitative hypotheses recorded in `visual_error_observations.csv`, not confirmed causal explanations.

Future work could investigate class-balanced sampling, regularization, calibration, additional seeds and manual review of annotation quality. The current test set must not be reused for model or ensemble tuning. The observed correlation does not establish class imbalance as the primary explanation for misclassification.

## Repository layout and setup

The local module is now integrated under the existing shared project. Paths below are relative to `Shared_Data_Pipeline/`; the VGG README belongs at `VGG/README.md`, not the shared project root.

```text
Shared_Data_Pipeline/
├── README.md                          # team/shared-pipeline README (keep unchanged)
├── shared/                           # common manifests, mappings, loader code
├── data/raw/                         # original local dataset; not duplicated in VGG
└── VGG/
    ├── README.md                     # this VGG-only document
    ├── requirements.txt             # existing local requirements
    ├── src/                         # existing local implementation; retain
    ├── checkpoints/                 # existing local directory; retain
    ├── notebooks/
    │   ├── 01_vgg_architecture.ipynb
    │   └── 02_vgg16_final_training.ipynb
    ├── results/
    │   ├── EXP01_Baseline/           # exploratory pilot; metrics/config/figures
    │   ├── EXP01_Baseline_15Frozen/  # official frozen stage
    │   └── VGG_Complete_v1/
    │       ├── EXP01_Baseline/
    │       │   └── fine_tuning/
    │       │       ├── experiment_config.json
    │       │       ├── metrics/training_history.csv
    │       │       └── checkpoints/best_model.pth
    │       ├── EXP02_LowerLR/
    │       │   ├── frozen_backbone/
    │       │   └── fine_tuning/
    │       ├── EXP03_LowerDropout/
    │       │   ├── frozen_backbone/
    │       │   └── fine_tuning/
    │       └── final_analysis/
    │           ├── figures/
    │           ├── test_evaluation/
    │           ├── checkpoint_audit/
    │           ├── ensemble_handoff/
    │           ├── selected_model.json
    │           ├── experiment_comparison.csv
    │           ├── hyperparameter_comparison.csv
    │           ├── final_results_summary.json
    │           ├── final_artifact_inventory.csv
    │           └── VGG16_Ensemble_Handoff.zip
    └── documentation/               # place the separate report here
        ├── VGG16_Report_Section.docx
        └── VGG16_Report_Section.md  # optional editable text version
```

EXP02 and EXP03 each have `frozen_backbone/{experiment_config.json,summary.json,training_history.csv}` and `fine_tuning/{experiment_config.json,summary.json,metrics/training_history.csv}`. The baseline official frozen history is in `EXP01_Baseline_15Frozen/metrics/training_history.csv`, not in the later baseline fine-tuning directory. Some folders and files from the original local architecture phase are not listed exhaustively here; they should be preserved. The report directory is the intended destination, not a claim that the report has already been copied to Windows.

The Colab notebook uses absolute `/content` and Drive paths. It is not a plug-and-play Windows notebook: preserve it as the executed experiment record. For a fresh Colab session, provide `DL_Final_Project.zip` and `Hana_Shared_Pipeline.zip` in MyDrive and the original `VGG_Results/` directories if resuming. Enable a GPU, mount Drive, run environment/data setup and recovery helpers as appropriate. Historical recovery cells are not unconditional setup; do not blindly use Run All. To evaluate the existing model, restore its architecture with `pretrained=False`, load the trusted selected `model_state_dict`, and call `eval()` with deterministic shared transforms. Do not retrain just to copy results into VS Code.

### Local environment and viewing the notebook

Use VS Code with the Python and Jupyter extensions and the existing project virtual environment. The final notebook contains saved outputs, so selecting a kernel or running training is unnecessary merely to inspect the results. Saved Colab widget views were removed from the local presentation copy while retaining code and static outputs. The original Colab source and the local annotated notebook should be retained as distinct records if a backup is needed.

From the `Shared_Data_Pipeline` directory in PowerShell, the following read-only checks inspect the current environment:

```powershell
python --version
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

Do not assume the local laptop reproduces the Colab GPU speed. A compatible PyTorch/torchvision installation, the existing shared pipeline, and the selected weights are needed for actual local inference. The original local architecture notebook records its own environment; the final Windows inference run has not yet been verified.

### Optional single-image inference example (not yet executed locally)

This example is a separate usage snippet, not another training stage. Run from `Shared_Data_Pipeline` after setting `IMAGE_PATH` to a real flower image. It recreates the exact selected classifier, checks the saved checkpoint hash, uses the shared deterministic preprocessing, and prints the top five predictions. Use only the project's own trusted checkpoint because `weights_only=False` allows general Python deserialization. No ImageNet weight download or training is required. A standalone demo script is not yet part of the verified deliverables.

```python
from pathlib import Path
import hashlib
import json
import sys
import torch
from torch import nn
from torchvision.models import vgg16
from PIL import Image, ImageOps

ROOT = Path.cwd()
IMAGE_PATH = Path("path/to/flower.jpg")  # replace with your image
RESULTS = ROOT / "VGG" / "results" / "VGG_Complete_v1"
CHECKPOINT = RESULTS / "EXP01_Baseline" / "fine_tuning" / "checkpoints" / "best_model.pth"
selection = json.loads((RESULTS / "final_analysis" / "selected_model.json").read_text())
with CHECKPOINT.open("rb") as f:
    digest = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        digest.update(chunk)
assert digest.hexdigest() == selection["checkpoint_sha256"]

sys.path.insert(0, str(ROOT / "shared"))
from transforms import build_transform

classes = json.loads((ROOT / "shared" / "idx_to_class.json").read_text())
assert set(classes) == {str(i) for i in range(104)}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = vgg16(weights=None)
model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
model.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 104))
checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
assert checkpoint["epoch"] == 32
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.to(device).eval()
transform = build_transform("test", augment=False, normalization="imagenet", image_size=224)
with Image.open(IMAGE_PATH) as im:
    x = transform(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0).to(device)
with torch.inference_mode():
    probabilities = model(x).softmax(dim=1)[0]
    scores, indices = probabilities.topk(5)
for score, idx in zip(scores.cpu().tolist(), indices.cpu().tolist()):
    print(f"{classes[str(idx)]}: {score:.2%}")
```

## Checkpoints and artifacts

Original Drive root: `/content/drive/MyDrive/VGG_Results/`.

- `EXP01_Baseline_15Frozen/`: baseline frozen checkpoints and metrics.
- `VGG_Complete_v1/EXP01_Baseline/fine_tuning/checkpoints/best_model.pth`: selected model.
- `VGG_Complete_v1/EXP02_LowerLR/`, `EXP03_LowerDropout/`: both stages, checkpoint files and logs.
- `VGG_Complete_v1/final_analysis/`: `selected_model.json`, experiment and hyperparameter comparisons, final summary, inventory, learning curves, test predictions and probabilities, raw/normalized confusion matrices, reports, prediction samples, error analysis, latency and checkpoint audit.

The recorded audit verified 154/154 official epoch checkpoint files for presence and nonzero size; six best checkpoints loaded, and the final SHA256 matched the selection record. The final technical audit checked 47 required artifact files across nine categories, plus consistency of key metrics and the ensemble archive. This does not prove that every epoch checkpoint can be loaded or every artifact independently regenerated.

Keep the large checkpoint directory on accessible Drive storage or Git LFS according to team policy. Do not push all weights, raw images, environment folders, or archives into regular Git. Share the selected checkpoint and logs/figures, and provide a working link to all official epoch checkpoints. Confirm permissions with the team before submission. Absolute paths in saved metadata document the Colab run; resolve them relative to the local results root when using VS Code.

### Final checkpoint audit and local transfer

All six official stages have a recorded best checkpoint. The training engine saves model and optimizer states, AMP scaler and epoch/history information; fine-tuning also saves scheduler and early-stopping state to support recovery. `epoch_XX.pth` files and `best_model.pth` are separate files. The 154 count excludes best-checkpoint copies and the pilot. Only the selected final `best_model.pth` was transferred to the laptop for inference; the full epoch archive remains on Drive. The original baseline frozen results and its checkpoints reside in the separate `EXP01_Baseline_15Frozen/` directory.

The automatic Colab export of EXP02 and EXP03 included 12 files and excluded checkpoint files. Windows Robocopy copied six new files and skipped six already present, with zero failures and mismatches reported. The subsequent local audit confirmed:

| Check | Result |
|---|---|
| Essential notebook/history/model/summary paths (present and nonempty) | 13/13 |
| Final analysis artifacts (present and matching recorded byte size) | 47/47 |
| Selected final model SHA256 | Matches `selected_model.json` |
| Original full epoch checkpoint inventory on Drive | 154/154 present and nonempty |

These checks establish file presence, size agreement and the selected model's exact hash. They are not a local execution test, not hash verification of all analysis files and not a full deserialization test of all 154 checkpoints. The empty Drive `final_package/` directory contained no files and did not require transfer. The original Drive files were left unchanged.

### Final-analysis file inventory

All paths below are relative to `VGG/results/VGG_Complete_v1/final_analysis/`.

| Category | Files |
|---|---|
| Model selection (2) | `selected_model.json`, `experiment_comparison.csv` |
| Learning curves (4) | `figures/EXP01_Baseline_learning_curves.png`, `EXP02_LowerLR_learning_curves.png`, `EXP03_LowerDropout_learning_curves.png`, `final_experiment_comparison.png` (all under `figures/`) |
| Test evaluation (3) | `test_evaluation/test_metrics.json`, `test_predictions.csv`, `test_probabilities.npz` (all under `test_evaluation/`) |
| Confusion analysis (10) | `test_evaluation/confusion_analysis/`: `confusion_matrix.csv`, `confusion_matrix.png`, `normalized_confusion_matrix.csv`, `normalized_confusion_matrix.png`, `classification_report.csv`, `classification_report.json`, `all_confused_pairs.csv`, `top_15_confused_pairs.csv`, `top_confused_pairs.png`, `lowest_f1_classes.csv` |
| Prediction examples (7) | `test_evaluation/prediction_samples/`: `correct_predictions.png`, `incorrect_predictions.png`, `high_confidence_errors.png`, `correct_samples.csv`, `incorrect_samples.csv`, `high_confidence_errors.csv`, `all_incorrect_predictions.csv` |
| Error analysis (7) | `test_evaluation/error_analysis/`: `confidence_analysis.json`, `confidence_distribution.png`, `per_class_error_analysis.csv`, `highest_error_rate_classes.csv`, `class_balance_analysis.json`, `training_class_size_vs_f1.png`, `visual_error_observations.csv` |
| Inference benchmark (3) | `test_evaluation/inference_benchmark/`: `inference_metrics.json`, `inference_times.csv`, `inference_latency_distribution.png` |
| Checkpoint audit (3) | `checkpoint_audit/`: `checkpoint_audit.csv`, `checkpoint_inventory.csv`, `checkpoint_audit_summary.json` |
| Ensemble handoff (8) | Seven files in `ensemble_handoff/` (listed below), plus `VGG16_Ensemble_Handoff.zip` |

The 47-file inventory above predates the three consolidation artifacts generated by the final verification cell: `hyperparameter_comparison.csv`, `final_results_summary.json`, and `final_artifact_inventory.csv`. The latter records the categories, relative paths, sizes and presence status. The final summary and comparison preserve the validation-based selection and test results.

### Read-only local integrity check

Run from `Shared_Data_Pipeline` in PowerShell:

```powershell
$r = '.\VGG\results\VGG_Complete_v1'
$a = Join-Path $r 'final_analysis'
$inventory = Import-Csv (Join-Path $a 'final_artifact_inventory.csv')
$bad = @($inventory | Where-Object {
    $p = Join-Path $a $_.file
    !(Test-Path $p -PathType Leaf) -or ((Get-Item $p).Length -ne [long]$_.size_bytes)
})
if ($inventory.Count -ne 47 -or $bad.Count -ne 0) { throw 'Artifact check failed' }
$selection = Get-Content (Join-Path $a 'selected_model.json') -Raw | ConvertFrom-Json
$checkpoint = Join-Path $r 'EXP01_Baseline\fine_tuning\checkpoints\best_model.pth'
if ((Get-FileHash $checkpoint -Algorithm SHA256).Hash -ne $selection.checkpoint_sha256) {
    throw 'Checkpoint hash mismatch'
}
Write-Host '47/47 artifacts and selected checkpoint SHA256 verified'
```

The paths stored inside the original audit CSV/JSON point to Colab and are provenance records. Do not overwrite them merely because the local layout differs. For Git submission, share a working Drive link to the original checkpoint folders after checking team permissions; a private `/content/drive/...` path alone is not a shareable link. The link is not available in the verified sources and must be supplied by the project owner. Git LFS is an alternative if the team uses it. Do not commit all epoch weights or duplicate datasets to ordinary Git.

## Ensemble handoff

`VGG_Complete_v1/final_analysis/VGG16_Ensemble_Handoff.zip` (6.11 MB, seven entries) contains validation and test probabilities in NPZ and CSV, `class_mapping.csv`, `vgg16_metadata.json` and integration README. Matrices: 2,548 × 104 validation and 3,712 × 104 test. Align by `image_id`, verify true labels and class order (0–103), and tune ensemble weights only on validation. The archive does not contain model weights. Share with the ensemble owner / final package coordinator. Preparation and ZIP integrity are verified; actual receipt and team integration are separate.

The seven archive entries are:

```text
vgg16_validation_probabilities.npz
vgg16_validation_probabilities.csv
vgg16_test_probabilities.npz
vgg16_test_probabilities.csv
class_mapping.csv
vgg16_metadata.json
README.md
```

The NPZ contains `image_ids`, `true_labels`, `predicted_labels`, `probabilities`, and `class_indices`. CSV files contain `image_id`, `true_label`, `predicted_label`, then `prob_000` through `prob_103`. Softmax probabilities use class index order. Both splits were checked against the shared manifests; IDs are unique, labels agree, the two ID sets do not overlap and probability rows sum to one. The validation FP32 replay returned 88.85% accuracy and 0.8796 Macro F1. ZIP CRC integrity and seven entries were verified. The team plan assigns ensemble implementation to Sadek and final package coordination to Toqa; make the archive accessible to the relevant teammates. Actual ensemble results are outside this VGG module.

## Submission status

| VGG requirement | Evidence / status |
|---|---|
| Pretrained architecture and 104-class head | Architecture notebook; final training notebook |
| Shared split and deterministic evaluation | Contract verification, manifests, loader |
| Frozen backbone and selected-layer fine-tuning | Six official training histories |
| Two learning-rate settings and extra hyperparameter | EXP01/02/03 configurations and comparison |
| Per-epoch logs and checkpoints | 154 official files present on Drive; audit CSV |
| Validation-based selection | EXP01 epoch 32, `selected_model.json` |
| Final test accuracy, Macro F1, inference time | Test metrics and inference benchmark |
| Confusion analysis and examples | Test matrices, classification report, plots and error observations |
| Ensemble export | Seven-entry ZIP, verified |
| Windows integration | 13/13 essential files, 47/47 inventory and final checkpoint hash verified |
| Academic report | Separate English VGG report draft prepared; integrate into team PDF and review figures |

Technical training and evaluation are complete according to the executed notebook. The selected checkpoint is available locally and the complete official archive is retained on Drive. Remaining tasks are placing this README and report in the local project, confirming external checkpoint access, running the optional local inference demo and completing team submission/GitHub preparation. The team deliverable is a combined PDF technical report; this README is not a substitute for that report.

## Documentation scope and sources

This README consolidates the earlier VGG README, the final executed `VGG16.ipynb` (through technical verification), shared pipeline files in `Hana_Shared_Pipeline.zip`, the reported Windows transfer/audit outputs, and the VGG requirements in `DL_Final_Project_1(4).pdf` and `Deep Learning Plan(2).pdf`. It documents Basmala's VGG module, not the entire team's shared-data implementation. The earlier VGG README stored only on the user's laptop was not available for a line-by-line comparison; the original local architecture notebook, `src/`, requirements and any unique local notes should be preserved. No external checkpoint link or unexecuted local demo result has been invented.



---

## Appendix 5: Zenab — ResNet50

Source: `README(20261216-194801).md`

# ResNet50 — Flower Image Classification

**Contributor:** Zenab | **Task:** ResNet transfer learning, experimental optimization, evaluation, error analysis and team handoff | **Dataset:** shared 104-class flower dataset

**Status:** standalone ResNet50 training, independent test evaluation, error analysis and local deliverable verification completed. Team integration and transfer of files are separate pending steps.

## 1. Executive summary

Seven independent experiments (87 completed epochs, 134.22 minutes of recorded total training time) investigated learning rate, dropout, extended fine-tuning, early stopping, combined regularization and MixUp. The final model is Experiment 5, epoch 24, selected using validation accuracy with lower validation loss as the tie-breaker. It achieved **92.9418% test accuracy** and **93.0268% test macro F1**. All 35 required files and 24 figures passed the reported local verification. The final checkpoint copy matched its source SHA-256 checksum.

| Metric | Validation | Independent test |
|---|---:|---:|
| Images | 2,548 | 3,712 |
| Accuracy | 91.5620% | 92.9418% |
| Macro F1 | 89.8501% | 93.0268% |
| Correct | 2,333 | 3,450 |
| Incorrect | 215 | 262 |
| Batched forward time per image | 1.8642 ms | 1.8140 ms |
| Total forward time | 4.7501 s | 6.7337 s |
| Evaluation wall time including data loading | 12.0435 s | 18.0461 s |

The test results are reporting-only and must not be used to tune the model or select ensemble weights.

## 2. Environment and setup

Reported local environment: Windows, Python 3.11.9, PyTorch 2.5.1+cu121, CUDA-enabled NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), NVIDIA driver 536.52. The driver reported CUDA 12.2 capability; PyTorch was built with CUDA 12.1. The notebook uses NumPy, pandas, torchvision, scikit-learn, matplotlib, tqdm, Pillow and IPython/Jupyter. Batch size 16, data loader workers 0, seed 42. The initial forward and shared data verification tests and a small training smoke test passed before full training.

### Repository layout and setup

Run commands from the root of `Image-Classification-System`. This component uses the existing sibling `Shared_Data_Pipeline` for data and shared code; it does not duplicate that work.

```text
Image-Classification-System/
  Shared_Data_Pipeline/        # existing team data contract and preprocessing
  Zenab_ResNet/
    notebooks/Zenab_ResNet.ipynb
    scripts/resnet_experiments.py
    scripts/zenab_verify_data.py
    scripts/zenab_verify_model.py
    results/resnet/            # preliminary interrupted run
    results/resnet_smoke/      # two-epoch smoke test
    results/resnet_notebook/   # seven completed experiments and final results
    reports/Zenab_ResNet_Technical_Report.pdf
    requirements.txt
    .gitignore
    .gitattributes
    README.md
```

For a fresh installation, install Git LFS and retrieve checkpoints with `git lfs pull` (subject to repository access and storage/bandwidth availability). Python 3.11 is the recorded training environment. On Windows with a compatible NVIDIA GPU, create an environment and install the recorded dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Zenab_ResNet/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The requirements file records the installed versions, including CUDA 12.1 PyTorch wheels; installation into a fresh environment has not been independently tested. Place the original dataset under `Shared_Data_Pipeline/data/raw/` using the team's dataset instructions. The raw dataset is not included in this component. The original training machine used a local directory junction to the existing dataset and excluded that junction from Git locally. No shared source files were modified for submission.

```powershell
python -m py_compile Zenab_ResNet/scripts/resnet_experiments.py Zenab_ResNet/scripts/zenab_verify_data.py Zenab_ResNet/scripts/zenab_verify_model.py
python Zenab_ResNet/scripts/zenab_verify_data.py
python Zenab_ResNet/scripts/zenab_verify_model.py
```

These checks passed after relocation: shared contract, split counts, zero missing files, batch shape, CUDA, architecture and forward pass. The notebook setup cell also ran successfully from the new repository root. Its output root is `Zenab_ResNet/results/resnet_notebook/`. Open the notebook using the CUDA-enabled Python kernel. The saved completed notebook is intended for review; do not Run All over the completed outputs. Training cells may refuse execution when final test results exist. To reproduce training, use a separate output directory and preserve the frozen final results.

## 3. Shared data contract and preprocessing

Hana's existing frozen shared manifests and class mapping were reused without creating a new split. Seed: 42. Class IDs: 0–103. The 80/20 development split was derived from the original training folder; a separate test set was reserved for final evaluation.

| Split | Images | Role |
|---|---:|---|
| Train | 10,191 | Parameter learning |
| Validation | 2,548 | Hyperparameter and checkpoint selection |
| Test | 3,712 | Independent final reporting |
| Total | 16,451 | All three splits |

The initial pipeline verified the contract and confirmed no missing image files. A sample batch had shape `(16, 3, 224, 224)`. Images are RGB, resized directly to 224 × 224 using bilinear interpolation with antialiasing, converted to tensors, and normalized with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. The shared training augmentation consists of horizontal flip (p=0.5), random rotation (15 degrees, bilinear, fill=0), and color jitter (brightness, contrast and saturation 0.1; hue 0). Validation/test use deterministic preprocessing with no augmentation, no shuffling, and no dropped final batch. Use the shared implementation rather than the default pretrained weights transform, which may have different resizing/cropping behavior.

The authoritative class order is derived from `shared/idx_to_class.json` by numeric index. The exported `class_order.json` is a list of 104 names; probability column i corresponds to element i. The first five names are pink primrose, hard-leaved pocket orchid, canterbury bells, sweet pea and wild geranium. Validation image IDs beginning with `train/` reflect the original storage folder, not membership in the training split. Manifest membership defines the actual split.

## 4. Architecture and transfer learning

- Torchvision ResNet50 with `ResNet50_Weights.IMAGENET1K_V2` for training initialization. Residual connections allow deeper feature extraction.
- Original 1,000-class classifier replaced by `nn.Sequential(nn.Dropout(p), nn.Linear(2048, 104))`.
- Reported total parameters: 23,721,128; head-only trainable parameters: 213,096; layer4 + head trainable parameters: 15,177,832. Forward smoke test produced `(2, 104)` logits.
- Stage 1: freeze the entire backbone and train the new head for three epochs. Stage 2: unfreeze `layer4` and `fc`; keep `conv1`, `bn1`, `layer1`, `layer2` and `layer3` frozen. Frozen modules remain in evaluation mode so their BatchNorm running statistics do not drift.
- AdamW, cosine annealing separately for each stage, CUDA automatic mixed precision with gradient scaling during training. Base head LR 0.001. In the original and extended experiments, fine-tuning head LR is ten times layer4 LR.
- Standard cross-entropy is the validation objective in all seven experiments. Experiment 6 changes only the training loss to label-smoothed cross-entropy; Experiment 7 uses a weighted pair of cross-entropy losses on mixed images during fine-tuning.
- An epoch checkpoint and progress log are saved for every completed epoch. The original initial-run configuration is preserved separately from later run-specific configurations.

## 5. Experiment chronology and results

All experiments start independently from ImageNet weights. The final test set was not used for these training decisions. Accuracy and loss below are the original validation logs at each experiment's accuracy-selected checkpoint (not necessarily its lowest-loss epoch).

| Exp | Run | Layer4 LR | Dropout | Weight decay | Completed epochs | Best epoch | Val accuracy | Val loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `lr0.0001_do0` | 0.0001 | 0 | 0.0001 | 8 | 8 | 89.2072% | 0.466805 |
| 2 | `lr0.0001_do0.3` | 0.0001 | 0.3 | 0.0001 | 8 | 8 | 89.4035% | 0.462659 |
| 3 | `lr0.0003_do0` | 0.0003 | 0 | 0.0001 | 8 | 8 | 90.7771% | 0.445787 |
| 4 | `lr0.0003_do0.3` | 0.0003 | 0.3 | 0.0001 | 8 | 8 | 91.4050% | 0.427619 |
| 5 | `extended_lr0.0003_do0.3` | 0.0003 | 0.3 | 0.0001 | 29 | 24 | **91.5620%** | 0.524569 |
| 6 | `regularized_resnet50_v1` | 0.0001 | 0.5 | 0.001 | 18 | 14 | 91.3265% | 0.470166 |
| 7 | `mixup_resnet50_v1` | 0.0003 | 0.3 | 0.0001 | 8 | 7 | 91.2480% | **0.387339** |

### 5.1 Initial hyperparameter tuning (Experiments 1–4)

Each run used 3 frozen-head epochs plus 5 fine-tuning epochs. The four runs compared two learning rates (0.0001, 0.0003) and two dropout values (0, 0.3). Both increasing the fine-tuning learning rate and adding dropout improved observed validation accuracy within this grid. Experiment 4 was the strongest initial run. Its final training accuracy was 99.4897% and validation accuracy was 91.4050%. The initial four recorded run times were approximately 648.23, 667.70, 863.92 and 872.22 seconds, respectively.

### 5.2 Extended fine-tuning (Experiment 5)

Experiment 4's configuration was trained independently with 3 head epochs and up to 27 fine-tuning epochs. Early stopping patience was five fine-tuning epochs without strict validation accuracy improvement. It stopped at epoch 29. Epochs 24 and 29 tied in validation accuracy; epoch 24 had lower validation loss and was retained. Total run time: 2,336.499336 seconds (38.94 minutes). At epoch 24: online training accuracy 99.9804%, training loss 0.001434, validation accuracy 91.5620%, validation loss 0.524569. The accuracy improvement over Experiment 4 was 0.157 percentage points (four net additional correct validation predictions), with higher loss and greater computation. The near-zero training loss and persistent validation loss motivated further regularization.

### 5.3 Combined regularization (Experiment 6)

Dropout 0.5, AdamW weight decay 0.001, training-only label smoothing 0.1, layer4 LR 0.0001 and fine-tuning head LR 0.0003. Three head epochs and 15 fine-tuning epochs; patience 5, with loss used to break accuracy ties. Completed all 18 epochs without early stopping. Best epoch 14: online training accuracy 99.8626%, training loss 0.889893, validation accuracy 91.3265%, validation loss 0.470166, online accuracy gap 8.5361 pp. Validation loss improved versus Experiment 5 but validation accuracy and generalization gap did not. As multiple settings changed together, effects cannot be attributed to one individual technique.

### 5.4 MixUp (Experiment 7)

Experiment 4's eight-epoch configuration was reused with MixUp added only during five fine-tuning epochs. Alpha=0.2; lambda sampled from Beta(alpha, alpha); images mixed within a batch with the corresponding weighted labels. Best epoch 7: weighted online training accuracy 87.2224%, training loss 0.781791, validation accuracy 91.2480%, validation loss 0.387339. Validation loss increased at epoch 8 and accuracy decreased. The standard and weighted training curves are displayed separately. A lower weighted training accuracy is not evidence by itself that overfitting was eliminated.

### 5.5 Recorded training duration

| Experiment | Time (s) | Time (min) |
|---|---:|---:|
| 1 | 648.23 | 10.80 |
| 2 | 667.70 | 11.13 |
| 3 | 863.92 | 14.40 |
| 4 | 872.22 | 14.54 |
| 5 | 2336.50 | 38.94 |
| 6 | 1975.34 | 32.92 |
| 7 | 689.37 | 11.49 |

Total: 134.22 minutes (seven main experiments only). Preliminary and smoke runs are archived separately and are excluded from the 87-epoch total.

## 6. Controlled generalization diagnostic

The four leading/regularized checkpoints were reevaluated on train and validation with deterministic preprocessing, fixed weights, evaluation mode, no MixUp, no dropout, standard cross-entropy and full-precision forward passes. These results are more comparable than online training metrics.

| Exp | Epoch | Train acc. | Val acc. | Train macro F1 | Val macro F1 | Train loss | Val loss | Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 99.9706% | 91.4050% | 99.9864% | 89.6543% | 0.002215 | 0.427649 | 8.565539 |
| 5 | 24 | 99.9902% | **91.5620%** | 99.9979% | 89.8501% | 0.000268 | 0.524668 | **8.428178** |
| 6 | 14 | 100.0000% | 91.2873% | 100.0000% | 89.3922% | 0.074530 | 0.470234 | 8.712716 |
| 7 | 7 | 99.8528% | 91.2873% | 99.9014% | **90.3661%** | 0.045452 | **0.387355** | 8.565527 |

Small one-image discrepancies between online validation logs and diagnostic scores for Experiments 6 and 7 may reflect mixed-precision versus FP32 evaluation. MixUp improved diagnostic loss by approximately 26.17% and macro F1 by 0.52 percentage points relative to Experiment 5, while accuracy was lower by 0.27 pp and the gap remained substantial. The selected model is still Experiment 5, in keeping with the predefined accuracy-first criterion. Further tuning was discontinued to limit repeated adaptation to the same validation set. Overfitting was investigated, not eliminated.

## 7. Final model selection and evaluation protocol

- Selected run: `extended_lr0.0003_do0.3`; epoch 24.
- Source: `Zenab_ResNet/results/resnet_notebook/runs/extended_lr0.0003_do0.3/epoch_24.pt`.
- Portable copy: `Zenab_ResNet/results/resnet_notebook/best_model.pt`.
- Dropout 0.3; layer4 LR 0.0003; fine-tuning head LR 0.003; weight decay 0.0001.
- Selection: highest logged validation accuracy, then lowest validation loss. Exact selected accuracy: `0.9156200941915228`; logged loss: `0.5245693929996371`.
- SHA-256: `76b5eebf517ad5cb8432ae29b04d1a9ca8b6493c779e4c9ba84aad5e03e18916`.

All seven histories, 87 epoch records and source checkpoint existence checks passed during selection. The final validation evaluation exactly reproduced the chosen accuracy. Inference used evaluation mode, no gradients, no random augmentation, and deterministic shared split order. GPU forward timing uses synchronized batched model execution, excluding warm-up and data loading; it is not standalone single-image request latency. Full elapsed evaluation also includes loading and prediction processing. The latest validation timing is used in this README rather than the earlier repeated measurement.

Test accuracy was 1.38 pp higher than validation; the training–test accuracy gap was approximately 7.05 pp. Differences in sample difficulty or class distribution are possible explanations, not established causes. The model was not modified after test evaluation.

### 7.1 Final test metrics

| Metric | Value |
|---|---:|
| Accuracy | 92.9418% |
| Macro precision | 93.9997% |
| Macro recall | 92.5164% |
| Macro F1 | 93.0268% |
| Weighted precision | 93.0887% |
| Weighted recall | 92.9418% |
| Weighted F1 | 92.8815% |
| Error rate | 7.0582% |

## 8. Error analysis

### 8.1 Confusion matrices and class performance

Both raw and row-normalized 104 × 104 matrices were generated from saved predictions. The diagonal sums to 3,450 and off-diagonal errors sum to 262. All 104 classes have test samples. The full per-class report includes precision, recall, F1, support, correct, incorrect and error rate.

| F1 range | Classes | Share |
|---|---:|---:|
| 100% | 20 | 19.23% |
| 90% to below 100% | 57 | 54.81% |
| 80% to below 90% | 25 | 24.04% |
| Below 80% | 2 | 1.92% |

77 classes achieved F1 >= 90%; 102 achieved F1 >= 80%. The top 15 perfect-F1 classes, ordered by support (ties possible), were corn poppy (24), geranium (18), pink-yellow dahlia (17), colt's foot (13), lilac hibiscus (11), orange dahlia (10), osteospermum (9), tree mallow (9), trumpet creeper (9), great masterwort (8), cautleya spicata (8), silverbush (8), pink quill (7), fire lily (6) and red ginger (6). Perfect scores on small test samples should not be interpreted as guaranteed performance on future images.

| Bottom class | F1 | Support | Correct |
|---|---:|---:|---:|
| Sweet pea | 54.55% | 6 | 3 |
| Camellia | 79.45% | 37 | 29 |
| Canterbury bells | 80.00% | 6 | 4 |
| Primula | 80.65% | 33 | 25 |
| Mallow | 82.14% | 29 | 23 |
| Clematis | 82.35% | 29 | 21 |
| Tiger lily | 82.35% | 25 | 21 |
| Japanese anemone | 82.35% | 8 | 7 |
| Gazania | 83.64% | 30 | 23 |
| Windflower | 85.71% | 76 | 63 |
| Daffodil | 85.71% | 28 | 24 |
| Globe-flower | 85.71% | 6 | 6 |
| Magnolia | 86.96% | 35 | 30 |
| Balloon flower | 86.96% | 26 | 20 |
| Pincushion flower | 87.27% | 28 | 24 |

Sweet pea has the lowest F1. Camellia and sweet pea are the only two classes below 80%. Globe-flower demonstrates why recall alone is insufficient: all six true samples were correctly classified, but two other samples were falsely predicted as globe-flower, yielding 75% precision and 85.71% F1. Class support varies substantially, e.g. 6 sweet pea versus 216 wild rose samples. This does not establish training imbalance as the cause of the errors.

### 8.2 Directional confusion pairs

262 errors were distributed across 217 unique directional class pairs (mean 1.21 errors per pair). The top 20 account for 51 errors (19.47%), with the remaining 211 spread over 197 pairs. No individual pair accounts for more than four errors.

| True | Predicted | Count | Share of true class |
|---|---|---:|---:|
| Camellia | Rose | 4 | 10.81% |
| Common dandelion | Daisy | 3 | 1.83% |
| Grape hyacinth | Iris | 3 | 12.50% |
| Common tulip | Rose | 3 | 2.63% |
| Lotus | Water lily | 3 | 7.32% |
| Windflower | Wild geranium | 3 | 3.95% |
| Rose | Wild rose | 3 | 2.24% |
| Primula | Wallflower | 3 | 9.09% |
| Pink primrose | Wild rose | 3 | 3.80% |
| Windflower | Wild rose | 3 | 3.95% |

Other displayed top-20 pairs each contained two errors: petunia → morning glory; windflower → Japanese anemone; gazania → daisy; rose → common tulip; rose → camellia; thorn apple → morning glory; tree poppy → daisy; black-eyed susan → sunflower; poinsettia → bougainvillea; yellow iris → iris. Camellia → rose and rose → camellia together accounted for six errors. Of the 13 windflower errors, three were wild geranium, three wild rose, two Japanese anemone and five other categories. Similarity in morphology, color, petal structure and background variation are possible explanations.

### 8.3 Confidence and potential overconfidence

| Statistic | Correct | Incorrect |
|---|---:|---:|
| Mean maximum class probability | 98.6856% | 82.4125% |
| Median maximum class probability | 100.0000% | 88.9541% |

| Threshold | Number of errors | Share of 262 errors |
|---|---:|---:|
| >= 90% | 126 | 48.09% |
| >= 95% | 105 | 40.08% |
| >= 99% | 66 | 25.19% |

Threshold groups are nested, not disjoint. Correct predictions generally have higher confidence, but incorrect predictions can also be extremely confident. The histogram is density-normalized for each group. The top ten high-confidence errors include cyclamen → common tulip, artichoke → globe thistle, petunia → morning glory, gazania → daisy, windflower → wild rose, iris → yellow iris, common tulip → iris, anthurium → giant white arum lily, windflower → Japanese anemone, and clematis → columbine. Values shown as 100% can reflect rounding/numerical precision. The findings suggest unreliable confidence estimation; a formal calibration assessment (e.g., ECE and reliability diagrams) was not performed. Calibration parameters must be fitted on validation data, never these test errors.

### 8.4 Qualitative examples and annotation limitations

Three grids were generated: 12 randomly selected correct predictions, 12 randomly selected incorrect predictions, and 12 highest-confidence errors (36 displayed entries, potentially overlapping). Random examples use seed 42. Correct examples include dandelion seed heads, yellow iris among foliage, sunflower, small wild geranium flowers and an azalea classified correctly at 51.15% confidence.

Potential visual challenges in incorrect examples include extreme close-ups (tulip, sunflower), insect obstruction (sunflower), small flower regions and complex backgrounds (bougainvillea), similar morphology (rose/camellia, iris/yellow iris, anthurium/giant white arum lily), and variations in color and perspective. Some predicted labels appear visually plausible despite disagreement with dataset labels, notably cyclamen → common tulip, petunia → morning glory, iris → yellow iris, anthurium → giant white arum lily and rose → lotus. These are candidates for expert annotation review, not verified mislabels. No samples were excluded or relabeled, and official metrics remain unchanged.

## 9. Ensemble contract and integrity

The exported probability arrays are float32 with rows in shared manifest order; labels are integer class IDs. Image IDs and labels are exported in exactly the same row order. Both splits passed the local probability shape, finiteness, range, row sum, unique identifier, CSV alignment, label, argmax, confidence and saved-metric checks. The subsequent error analysis also verified the test CSV class names against the exported class order. Validation and test image ID sets were disjoint; this does not independently prove absence of near-duplicate images. Maximum observed probability row-sum error on each split: 2.384186e-07.

| Split | Probability shape | Label shape | ID count | Integrity |
|---|---|---|---:|---|
| Validation | (2548, 104) | (2548,) | 2548 | PASSED |
| Test | (3712, 104) | (3712,) | 3712 | PASSED |

**Sadek:** receive `class_order.json` and `resnet_val_{probabilities.npy,labels.npy,image_ids.json}` first. Align each model by exact image ID (reorder rows if necessary), check identical labels after alignment, compare ordered class names (reorder columns if necessary), and verify normalization before soft voting. Choose ensemble composition and weights using validation only. Freeze the configuration before accessing/using test probabilities and labels for final ensemble evaluation. Standalone ResNet test evaluation is complete; the ensemble freeze and cross-model alignment have not been independently confirmed in this record.

## 10. Integration instructions (Toqa)

Use `best_model.pt`, `best.json`, `ensemble_handoff/class_order.json`, the run-specific `extended_config.json`, and the shared preprocessing implementation. The checkpoint is a dictionary containing model state under `model`, architecture, dropout and selected-epoch metadata; it is not a standalone serialized module. Recreate the head exactly, then load the state dictionary. No ImageNet download is necessary at inference time. Use only trusted checkpoint files.

```python
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torchvision import models
from PIL import Image

repo = Path.cwd()  # Run from Image-Classification-System
root = repo / "Shared_Data_Pipeline"
out = repo / "Zenab_ResNet" / "results" / "resnet_notebook"
sys.path.insert(0, str(root / "shared"))
from transforms import build_transform

class_names = json.loads((out / "ensemble_handoff/class_order.json").read_text())
assert len(class_names) == 104
checkpoint = torch.load(out / "best_model.pt", map_location="cpu", weights_only=True)
assert checkpoint["arch"] == "resnet50" and checkpoint["epoch"] == 24
model = models.resnet50(weights=None)
model.fc = nn.Sequential(nn.Dropout(checkpoint["dropout"]), nn.Linear(2048, 104))
model.load_state_dict(checkpoint["model"], strict=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device).eval()
preprocess = build_transform("test", augment=False, normalization="imagenet")

def predict_image(image_path):
    with Image.open(image_path) as image:
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = model(x).float().softmax(dim=1)[0].cpu()
    index = int(probs.argmax())
    return {"class_id": index, "class_name": class_names[index],
            "confidence": float(probs[index]), "probabilities": probs.tolist()}
```

This integration example follows the inspected original notebook and shared transform source; it has not been executed against Zenab's local final model in this chat. The receiving team should smoke-test it on its own environment without changing the checkpoint. Confidence is not calibrated.

## 11. Output inventory

All paths below are relative to `Zenab_ResNet/results/resnet_notebook/`. The local verification reported 35 required files and 24 figures, plus a verification report and summary generated by that check. Keep the complete local run histories and 87 checkpoints for reproducibility; only the selected model needs to be transferred for inference. The root `training_config.json` is the initial configuration, not the complete extended-run specification.

```text
best.json
best_model.pt
training_config.json
experiment_log.csv
run_comparison.csv
regularization_diagnostics.csv
validation_metrics.json
test_metrics.json
val_predictions.csv
test_predictions.csv
final_deliverables_report.csv
final_deliverables_summary.json
runs/
  lr0.0001_do0/
  lr0.0001_do0.3/
  lr0.0003_do0/
  lr0.0003_do0.3/
  extended_lr0.0003_do0.3/
    extended_config.json
    epoch_24.pt
  regularized_resnet50_v1/
    regularization_config.json
  mixup_resnet50_v1/
    mixup_config.json
ensemble_handoff/
  class_order.json
  resnet_val_image_ids.json
  resnet_val_labels.npy
  resnet_val_probabilities.npy
  resnet_test_image_ids.json
  resnet_test_labels.npy
  resnet_test_probabilities.npy
  ensemble_integrity_report.csv
  NOTES.txt
error_analysis/
  test_confusion_matrix.csv
  test_confusion_matrix_normalized.csv
  test_classification_report.csv
  test_per_class_metrics.csv
  test_overall_metrics.json
  top_15_classes.csv
  bottom_15_classes.csv
  class_performance_summary.json
  all_confused_class_pairs.csv
  top_20_confused_class_pairs.csv
  confidence_analysis.json
  all_incorrect_predictions.csv
  high_confidence_errors_95.csv
  correct_prediction_examples.csv
  incorrect_prediction_examples.csv
  highest_confidence_error_examples.csv
figures/
  lr0.0001_do0_training_curves.png
  lr0.0001_do0.3_training_curves.png
  lr0.0003_do0_training_curves.png
  lr0.0003_do0.3_training_curves.png
  extended_lr0.0003_do0.3_training_curves.png
  regularized_resnet50_v1_training_curves.png
  mixup_resnet50_v1_training_curves.png
  all_experiments_validation_accuracy.png
  all_experiments_validation_loss.png
  best_validation_accuracy_comparison.png
  best_checkpoint_validation_loss.png
  generalization_accuracy_comparison.png
  generalization_gap_comparison.png
  validation_macro_f1_comparison.png
  diagnostic_validation_loss.png
  test_confusion_matrix.png
  test_confusion_matrix_normalized.png
  top_15_class_f1_scores.png
  bottom_15_class_f1_scores.png
  top_15_confused_class_pairs.png
  prediction_confidence_distribution.png
  correct_prediction_examples.png
  incorrect_prediction_examples.png
  highest_confidence_error_examples.png
```

Each run retains its history and per-epoch weights. Prediction CSV schema: `image_id, true_id, pred_id, true_name, pred_name, confidence, correct`. The final verification summary reported `checkpoint_integrity: PASSED`, `verification: PASSED`, and the SHA-256 shown in Section 7. A recipient can independently verify the copied model in PowerShell using `Get-FileHash .\Zenab_ResNet\results\resnet_notebook\best_model.pt -Algorithm SHA256`.

## 12. Notebook usage and reproducibility

The locally updated notebook contains environment setup, data verification, architecture, training functions, experiments 1–7, controlled diagnostics, final selection, 15 training/diagnostic plots, validation/test evaluation, ensemble integrity verification, error analysis and final deliverable checks. Open from the repository root or a descendant directory. Preserve the original dataset manifests, config files and checkpoints. The existing final test metrics are reporting-only; do not retrain or rerun hyperparameter search based on them. For reviewing results, prefer saved CSV/JSON files and analysis cells over additional training. The saved notebook outputs reflect the original training location; source paths were subsequently updated for the new repository structure.

## 13. Limitations and future work

A measurable generalization gap persisted despite multiple regularization strategies. High-confidence errors indicate potential calibration problems. Underrepresented test classes have less stable class-level estimates, and some image annotations merit expert review. Visually similar flower classes, background clutter, scale, viewpoint, obstruction and image quality may contribute to errors. Further work could explore expert label verification, additional independent data for underrepresented classes, stronger fine-grained feature learning, and formal calibration assessment with validation-fitted temperature scaling. Any future tuning informed by current test observations requires a new independent test set for unbiased final assessment. No claim is made that all limitations have been solved.

## 14. Completion and handoff status

Standalone ResNet50: training, tuning, regularization investigations, selection, validation, independent testing, error analysis, local integrity checks and final deliverable verification complete. The final README is prepared from the reported results. Actual file transfer, cross-model alignment, ensemble selection and deployment integration remain the responsibility of the team and have not been verified here.

**Verification scope:** The completed notebook snapshot and shared implementation were inspected; the post-relocation source changes, local file counts, and runtime checks are based on the contributor's terminal output. The exported model checksum matched after copying. The 170 main-result files include 88 `.pt` files (87 epoch checkpoints and the exported model) and 29 PNG files, of which 24 were the required final visualizations. The preliminary and smoke directories contain 6 and 7 files, respectively. Git LFS tracks `.pt` within this component. Remote storage/bandwidth capacity and the final GitHub push are not yet verified.

## 15. Figures and report

![Validation accuracy across experiments](results/resnet_notebook/figures/all_experiments_validation_accuracy.png)

![Generalization gap](results/resnet_notebook/figures/generalization_gap_comparison.png)

![Normalized confusion matrix](results/resnet_notebook/figures/test_confusion_matrix_normalized.png)

See [Technical report](reports/Zenab_ResNet_Technical_Report.pdf) for the condensed experimental analysis. Full tables and all plots are retained in the results directory.
## Checkpoint Storage

All 87 training checkpoints from the seven main experiments,
along with the preliminary and smoke-test checkpoints,
are retained locally.

To reduce Git LFS storage usage, the repository includes
only the best checkpoint from each main experiment
and the final exported model.

All experiment histories, configurations, evaluation results,
figures, and ensemble files are included.

Notebook cells that verify every epoch checkpoint require
the complete local checkpoint archive.


---

## Appendix 6: Toqa — GoogLeNet

Source: `README(20261216-194756).md`

# GoogLeNet – Flower Image Classification

## 1. Overview

This module implements GoogLeNet (Inception v1) using transfer learning for the 104-class flower image classification task.

The model is part of the team project **Image Classification System**, based on the university-provided Petals to the Metal dataset.

## 2. Model Architecture

- Architecture: GoogLeNet (Inception v1)
- Pretrained weights: ImageNet
- Number of output classes: 104
- Input image size: 224 × 224
- Normalization: ImageNet mean and standard deviation
- Auxiliary classifiers: AuxLogits1 and AuxLogits2

The training objective combines the main classifier loss with auxiliary classifier losses.

## 3. Training Experiments

The following experiments were conducted:

| Experiment | Learning Rate | Augmentation | Best Validation Accuracy |
|---|---:|---|---:|
| Frozen Baseline | 0.001 | No | 73.08% |
| Fine-tuning 1 | 0.0001 | No | 81.87% |
| Fine-tuning 2 | 0.00001 | No | 77.98% |
| Fine-tuning 3 | 0.0001 | Yes | 80.57% |

The selected configuration was Fine-tuning 1, based on validation performance.

## 4. Final Test Results

The selected model was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Accuracy | 82.73% |
| Macro Precision | 83.29% |
| Macro Recall | 79.36% |
| Macro F1-score | 80.46% |
| Average Inference Time | 3.3813 ms/image |

Test evaluation was performed after model selection and was not used to tune hyperparameters.

## 5. Error Analysis

The evaluation includes:

- Confusion matrix
- Correct prediction examples
- Incorrect prediction examples
- Per-class performance
- Most confused class pairs

Results are available in the `results/` directory.

## 6. Project Structure

```text
Toqa_GoogLeNet/
├── checkpoints/
├── configs/
├── models/
├── notebooks/
├── results/
│   ├── figures/
│   ├── logs/
│   └── predictions/
├── data_loader.py
├── training_utils.py
├── train.py
├── train_finetune.py
├── evaluate.py
├── error_analysis.py
├── MODEL_DOWNLOAD.md
├── requirements.txt
└── README.md
```

## 7. Model Checkpoint

The selected checkpoint is hosted externally because of GitHub's file-size limitations.

See [MODEL_DOWNLOAD.md](MODEL_DOWNLOAD.md) for the download link and installation instructions.

Expected checkpoint location:

`checkpoints/finetuning/lr_1e-04/best_model.pth`

## 8. Installation

Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

Install a compatible PyTorch and torchvision version separately according to your hardware and CUDA setup.

## 9. Running the Project

Train the frozen baseline:

```bash
python train.py
```

Run fine-tuning:

```bash
python train_finetune.py
```

Evaluate the selected model:

```bash
python evaluate.py
```

Run error analysis:

```bash
python error_analysis.py
```

## 10. Team Integration

This module is part of the shared team repository.

It uses the common dataset split, class mappings, and shared data pipeline to maintain consistency across team experiments.



---

## Appendix 7: Basmala_VGG/results/VGG_Complete_v1/final_analysis/ensemble_handoff/README.md

# VGG16 Ensemble Handoff - Basmala

Selected model: EXP01 Baseline
Best epoch: 32
Number of classes: 104

## Files

- Validation probabilities: 2548 x 104
- Test probabilities: 3712 x 104
- Official class mapping
- Model metadata and checkpoint reference

## Integration Rules

1. Align all model predictions using image_id.
2. Verify identical true labels across models.
3. Verify identical class order from 0 to 103.
4. Use validation predictions to select ensemble weights.
5. Use test predictions only for final evaluation.
6. Do not tune model or ensemble settings on test results.

The probabilities are softmax outputs.
The NPZ files preserve the complete probability matrices.
The CSV files contain the same probabilities for easy integration.

## Model Selection

The VGG16 checkpoint was selected exclusively using
validation Macro F1 before test evaluation.

---

## Appendix 8: Toqa_GoogLeNet/MODEL_DOWNLOAD.md

# GoogLeNet Model Checkpoint

The trained GoogLeNet model checkpoint is hosted on Google Drive because its file size exceeds GitHub's standard file upload limit.

## Download

**Checkpoint:** `best_model.pth`

**Google Drive Link:** (https://drive.google.com/drive/folders/1IPE6hdVwcafUp_DFIfaF7vtDQKDMcvkT?usp=sharing)

## Installation

1. Download `best_model.pth` from Google Drive.
2. Place it in the following directory:

```text
Toqa_GoogLeNet/
└── checkpoints/
    └── finetuning/
        └── lr_1e-04/
            └── best_model.pth
```

3. Run the evaluation script using the provided configuration.

## Model Selection

This checkpoint corresponds to the selected fine-tuning experiment:

- Architecture: GoogLeNet
- Learning Rate: 0.0001
- Data Augmentation: Disabled
- Best Validation Accuracy: 81.87%
- Best Validation Loss: 0.7230


---

## Appendix 9: Toqa_GoogLeNet/results/logs/RECOVERY_NOTE.md

# Training Logs Recovery

These CSV files were reconstructed from the original recorded
training console outputs.

All reported losses, accuracies, learning rates, and epoch
durations were transcribed from the completed experiments.

Values retain the precision displayed in the original console.

The train_main_loss field is intentionally empty because its
values were not available in the recorded console outputs.

No experiments were rerun, and no missing values were fabricated.
Existing CSV files, if present, were preserved.
