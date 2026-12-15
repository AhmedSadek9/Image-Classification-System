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
