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
