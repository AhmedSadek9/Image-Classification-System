
from pathlib import Path
import shutil
import zipfile
import csv

SOURCE = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE.parent

PACKAGE = SOURCE / "GoogLeNet_Submission"
ZIP_PATH = SOURCE / "GoogLeNet_Submission.zip"

SHARED_SOURCE = PROJECT_ROOT / "Shared_Data_Pipeline"

# Files and folders to include from GoogLeNet
ITEMS_TO_COPY = [
    "models",
    "configs",
    "checkpoints",
    "results",
    "data_loader.py",
    "training_utils.py",
    "train.py",
    "train_finetune.py",
    "evaluate.py",
    "error_analysis.py",
]

# Experiment comparison data
EXPERIMENTS = [
    ["Frozen Baseline", "", "No", 73.08, 1.0639],
    ["Fine-tuning LR 1e-4", "0.0001", "No", 81.87, 0.7230],
    ["Fine-tuning LR 1e-5", "0.00001", "No", 77.98, 0.8403],
    ["Fine-tuning LR 1e-4 + Augmentation", "0.0001", "Yes", 80.57, 0.7429],
]

def copy_item(source, destination):
    if not source.exists():
        print(f"[WARNING] Missing: {source.name}")
        return

    if source.is_dir():
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(
                "__pycache__", ".ipynb_checkpoints"
            )
        )
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

def write_comparison():
    path = PACKAGE / "experiment_comparison.csv"

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Experiment",
            "Learning Rate",
            "Augmentation",
            "Best Validation Accuracy (%)",
            "Best Validation Loss"
        ])
        writer.writerows(EXPERIMENTS)

def write_requirements():
    content = """torch
torchvision
numpy
pandas
matplotlib
Pillow
scikit-learn
"""

    (PACKAGE / "requirements.txt").write_text(
        content, encoding="utf-8"
    )

def write_readme():
    content = """# GoogLeNet Flower Classification

## Project Overview

Image classification using GoogLeNet (Inception v1)
on the 104-class flower classification dataset.

## Dataset

The project uses the Shared Data Pipeline.

Expected dataset structure:

Shared_Data_Pipeline/
    data/raw/
        Classes.txt
        train/
        test/

The raw images are not included in this package.
Obtain the original dataset and place it in the
structure described in Shared_Data_Pipeline/README.md.

Do not regenerate the shared train/validation/test splits.

## Model Configuration

- Architecture: GoogLeNet (Inception v1)
- Number of classes: 104
- Input size: 224 x 224
- Pretrained weights: ImageNet
- Normalization: ImageNet mean and standard deviation
- Optimizer: Adam
- Weight decay: 0.0001
- Batch size: 16
- Random seed: 42

## Experiments

Four experiments were conducted:

1. Frozen backbone baseline.
2. Fine-tuning with learning rate 1e-4.
3. Fine-tuning with learning rate 1e-5.
4. Fine-tuning with learning rate 1e-4 and augmentation.

The selected model was fine-tuned with learning rate 1e-4
without augmentation, based on validation performance.

## Final Test Results

- Accuracy: 82.73%
- Macro Precision: 83.29%
- Macro Recall: 79.36%
- Macro F1-score: 80.46%
- Test images: 3,712
- Average inference time: 3.3813 ms/image

The test set was used only for final evaluation.

## Installation

Create and activate a virtual environment, then run:

    python -m pip install -r requirements.txt

## Running

Open a terminal in the Toqa_GoogLeNet directory.

Train frozen baseline:

    python train.py

Run fine-tuning experiments:

    python train_finetune.py

Evaluate the selected model:

    python evaluate.py

Run error analysis:

    python error_analysis.py

## Important

The checkpoints, logs, predictions, and figures are included
for experiment reproducibility and result inspection.

The shared pipeline and its manifests should remain unchanged.
"""

    (PACKAGE / "README.md").write_text(
        content, encoding="utf-8"
    )

def make_zip():
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(
        ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for file in PACKAGE.rglob("*"):
            if file.is_file():
                archive.write(
                    file,
                    file.relative_to(PACKAGE.parent)
                )

def main():
    print("=" * 60)
    print("Building GoogLeNet Submission Package")
    print("=" * 60)

    if not SHARED_SOURCE.exists():
        raise FileNotFoundError(
            f"Shared pipeline not found: {SHARED_SOURCE}"
        )

    if PACKAGE.exists():
        raise FileExistsError(
            f"{PACKAGE} already exists. "
            "Rename or move it before rebuilding."
        )

    required_model = (
        SOURCE / "checkpoints" / "finetuning" /
        "lr_1e-04" / "best_model.pth"
    )

    if not required_model.exists():
        raise FileNotFoundError(
            "Selected best model checkpoint is missing."
        )

    # Estimate required space before copying.
    source_items = [
        SOURCE / item for item in ITEMS_TO_COPY
        if (SOURCE / item).exists()
    ]

    shared_items = [
        SHARED_SOURCE / "shared",
        SHARED_SOURCE / "README.md",
        SHARED_SOURCE / "requirements.txt",
    ]

    estimated_size = sum(
        p.stat().st_size if p.is_file() else
        sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        for p in source_items + shared_items
    )

    free_space = shutil.disk_usage(SOURCE).free

    print(f"Estimated package size: {estimated_size / 1e9:.2f} GB")
    print(f"Free disk space: {free_space / 1e9:.2f} GB")

    if free_space < estimated_size * 2.2:
        raise RuntimeError(
            "Not enough free disk space for package and ZIP. "
            "Free some space before continuing."
        )

    PACKAGE.mkdir(parents=True)

    # Copy GoogLeNet files.
    model_folder = PACKAGE / "Toqa_GoogLeNet"

    for item in ITEMS_TO_COPY:
        copy_item(
            SOURCE / item,
            model_folder / item
        )

    # Copy shared pipeline code and manifests only.
    shared_folder = PACKAGE / "Shared_Data_Pipeline"

    for item in [
        "shared",
        "README.md",
        "requirements.txt",
    ]:
        copy_item(
            SHARED_SOURCE / item,
            shared_folder / item
        )

    write_comparison()
    write_requirements()
    write_readme()

    print("\nCreating ZIP archive...")
    make_zip()

    package_size = sum(
        f.stat().st_size for f in PACKAGE.rglob("*") if f.is_file()
    )

    print("\n" + "=" * 60)
    print("SUBMISSION PACKAGE CREATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Folder: {PACKAGE}")
    print(f"ZIP: {ZIP_PATH}")
    print(f"Package size: {package_size / 1e9:.2f} GB")
    print(f"ZIP size: {ZIP_PATH.stat().st_size / 1e9:.2f} GB")

if __name__ == "__main__":
    main()
