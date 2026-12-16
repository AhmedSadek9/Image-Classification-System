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
