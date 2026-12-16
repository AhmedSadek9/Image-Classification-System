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