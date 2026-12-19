# Flora AI — Flower Image Classification


A reproducible, closed-set image classification system for 104 flower species/categories, comparing a CNN trained from scratch, three ImageNet-pretrained CNNs, a zero-shot vision-language model, and CNN soft-voting ensembles. The project also includes **Flora AI**, a Streamlit demonstration for interactive classification.

## Project resources

- [GitHub repository](https://github.com/AhmedSadek9/Image-Classification-System)
- **[Download external model checkpoints — Google Drive](https://drive.google.com/drive/folders/1cr0HzPRtvwYdC4kmJBP_894VfqwMjbVT?usp=sharing)** — checkpoint files not uploaded to GitHub are provided through this submission folder.
- [University dataset](https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e?usp=sharing)
- [Qwen3-VL-2B-Instruct pretrained model](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- **Final Technical Report:** `Petals_to_the_Metal_Final_Technical_Report` (accompanying submission document), containing detailed experiments, learning curves, confusion matrices, architecture descriptions, resource analysis and references.

## Contents

- [Results](#results)
- [Dataset and experimental protocol](#dataset-and-experimental-protocol)
- [Models and experiments](#models-and-experiments)
- [Ensemble methodology](#ensemble-methodology)
- [Inference benchmark](#inference-benchmark)
- [Repository structure](#repository-structure)
- [Setup and reproduction](#setup-and-reproduction)
- [Flora AI demonstration](#flora-ai-demonstration)
- [Checkpoint availability](#checkpoint-availability)
- [Limitations](#limitations)
- [Team](#team)

## Results

All classification metrics are percentages. Results below use the original selected models and held-out evaluation records.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 | Test macro precision | Test macro recall |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 82.46 | 81.40 | 82.22 | 80.17 | 83.22 | 79.08 |
| VGG16 | 88.85 | 87.96 | 88.85 | 87.57 | 90.03 | 86.61 |
| ResNet50 | 91.56 | 89.85 | 92.94 | 93.03 | 94.00 | 92.52 |
| GoogLeNet | 81.87 | 80.01 | 82.73 | 80.46 | 83.29 | 79.36 |
| Qwen3-VL | 52.08 | 31.70 | 52.99 | 32.48 | 41.19 | 39.19 |
| Equal soft voting | 91.68 | 90.83 | 92.67 | 92.77 | 93.95 | 92.11 |
| **Weighted ensemble** | **91.92** | **91.10** | **93.08** | **93.59** | **94.63** | **93.02** |

ResNet50 is the strongest individual model. The weighted ensemble achieves the highest observed test accuracy and macro F1, correctly classifying 3,455 of 3,712 images. Its gain over ResNet50 is five additional correct predictions (0.1347 percentage points), at greater inference cost.

## Dataset and experimental protocol

The university dataset originally contains 16,465 RGB PNG images (192 × 192 pixels). Fourteen training-side exact duplicate copies were excluded while preserving the official test membership.

| Partition | Images | Purpose |
|---|---:|---|
| Training | 10,191 | Parameter optimization |
| Validation | 2,548 | Checkpoint, prompt and ensemble-weight selection |
| Test | 3,712 | Final evaluation |
| **Total** | **16,451** | **104 canonical classes** |

The shared pipeline (v0.6.0) uses a fixed stratified split with seed 42, stable image IDs, numeric class mappings and saved split indices. Seven contract fingerprints and eight pipeline verification checks passed. No recorded exact cross-split ID or pixel-hash overlap remained; near-duplicates were not assessed. Training class support ranges from 14 to 625 images, motivating macro F1 alongside accuracy.

```mermaid
flowchart TD
    A[University dataset] --> B[Integrity and duplicate audit]
    B --> C[Frozen manifests and class mapping]
    C --> D[Training and validation]
    D --> E[Four CNNs and Qwen prompt selection]
    E --> F[Validation-selected CNN voting weights]
    C --> G[Official held-out test set]
    E --> H[Final evaluation]
    F --> H
    G --> H
    H --> I[Metrics, error analysis and benchmark]
```

CNN preprocessing uses ImageNet normalization, with 160 × 160 inputs for Custom CNN and 224 × 224 for transfer-learning CNNs. Random augmentation is restricted to training. Qwen uses its own processor. Test data is not used for model or ensemble-weight selection.

## Models and experiments

| Model | Approach | Experimental variables | Selection criterion |
|---|---|---|---|
| Custom CNN | Five convolutional blocks, global average pooling, dropout, 104-class head; random initialization | Augmentation, learning rate, dropout; five 30-epoch runs | Validation macro F1 |
| VGG16 | ImageNet V1; frozen classifier training followed by Block 5 fine-tuning | Learning rate and dropout; pilot and three official staged configurations | Validation macro F1 |
| ResNet50 | ImageNet V2; frozen head followed by layer4 fine-tuning | Learning rate, dropout, regularization, extended training and MixUp | Validation accuracy |
| GoogLeNet | ImageNet V1; frozen heads followed by inception5a/5b fine-tuning, auxiliary losses | Learning rate, augmentation and controlled weight decay | Validation accuracy |
| Qwen3-VL | Zero-shot generation with canonical label parsing; 4-bit NF4 | Basic versus class-constrained prompts | Validation accuracy, then macro F1 and invalid count |

Selected CNN checkpoints: Custom CNN R3 epoch 28; VGG16 EXP01 fine-tuning epoch 32; ResNet50 extended run epoch 24; original GoogLeNet fine-tuning LR 1e-4 epoch 5.

### Supplemental GoogLeNet study

A separate controlled study compared weight decay values of 1e-4 and 1e-3 using the same newly trained frozen baseline, split, seed and learning rate. Validation accuracy changed from 81.9074% to 81.9859%. The study used training and validation only and did not replace the original selected checkpoint or alter reported test results.

### Qwen3-VL zero-shot evaluation

Checkpoint: `Qwen/Qwen3-VL-2B-Instruct`, revision `89644892e4d85e24eaac8bacfd4f463576704203`.

| Prompt | Validation accuracy | Validation macro F1 | Invalid outputs |
|---|---:|---:|---:|
| Basic | 35.56% | 24.51% | 1,207 / 2,548 |
| Class-constrained | 52.08% | 31.70% | 4 / 2,548 |

The constrained prompt was selected before test evaluation. Eight of 3,712 test outputs were invalid and counted as incorrect. NF4 quantization enabled inference on a 4 GiB GPU; Qwen was not fine-tuned or included in CNN voting.

## Ensemble methodology

Probability vectors are aligned by image ID and canonical class index. Equal voting averages the four CNN distributions. Weighted voting searches nonnegative weights summing to one in increments of 0.05, using validation macro F1 followed by accuracy.

| Custom CNN | VGG16 | ResNet50 | GoogLeNet |
|---:|---:|---:|---:|
| 0.35 | 0.25 | 0.30 | 0.10 |

The final prediction is the class with the largest weighted probability. The ensemble corrected 45 ResNet50 errors and introduced 40 new errors. The observed gain is modest and is not a claim of statistical significance.

## Inference benchmark

Controlled benchmark: NVIDIA RTX 4050 Laptop GPU, FP32, batch size 16, ten warm-up iterations, all 3,712 test images.

| Model | Parameters | Compute (ms/image) | Wall (ms/image) |
|---|---:|---:|---:|
| Custom CNN | 4,767,560 | 2.3985 | 11.2406 |
| VGG16 | 14,768,040 | 4.8721 | 12.1110 |
| ResNet50 | 23,721,128 | 2.4544 | 7.1853 |
| GoogLeNet | 10,249,688 | 2.1207 | 6.9048 |
| Weighted ensemble | 53,506,416 | 8.8583 | 17.7597 |

Compute excludes loading and host transfers; wall includes the data pipeline and transfers, excluding model loading and warm-up. GoogLeNet has the lowest measured CNN latency. The ensemble uses approximately 3.61× ResNet50 compute time. Qwen's separately recorded 1.1038 s/image includes generation on an RTX 2050 and is not a controlled comparison. The Custom CNN benchmark accuracy (82.2468%) differs from its original evaluation by one correct prediction; the cause is unverified and both records are retained.

## Repository structure

Key project modules and their responsibilities (local submission layout):

```text
Image-Classification-System/
├── Shared_Data_Pipeline/       # Audits, manifests, mappings and loaders
├── Sadek_Custum CNN/           # Scratch CNN and experiments
├── Basmala_VGG/                # VGG16 transfer learning
├── Zenab_ResNet/               # ResNet50 experiments
├── Toqa_GoogLeNet/             # GoogLeNet and supplemental study
├── Hana_QwenVL/                # Zero-shot evaluation
├── CNN_Ensemble/              # Probability fusion and benchmark
├── Final_Comparison/          # Cross-model analysis
├── Flower_GUI_V2/             # Flora AI demonstration
└── README.md
```

Module-specific notebooks, requirements, training histories, configurations, prediction exports and figures provide the detailed experimental evidence. Large checkpoint archives are distributed separately through the Drive link above.

## Setup and reproduction

Clone the repository:

```powershell
git clone https://github.com/AhmedSadek9/Image-Classification-System.git
cd Image-Classification-System
```

Create an isolated Python 3.11 environment and install the relevant module requirements. Use a PyTorch build compatible with your GPU and driver. The recorded CNN integration environment uses Python 3.11.9, PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. Qwen uses a separate environment (PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 4.57.3, accelerate 1.13.0 and bitsandbytes 0.49.2). The combined dependency union is not a verified installation recipe.

1. Download and extract the university dataset. Preserve `data/raw/Classes.txt`, `data/raw/train/<numeric_id>/` and `data/raw/test/<numeric_id>/` under the shared pipeline's expected data root.
2. Use the existing shared manifests, class mappings and indices; verify paths and fingerprints. Do not regenerate the final split.
3. Download the required weights from the external checkpoint folder and restore them to the paths expected by each module. Git LFS pointers alone are not usable model weights.
4. Review the individual notebooks and saved results. VGG training uses Colab/Drive paths; adapt these only in a separate local copy if needed.
5. Use `CNN_Ensemble/notebooks/CNN_Ensemble.ipynb` for probability fusion and `Final_Comparison/notebooks/Final_Model_Comparison_Updated.ipynb` for comparison. Review `Toqa_GoogLeNet/notebooks/GoogLeNet_Complete_Updated.ipynb` for the supplemental study.
6. For deliberate retraining, use a separate output directory and preserve original artifacts. Running every training cell is not necessary to review the submitted results.

## Flora AI demonstration

Flora AI provides live inference for Custom CNN, VGG16, ResNet50, GoogLeNet and the weighted ensemble. It includes image exploration, batch prediction, model results, a saved Qwen evaluation viewer and system checks. Qwen results in the interface are saved predictions, not live generation.

After restoring the selected CNN checkpoints and installing the application dependencies in the working CNN environment, run from the project root:

```powershell
python ".\Flower_GUI_V2\smoke_test.py"
cd ".\Flower_GUI_V2"
python -m streamlit run app.py --server.port 8502
```

Open `http://localhost:8502`. The 18 December smoke test strictly loaded all four selected CNNs on CUDA and produced valid 104-class probability vectors. The interface is a functional demonstration, not an additional held-out evaluation.

## Checkpoint availability

**[External checkpoint submission folder](https://drive.google.com/drive/folders/1cr0HzPRtvwYdC4kmJBP_894VfqwMjbVT?usp=sharing)**

The final selected CNN checkpoints were strictly loaded during the recorded benchmark and GUI checks. The latest technical report documents the following archive evidence:

| Model | Recorded checkpoint evidence |
|---|---|
| Custom CNN | 150 main epoch checkpoints and five run-specific best checkpoints locally counted |
| VGG16 | Selected best checkpoint verified; complete epoch archive not independently verified |
| ResNet50 | 94 actual-sized files recovered externally, including 87 main epoch checkpoints; seven former LFS targets matched hashes |
| GoogLeNet | 24/24 original checkpoint files recovered and CPU-deserialized; 21 supplemental checkpoint/state files verified by name and size |
| Qwen3-VL | Public pretrained checkpoint identified by model ID and revision; no task-specific trained weights |

The external folder is the submission location supplied by the team. Its current remote permissions and complete file inventory have not been independently verified in this README revision.

## Limitations

- The classifier assumes one of the 104 known categories; the CNNs do not reject out-of-distribution inputs.
- Class imbalance, visually similar flowers and limited minority-class support affect evaluation. Near-duplicate leakage was not assessed.
- Single-seed experiments do not establish statistical significance. Confidence scores are not calibrated botanical guarantees.
- Qwen timing and CNN timing have different hardware and measurement scopes. No CNN pruning, distillation or post-training quantization experiment was performed.
- A fresh-environment full rerun and complete external archive verification are not claimed. The final report preserves the detailed audit evidence and remaining verification limitations.

## Team

| Member | Responsibilities |
|---|---|
| Hana | Shared data pipeline, data quality audit and Qwen-VL |
| Sadek | Dataset exploration, Custom CNN and CNN ensemble |
| Basmala | VGG16 transfer learning and evaluation |
| Zenab | ResNet50 experiments and evaluation |
| Toqa | GoogLeNet, supplemental experiments and submission coordination |


