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
