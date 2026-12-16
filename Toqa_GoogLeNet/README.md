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
