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
