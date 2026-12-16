
import sys
from pathlib import Path

import torch
import torch.nn as nn

from resnet_experiments import build_model, configure_stage

ROOT = Path(__file__).resolve().parents[2] / "Shared_Data_Pipeline"
sys.path.insert(0, str(ROOT / "shared"))

from dataloaders import make_loader, seed_everything

# Reproducibility
seed_everything(42)

# Select GPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Load pretrained ResNet50
print("\nLoading pretrained ResNet50...")

model = build_model(
    arch="resnet50",
    dropout=0.0,
    pretrained=True
).to(device)

print("Model loaded successfully")
print("Classification head:")
print(model.fc)

# Stage 1: Frozen backbone
trainable = configure_stage(model, "head")

print("\nSTAGE 1: FROZEN BACKBONE")
print("Trainable modules:", trainable)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total parameters:", total_params)
print("Trainable parameters:", trainable_params)
print("Frozen parameters:", total_params - trainable_params)

# Stage 2: Fine-tuning
trainable = configure_stage(model, "finetune")

print("\nSTAGE 2: FINE-TUNING")
print("Trainable modules:", trainable)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", trainable_params)
print("Frozen parameters:", total_params - trainable_params)

# Load real validation images
loader = make_loader(
    ROOT,
    "val",
    batch_size=2,
    augment=False,
    normalization="imagenet",
    num_workers=0
)

images, labels, image_ids = next(iter(loader))

images = images.to(device)
labels = labels.to(device)

# Forward pass without training
model.eval()

with torch.no_grad():
    outputs = model(images)

    criterion = nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)

print("\nFORWARD PASS")
print("Input shape:", images.shape)
print("Output shape:", outputs.shape)
print("Expected classes: 104")
print("Loss:", loss.item())

assert outputs.shape == (2, 104)
assert torch.isfinite(outputs).all()
assert torch.isfinite(loss)

print("\nALL MODEL CHECKS PASSED")
