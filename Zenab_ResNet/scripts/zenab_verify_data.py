
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2] / "Shared_Data_Pipeline"

sys.path.insert(0, str(ROOT / "shared"))

from dataset import verify_contract, FlowerDataset
from dataloaders import make_loader, seed_everything

# Verify the frozen shared data contract
config = verify_contract(ROOT / "shared")

print("Shared data contract: PASSED")
print("Random seed:", config["seed"])
print("Number of classes:", config["num_classes"])

# Set the random seed
seed_everything(config["seed"])

# Verify dataset sizes and image paths
for split in ["train", "val", "test"]:
    dataset = FlowerDataset(ROOT, split)

    missing = [
        row["relative_path"]
        for row in dataset.records
        if not (dataset.raw_dir / row["relative_path"]).is_file()
    ]

    print(f"\n{split.upper()}")
    print("Number of images:", len(dataset))
    print("Missing images:", len(missing))

    if missing:
        print("Examples:", missing[:5])
        raise RuntimeError("Missing dataset images")

# Create training and validation loaders
train_loader = make_loader(
    ROOT,
    "train",
    batch_size=16,
    augment=True,
    normalization="imagenet"
)

val_loader = make_loader(
    ROOT,
    "val",
    batch_size=16,
    augment=False,
    normalization="imagenet"
)

# Verify image tensors
images, labels, image_ids = next(iter(train_loader))

print("\nTRAINING BATCH")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)

images, labels, image_ids = next(iter(val_loader))

print("\nVALIDATION BATCH")
print("Image shape:", images.shape)
print("Label shape:", labels.shape)

# Verify GPU
print("\nGPU CHECK")
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    images = images.to("cuda")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Tensor device:", images.device)
else:
    raise RuntimeError("CUDA is not available")

print("\nALL CHECKS PASSED")
