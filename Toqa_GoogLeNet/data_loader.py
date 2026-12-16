
import sys
from pathlib import Path

import torch

# ==================================================
# Project Directories
# ==================================================

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

SHARED_PIPELINE = PROJECT_ROOT / "Shared_Data_Pipeline"

# Allow importing shared pipeline modules
sys.path.insert(0, str(SHARED_PIPELINE / "shared"))

from dataloaders import make_loader, seed_everything


# ==================================================
# Common DataLoader Arguments
# ==================================================

def get_common_args(batch_size=16):

    return {
        "project_root": SHARED_PIPELINE,
        "batch_size": batch_size,
        "normalization": "imagenet",
        "image_size": 224,
        "seed": 42,
        "num_workers": 0,
        "pin_memory": torch.cuda.is_available(),
        "return_image_id": True,
    }


# ==================================================
# Training and Validation Loaders
# ==================================================

def get_data_loaders(batch_size=16, augment=False):

    seed_everything(42)

    common_args = get_common_args(batch_size)

    train_loader = make_loader(
        split="train",
        augment=augment,
        **common_args
    )

    val_loader = make_loader(
        split="val",
        augment=False,
        **common_args
    )

    return train_loader, val_loader


# ==================================================
# Test Loader
# ==================================================

def get_test_loader(batch_size=16):

    seed_everything(42)

    common_args = get_common_args(batch_size)

    test_loader = make_loader(
        split="test",
        augment=False,
        **common_args
    )

    return test_loader


# ==================================================
# Test
# ==================================================

if __name__ == "__main__":

    train_loader, val_loader = get_data_loaders()

    test_loader = get_test_loader()

    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    images, labels, image_ids = next(iter(test_loader))

    print("\nTest Batch:")
    print("Images shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Image IDs count:", len(image_ids))
    print(
        "Label range:",
        labels.min().item(),
        "to",
        labels.max().item()
    )

    print("CUDA available:", torch.cuda.is_available())
