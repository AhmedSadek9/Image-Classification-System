
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.nn.modules.batchnorm import _BatchNorm

from models.googlenet_model import build_googlenet
from data_loader import get_data_loaders

from training_utils import (
    save_checkpoint,
    save_training_state,
    append_epoch_log,
)


# ==================================================
# Configuration
# ==================================================

EPOCHS = 5
BATCH_SIZE = 16

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

AUXILIARY_WEIGHT = 0.3

SEED = 42

# Enable Data Augmentation for this experiment
AUGMENT = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent

BASELINE_CHECKPOINT = (
    BASE_DIR
    / "checkpoints"
    / "frozen_baseline"
    / "best_model.pth"
)

EXPERIMENT_NAME = "lr_1e-04_aug"

CHECKPOINT_DIR = (
    BASE_DIR
    / "checkpoints"
    / "finetuning"
    / EXPERIMENT_NAME
)

LOG_DIR = BASE_DIR / "results" / "logs"

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

LOG_DIR.mkdir(
    parents=True,
    exist_ok=True
)

HISTORY_PATH = (
    LOG_DIR / f"finetune_{EXPERIMENT_NAME}.csv"
)


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed=SEED):

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# Load Frozen Baseline Checkpoint
# ==================================================

def load_baseline_model():

    if not BASELINE_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Baseline checkpoint not found: "
            f"{BASELINE_CHECKPOINT}"
        )

    print("\nLoading Frozen Baseline checkpoint...")

    model = build_googlenet()

    checkpoint = torch.load(
        BASELINE_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("Baseline checkpoint loaded successfully!")

    print(
        "Baseline validation accuracy:",
        f"{checkpoint['val_accuracy']:.4f}"
    )

    return model.to(DEVICE)


# ==================================================
# Freeze / Unfreeze Layers
# ==================================================

def configure_finetuning(model):

    # Freeze all parameters first
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Unfreeze the last two Inception blocks
    for parameter in model.inception5a.parameters():
        parameter.requires_grad = True

    for parameter in model.inception5b.parameters():
        parameter.requires_grad = True

    # Unfreeze main classifier
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    # Unfreeze auxiliary classifiers
    for parameter in model.aux1.parameters():
        parameter.requires_grad = True

    for parameter in model.aux2.parameters():
        parameter.requires_grad = True

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen = sum(
        p.numel()
        for p in model.parameters()
        if not p.requires_grad
    )

    print("\nFine-tuning configuration:")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters: {frozen:,}")

    return model


# ==================================================
# Keep Frozen BatchNorm Statistics Unchanged
# ==================================================

def set_frozen_batchnorm_eval(model):

    for module in model.modules():

        if isinstance(module, _BatchNorm):

            has_trainable_parameters = any(
                parameter.requires_grad
                for parameter in module.parameters(
                    recurse=False
                )
            )

            if not has_trainable_parameters:
                module.eval()


# ==================================================
# Helper: Extract Main Logits
# ==================================================

def get_main_logits(output):

    if hasattr(output, "logits"):
        return output.logits

    return output


# ==================================================
# Training for One Epoch
# ==================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    # Preserve frozen BatchNorm statistics
    set_frozen_batchnorm_eval(model)

    total_loss = 0.0
    total_main_loss = 0.0

    correct = 0
    total = 0

    for images, labels, _ in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)

        # Main and auxiliary outputs
        main_logits = outputs.logits
        aux1_logits = outputs.aux_logits1
        aux2_logits = outputs.aux_logits2

        # Calculate losses
        main_loss = criterion(
            main_logits,
            labels
        )

        aux1_loss = criterion(
            aux1_logits,
            labels
        )

        aux2_loss = criterion(
            aux2_logits,
            labels
        )

        # Combined GoogLeNet loss
        loss = (
            main_loss
            + AUXILIARY_WEIGHT * aux1_loss
            + AUXILIARY_WEIGHT * aux2_loss
        )

        # Backpropagation
        loss.backward()

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_main_loss += (
            main_loss.item() * batch_size
        )

        predictions = main_logits.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += batch_size

    return {
        "total_loss": total_loss / total,
        "main_loss": total_main_loss / total,
        "accuracy": correct / total,
    }


# ==================================================
# Validation
# ==================================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels, _ in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            outputs = model(images)

            logits = get_main_logits(outputs)

            loss = criterion(
                logits,
                labels
            )

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = logits.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


# ==================================================
# Main
# ==================================================

def main():

    set_seed()

    print("=" * 65)
    print("GoogLeNet - Fine-tuning with Data Augmentation")
    print("=" * 65)

    print("Device:", DEVICE)

    print("Learning Rate:", LEARNING_RATE)
    print("Epochs:", EPOCHS)
    print("Batch Size:", BATCH_SIZE)
    print("Data Augmentation:", AUGMENT)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------
    # Load Training and Validation Data
    # --------------------------------------------------

    print("\nLoading datasets...")

    train_loader, val_loader = get_data_loaders(
        batch_size=BATCH_SIZE,
        augment=AUGMENT,
    )

    print(
        "Train samples:",
        len(train_loader.dataset)
    )

    print(
        "Validation samples:",
        len(val_loader.dataset)
    )

    # --------------------------------------------------
    # Load Baseline Model
    # --------------------------------------------------

    model = load_baseline_model()

    model = configure_finetuning(model)

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.CrossEntropyLoss()

    best_val_accuracy = -1.0
    best_val_loss = float("inf")

    # --------------------------------------------------
    # Training Loop
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 45)

        # Training
        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        # Validation
        val_metrics = validate(
            model,
            val_loader,
            criterion,
        )

        epoch_time = time.time() - epoch_start

        train_accuracy = train_metrics["accuracy"]

        val_accuracy = val_metrics["accuracy"]

        val_loss = val_metrics["loss"]

        # --------------------------------------------------
        # Print Results
        # --------------------------------------------------

        print(
            f"Train Loss: "
            f"{train_metrics['total_loss']:.4f} | "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy:.4f}"
        )

        print(
            f"Epoch Time: {epoch_time:.2f} seconds"
        )

        # --------------------------------------------------
        # Track Best Model
        # --------------------------------------------------

        is_best = (
            val_accuracy > best_val_accuracy
            or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
            )
        )

        if is_best:

            best_val_accuracy = val_accuracy
            best_val_loss = val_loss

        # --------------------------------------------------
        # Save Checkpoint After Every Epoch
        # --------------------------------------------------

        epoch_checkpoint = (
            CHECKPOINT_DIR / f"epoch_{epoch:03d}.pth"
        )

        save_checkpoint(
            model=model,
            epoch=epoch,
            val_accuracy=val_accuracy,
            val_loss=val_loss,
            checkpoint_path=epoch_checkpoint,
            best_accuracy=best_val_accuracy,
        )

        print(
            f"Checkpoint saved: {epoch_checkpoint.name}"
        )

        # --------------------------------------------------
        # Save Best Model
        # --------------------------------------------------

        if is_best:

            save_checkpoint(
                model=model,
                epoch=epoch,
                val_accuracy=val_accuracy,
                val_loss=val_loss,
                checkpoint_path=(
                    CHECKPOINT_DIR / "best_model.pth"
                ),
                best_accuracy=best_val_accuracy,
            )

            print("New best model saved!")

        # --------------------------------------------------
        # Save Latest Training State
        # --------------------------------------------------

        save_training_state(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            state_path=(
                CHECKPOINT_DIR / "last_training_state.pth"
            ),
        )

        # --------------------------------------------------
        # Save CSV Log
        # --------------------------------------------------

        append_epoch_log(
            HISTORY_PATH,
            {
                "epoch": epoch,
                "learning_rate": LEARNING_RATE,
                "augmentation": AUGMENT,
                "train_total_loss": train_metrics["total_loss"],
                "train_main_loss": train_metrics["main_loss"],
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "epoch_time_seconds": epoch_time,
            },
        )

    # --------------------------------------------------
    # Final Results
    # --------------------------------------------------

    print("\n" + "=" * 65)

    print("Fine-tuning with Augmentation Completed!")

    print(
        "Best Validation Accuracy:",
        f"{best_val_accuracy:.4f}"
    )

    print(
        "Best Validation Loss:",
        f"{best_val_loss:.4f}"
    )

    print("Checkpoints:", CHECKPOINT_DIR)

    print("Training Log:", HISTORY_PATH)

    if DEVICE.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(
            f"Peak GPU Memory: {peak_memory:.2f} GB"
        )

    print("=" * 65)


if __name__ == "__main__":
    main()
