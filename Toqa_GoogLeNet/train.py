
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import Adam

from models.googlenet_model import build_googlenet
from data_loader import get_data_loaders

from training_utils import (
    freeze_backbone,
    save_checkpoint,
    save_training_state,
    append_epoch_log,
)


# ==================================================
# Configuration
# ==================================================

EPOCHS = 5

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

BATCH_SIZE = 16

AUXILIARY_WEIGHT = 0.3

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_DIR = (
    BASE_DIR / "checkpoints" / "frozen_baseline"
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

        # GoogLeNet outputs during training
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

        # Combined loss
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

def validate(
    model,
    loader,
    criterion,
):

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

    print("=" * 60)
    print("GoogLeNet - Frozen Backbone Training")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        torch.cuda.reset_peak_memory_stats()

    # --------------------------------------------------
    # Load Shared Training and Validation Data
    # --------------------------------------------------

    train_loader, val_loader = get_data_loaders(
        batch_size=BATCH_SIZE,
        augment=False,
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
    # Build Pretrained GoogLeNet
    # --------------------------------------------------

    model = build_googlenet().to(DEVICE)

    # Freeze backbone and train classifiers
    model = freeze_backbone(model)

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

    # --------------------------------------------------
    # Best Model Tracking
    # --------------------------------------------------

    best_val_accuracy = -1.0
    best_val_loss = float("inf")

    history_path = (
        LOG_DIR / "frozen_baseline.csv"
    )

    # --------------------------------------------------
    # Training Loop
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.time()

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print("-" * 40)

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
        # Check if Current Epoch is the Best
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
        # Save Best Model Separately
        # --------------------------------------------------

        if is_best:

            best_checkpoint = (
                CHECKPOINT_DIR / "best_model.pth"
            )

            save_checkpoint(
                model=model,
                epoch=epoch,
                val_accuracy=val_accuracy,
                val_loss=val_loss,
                checkpoint_path=best_checkpoint,
                best_accuracy=best_val_accuracy,
            )

            print(
                "New best validation checkpoint saved!"
            )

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
        # Save Experiment Log
        # --------------------------------------------------

        append_epoch_log(
            history_path,
            {
                "epoch": epoch,
                "train_total_loss": train_metrics["total_loss"],
                "train_main_loss": train_metrics["main_loss"],
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "learning_rate": LEARNING_RATE,
                "epoch_time_seconds": epoch_time,
            },
        )

    # --------------------------------------------------
    # Final Results
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print(
        "Frozen Backbone Training Completed"
    )

    print(
        "Best Validation Accuracy:",
        f"{best_val_accuracy:.4f}"
    )

    print(
        "Best Validation Loss:",
        f"{best_val_loss:.4f}"
    )

    print(
        "Checkpoints:",
        CHECKPOINT_DIR
    )

    print(
        "Training Log:",
        history_path
    )

    if DEVICE.type == "cuda":

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(
            f"Peak GPU Memory: {peak_memory:.2f} GB"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
