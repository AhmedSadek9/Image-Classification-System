
import csv
from pathlib import Path

import torch


def freeze_backbone(model):
    """Freeze feature extraction layers and train classifier branches."""

    for parameter in model.parameters():
        parameter.requires_grad = False

    for branch in (model.fc, model.aux1, model.aux2):
        for parameter in branch.parameters():
            parameter.requires_grad = True

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    frozen = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen parameters: {frozen:,}")

    return model


def save_checkpoint(
    model,
    epoch,
    val_accuracy,
    val_loss,
    checkpoint_path,
    best_accuracy,
):
    """Save model weights and validation metrics for one epoch."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "val_accuracy": val_accuracy,
        "val_loss": val_loss,
        "best_val_accuracy": best_accuracy,
    }

    torch.save(checkpoint, checkpoint_path)


def save_training_state(model, optimizer, epoch, state_path):
    """Save the latest optimizer state for training resumption."""

    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        state_path,
    )


def append_epoch_log(log_path, row):
    """Append one epoch's metrics to a CSV log."""

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists = log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)
