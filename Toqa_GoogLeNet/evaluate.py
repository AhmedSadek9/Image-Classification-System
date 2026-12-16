
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

from models.googlenet_model import build_googlenet
from data_loader import get_test_loader


# ==================================================
# Configuration
# ==================================================

BATCH_SIZE = 16
NUM_CLASSES = 104

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    BASE_DIR
    / "checkpoints"
    / "finetuning"
    / "lr_1e-04"
    / "best_model.pth"
)

RESULTS_DIR = BASE_DIR / "results"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# Load Model
# ==================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nLoading best GoogLeNet checkpoint...")

    model = build_googlenet()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    print("Model loaded successfully!")

    print(
        "Selected validation accuracy:",
        f"{checkpoint['val_accuracy']:.4f}"
    )

    print("Device:", DEVICE)

    return model


# ==================================================
# Evaluate Model
# ==================================================

def evaluate_model(model, test_loader):

    all_labels = []
    all_predictions = []
    all_image_ids = []

    total_inference_time = 0.0
    total_images = 0

    print("\nStarting Test Evaluation...")
    print("-" * 50)

    model.eval()

    with torch.inference_mode():

        for batch_idx, (images, labels, image_ids) in enumerate(
            test_loader
        ):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            # Synchronize CUDA before timing
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            outputs = model(images)

            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs

            predictions = logits.argmax(dim=1)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            inference_time = (
                time.perf_counter() - start_time
            )

            total_inference_time += inference_time

            total_images += labels.size(0)

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            all_image_ids.extend(
                [str(image_id) for image_id in image_ids]
            )

            if (batch_idx + 1) % 20 == 0:
                print(
                    f"Processed batches: {batch_idx + 1}"
                )

    return (
        np.array(all_labels),
        np.array(all_predictions),
        all_image_ids,
        total_inference_time,
        total_images,
    )


# ==================================================
# Calculate Metrics
# ==================================================

def calculate_metrics(
    y_true,
    y_pred,
    total_inference_time,
    total_images,
):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    avg_inference_time = (
        total_inference_time / total_images
    )

    print("\n" + "=" * 60)
    print("GoogLeNet Final Test Results")
    print("=" * 60)

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1-score: {f1:.4f}")

    print(
        f"Total Inference Time: "
        f"{total_inference_time:.4f} seconds"
    )

    print(
        f"Average Inference Time per Image: "
        f"{avg_inference_time * 1000:.4f} ms"
    )

    print("Total Test Images:", total_images)

    print("=" * 60)

    return {
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "total_inference_time_seconds": total_inference_time,
        "average_inference_time_ms": (
            avg_inference_time * 1000
        ),
        "test_images": total_images,
    }


# ==================================================
# Save Predictions CSV
# ==================================================

def save_predictions(
    image_ids,
    y_true,
    y_pred,
):

    output_path = (
        PREDICTIONS_DIR / "test_predictions.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_id",
            "true_label",
            "predicted_label",
            "correct",
        ])

        for image_id, true_label, pred_label in zip(
            image_ids,
            y_true,
            y_pred
        ):

            writer.writerow([
                image_id,
                int(true_label),
                int(pred_label),
                int(true_label == pred_label),
            ])

    print("\nPredictions saved:", output_path)


# ==================================================
# Save Classification Report
# ==================================================

def save_classification_report(
    y_true,
    y_pred,
):

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )

    output_path = (
        RESULTS_DIR / "classification_report.csv"
    )

    import pandas as pd

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(output_path)

    print("Classification report saved:", output_path)


# ==================================================
# Save Confusion Matrix
# ==================================================

def save_confusion_matrix(
    y_true,
    y_pred,
):

    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
    )

    output_path = (
        FIGURES_DIR / "confusion_matrix.png"
    )

    plt.figure(figsize=(22, 18))

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=False,
        yticklabels=False,
        cbar=True,
    )

    plt.title("GoogLeNet - Test Confusion Matrix")

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Confusion matrix saved:", output_path)


# ==================================================
# Save Summary
# ==================================================

def save_summary(metrics):

    output_path = (
        RESULTS_DIR / "final_test_metrics.csv"
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Metric",
            "Value"
        ])

        for key, value in metrics.items():

            writer.writerow([
                key,
                value
            ])

    print("Final metrics saved:", output_path)


# ==================================================
# Main
# ==================================================

def main():

    print("=" * 60)
    print("GoogLeNet Final Evaluation")
    print("=" * 60)

    # Load model
    model = load_model()

    # Load test data only
    test_loader = get_test_loader(
        batch_size=BATCH_SIZE
    )

    print("\nTest samples:", len(test_loader.dataset))

    # Evaluate
    (
        y_true,
        y_pred,
        image_ids,
        total_inference_time,
        total_images,
    ) = evaluate_model(
        model,
        test_loader
    )

    if total_images != len(test_loader.dataset):
        raise RuntimeError(
            "Evaluated image count does not match test dataset size."
        )

    # Calculate metrics
    metrics = calculate_metrics(
        y_true,
        y_pred,
        total_inference_time,
        total_images,
    )

    # Save results
    save_predictions(
        image_ids,
        y_true,
        y_pred,
    )

    save_classification_report(
        y_true,
        y_pred,
    )

    save_confusion_matrix(
        y_true,
        y_pred,
    )

    save_summary(metrics)

    print("\nFinal Evaluation Completed Successfully!")


if __name__ == "__main__":
    main()
