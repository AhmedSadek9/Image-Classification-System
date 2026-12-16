
import ast
import csv
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

from data_loader import SHARED_PIPELINE


# ==================================================
# Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = SHARED_PIPELINE / "data" / "raw"

PREDICTIONS_FILE = (
    BASE_DIR
    / "results"
    / "predictions"
    / "test_predictions.csv"
)

RESULTS_DIR = BASE_DIR / "results"

PREDICTIONS_DIR = RESULTS_DIR / "predictions"

FIGURES_DIR = RESULTS_DIR / "figures"

NUM_CLASSES = 104
NUM_EXAMPLES = 12

SEED = 42

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# Load Class Names
# ==================================================

def load_class_names():

    classes_file = RAW_DIR / "Classes.txt"

    if not classes_file.exists():
        raise FileNotFoundError(classes_file)

    # Parse the Python assignment without executing it
    tree = ast.parse(
        classes_file.read_text(encoding="utf-8-sig")
    )

    class_names = None

    for node in tree.body:

        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "CLASSES"
                for target in node.targets
            )
        ):

            class_names = ast.literal_eval(node.value)
            break

    if class_names is None:
        raise ValueError("CLASSES variable not found.")

    if len(class_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"found {len(class_names)}"
        )

    # Remove accidental whitespace around names
    class_names = [name.strip() for name in class_names]

    return class_names


# ==================================================
# Load Predictions
# ==================================================

def load_predictions():

    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(PREDICTIONS_FILE)

    df = pd.read_csv(PREDICTIONS_FILE)

    required_columns = {
        "image_id",
        "true_label",
        "predicted_label",
        "correct",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Prediction CSV is missing required columns."
        )

    df["true_label"] = df["true_label"].astype(int)
    df["predicted_label"] = df["predicted_label"].astype(int)

    df["correct"] = (
        df["true_label"] == df["predicted_label"]
    )

    return df


# ==================================================
# Add Class Names
# ==================================================

def add_class_names(df, class_names):

    df = df.copy()

    df["true_class"] = df["true_label"].map(
        lambda x: class_names[x]
    )

    df["predicted_class"] = df["predicted_label"].map(
        lambda x: class_names[x]
    )

    return df


# ==================================================
# Per-Class Performance
# ==================================================

def analyze_per_class(df, class_names):

    report = classification_report(
        df["true_label"],
        df["predicted_label"],
        labels=list(range(NUM_CLASSES)),
        output_dict=True,
        zero_division=0,
    )

    rows = []

    for class_id in range(NUM_CLASSES):

        metrics = report[str(class_id)]

        rows.append({
            "class_id": class_id,
            "class_name": class_names[class_id],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1-score"],
            "support": metrics["support"],
        })

    class_df = pd.DataFrame(rows)

    class_df = class_df.sort_values(
        "recall",
        ascending=True
    )

    output_path = (
        RESULTS_DIR / "per_class_performance.csv"
    )

    class_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPer-class performance saved:")
    print(output_path)

    print("\n10 Classes with Lowest Recall:")

    print(
        class_df.head(10).to_string(index=False)
    )

    return class_df


# ==================================================
# Most Confused Classes
# ==================================================

def analyze_confusion(df, class_names):

    cm = confusion_matrix(
        df["true_label"],
        df["predicted_label"],
        labels=list(range(NUM_CLASSES)),
    )

    confusion_pairs = []

    for true_id in range(NUM_CLASSES):

        for predicted_id in range(NUM_CLASSES):

            if true_id == predicted_id:
                continue

            count = int(cm[true_id, predicted_id])

            if count > 0:

                confusion_pairs.append({
                    "true_class_id": true_id,
                    "true_class": class_names[true_id],
                    "predicted_class_id": predicted_id,
                    "predicted_class": class_names[predicted_id],
                    "confusion_count": count,
                })

    confusion_df = pd.DataFrame(confusion_pairs)

    confusion_df = confusion_df.sort_values(
        "confusion_count",
        ascending=False
    )

    output_path = (
        RESULTS_DIR / "most_confused_classes.csv"
    )

    confusion_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nMost Confused Class Pairs:")

    print(
        confusion_df.head(15).to_string(index=False)
    )

    print("\nConfusion pairs saved:", output_path)

    return confusion_df


# ==================================================
# Resolve Image Paths
# ==================================================

def get_image_path(image_id):

    image_path = RAW_DIR / image_id

    # Prevent paths from escaping the raw dataset directory
    resolved_path = image_path.resolve()
    raw_resolved = RAW_DIR.resolve()

    if not resolved_path.is_relative_to(raw_resolved):
        raise ValueError(f"Invalid image path: {image_id}")

    if not resolved_path.exists():
        raise FileNotFoundError(resolved_path)

    return resolved_path


# ==================================================
# Visualize Correct / Incorrect Predictions
# ==================================================

def save_example_grid(
    df,
    class_names,
    correct=True,
):

    category = "correct" if correct else "incorrect"

    samples = df[df["correct"] == correct].copy()

    if samples.empty:
        print(f"No {category} examples found.")
        return

    samples = samples.sample(
        n=min(NUM_EXAMPLES, len(samples)),
        random_state=SEED,
    )

    columns = 3
    rows = int(np.ceil(len(samples) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(15, 5 * rows),
    )

    axes = np.array(axes).reshape(-1)

    for ax in axes:
        ax.axis("off")

    for ax, (_, row) in zip(axes, samples.iterrows()):

        image_path = get_image_path(row["image_id"])

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            ax.imshow(image)

        true_name = class_names[row["true_label"]]

        predicted_name = class_names[row["predicted_label"]]

        ax.set_title(
            f"True: {true_name}\n"
            f"Predicted: {predicted_name}",
            fontsize=9,
        )

        ax.axis("off")

    fig.suptitle(
        f"GoogLeNet - {category.title()} Predictions",
        fontsize=16,
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR / f"{category}_examples.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"{category.title()} examples saved:")
    print(output_path)


# ==================================================
# Save Incorrect Predictions CSV
# ==================================================

def save_incorrect_predictions(df):

    incorrect_df = df[
        df["correct"] == False
    ].copy()

    output_path = (
        PREDICTIONS_DIR / "incorrect_predictions_detailed.csv"
    )

    incorrect_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nIncorrect predictions:", len(incorrect_df))

    print("Saved:", output_path)


# ==================================================
# Main
# ==================================================

def main():

    print("=" * 65)
    print("GoogLeNet - Error Analysis")
    print("=" * 65)

    class_names = load_class_names()

    print("Number of classes:", len(class_names))

    df = load_predictions()

    df = add_class_names(
        df,
        class_names,
    )

    correct_count = int(df["correct"].sum())

    incorrect_count = len(df) - correct_count

    accuracy = correct_count / len(df)

    print("\nTest Prediction Summary")
    print("-" * 45)

    print("Total images:", len(df))
    print("Correct predictions:", correct_count)
    print("Incorrect predictions:", incorrect_count)
    print(f"Accuracy: {accuracy:.4f}")

    # Per-class analysis
    class_df = analyze_per_class(
        df,
        class_names,
    )

    # Confusion analysis
    confusion_df = analyze_confusion(
        df,
        class_names,
    )

    # Correct and incorrect predictions
    save_example_grid(
        df,
        class_names,
        correct=True,
    )

    save_example_grid(
        df,
        class_names,
        correct=False,
    )

    save_incorrect_predictions(df)

    print("\n" + "=" * 65)
    print("Error Analysis Completed Successfully!")
    print("=" * 65)


if __name__ == "__main__":
    main()
