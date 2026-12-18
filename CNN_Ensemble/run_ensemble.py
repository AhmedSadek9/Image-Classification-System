import json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import product
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "CNN_Ensemble/results"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)

SHARED = ROOT / "Shared_Data_Pipeline/shared"
VGG = ROOT / "Basmala_VGG/results/VGG_Complete_v1/final_analysis/ensemble_handoff"
RESNET = ROOT / "Zenab_ResNet/results/resnet_notebook/ensemble_handoff"
GOOGLE = ROOT / "Toqa_GoogLeNet/results/ensemble"
CUSTOM = ROOT / "Sadek_Custum CNN/results/custom_cnn"

NAMES = ["CustomCNN", "VGG16", "ResNet50", "GoogLeNet"]
CLASSES = np.arange(104)

def align(ids, labels, probs, manifest):
    ids = np.asarray(ids, dtype=str)
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=np.float32)

    expected_ids = manifest.image_id.astype(str).to_numpy()
    expected_labels = manifest.class_id.to_numpy()

    assert len(ids) == len(expected_ids)
    assert len(set(ids)) == len(ids)
    assert set(ids) == set(expected_ids)
    assert probs.shape == (len(ids), 104)
    assert np.isfinite(probs).all()
    assert (probs >= 0).all()
    assert np.allclose(probs.sum(axis=1), 1, atol=1e-4)

    lookup = {x: i for i, x in enumerate(ids)}
    order = [lookup[x] for x in expected_ids]

    assert np.array_equal(labels[order], expected_labels)
    return probs[order]

def load_npz(path, manifest):
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data["class_indices"], CLASSES)
        return align(
            data["image_ids"],
            data["labels"],
            data["probabilities"],
            manifest
        )

def load_split(split):
    manifest = pd.read_csv(SHARED / f"{split}.csv")
    expected_count = 2548 if split == "val" else 3712
    assert len(manifest) == expected_count

    vgg_split = "validation" if split == "val" else "test"

    vgg_df = pd.read_csv(
        VGG / f"vgg16_{vgg_split}_probabilities.csv"
    )

    vgg_probs = align(
        vgg_df.image_id,
        vgg_df.true_label,
        vgg_df[[f"prob_{i:03d}" for i in CLASSES]].to_numpy(),
        manifest
    )

    res_ids = json.loads(
        (RESNET / f"resnet_{split}_image_ids.json").read_text()
    )

    res_probs = align(
        res_ids,
        np.load(RESNET / f"resnet_{split}_labels.npy"),
        np.load(RESNET / f"resnet_{split}_probabilities.npy"),
        manifest
    )

    google_probs = load_npz(
        GOOGLE / f"googlenet_{split}_probabilities.npz",
        manifest
    )

    if split == "val":
        custom_probs = load_npz(
            CUSTOM / "ensemble/custom_cnn_val_probabilities.npz",
            manifest
        )
    else:
        custom_df = pd.read_csv(
            CUSTOM / "custom_cnn_test_predictions.csv"
        )

        custom_labels = np.load(
            CUSTOM / "custom_cnn_test_labels.npy"
        )

        raw_probs = np.load(
            CUSTOM / "custom_cnn_test_probs.npy"
        )

        assert np.array_equal(
            custom_labels, custom_df.y_true.to_numpy()
        )
        assert np.array_equal(
            raw_probs.argmax(axis=1),
            custom_df.y_pred.to_numpy()
        )

        custom_probs = align(
            custom_df.image_id,
            custom_labels,
            raw_probs,
            manifest
        )

    matrices = np.stack([
        custom_probs,
        vgg_probs,
        res_probs,
        google_probs
    ])

    print(split, "alignment PASSED:", matrices.shape)

    return manifest, matrices

def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(
            y, pred, labels=CLASSES,
            average="macro", zero_division=0
        )),
        "macro_precision": float(precision_score(
            y, pred, labels=CLASSES,
            average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y, pred, labels=CLASSES,
            average="macro", zero_division=0
        ))
    }

def predict(matrices, weights):
    probs = np.einsum(
        "m,mnc->nc",
        np.asarray(weights, dtype=np.float32),
        matrices
    )
    return probs.argmax(axis=1), probs

print("CNN ENSEMBLE")
print("Checking class mappings...")

mapping = json.loads(
    (SHARED / "idx_to_class.json").read_text(encoding="utf-8")
)
class_names = [mapping[str(i)] for i in CLASSES]

vgg_mapping = pd.read_csv(VGG / "class_mapping.csv")
vgg_mapping = vgg_mapping.sort_values("class_index")
assert vgg_mapping.class_index.tolist() == CLASSES.tolist()
assert vgg_mapping.class_name.tolist() == class_names

assert json.loads(
    (RESNET / "class_order.json").read_text(encoding="utf-8")
) == class_names

print("Class mappings PASSED")

val_manifest, val_matrices = load_split("val")
y_val = val_manifest.class_id.to_numpy()

validation_rows = []

for i, name in enumerate(NAMES):
    pred = val_matrices[i].argmax(axis=1)
    validation_rows.append({
        "model": name,
        **metrics(y_val, pred)
    })

equal_weights = [0.25] * 4
equal_pred, _ = predict(val_matrices, equal_weights)
equal_metrics = metrics(y_val, equal_pred)

validation_rows.append({
    "model": "Equal Soft Voting",
    **equal_metrics
})

print("Searching ensemble weights on validation only...")

best_weights = equal_weights
best_metrics = equal_metrics
search_rows = []

for units in product(range(1, 18), repeat=4):
    if sum(units) != 20:
        continue

    weights = np.asarray(units) / 20
    pred, _ = predict(val_matrices, weights)

    result = metrics(y_val, pred)

    search_rows.append({
        **dict(zip(NAMES, weights.tolist())),
        **result
    })

    if (
        result["macro_f1"], result["accuracy"]
    ) > (
        best_metrics["macro_f1"], best_metrics["accuracy"]
    ):
        best_metrics = result
        best_weights = weights.tolist()

validation_rows.append({
    "model": "Selected Weighted Ensemble",
    **best_metrics
})

pd.DataFrame(search_rows).to_csv(
    OUT / "validation_weight_search.csv", index=False
)

pd.DataFrame(validation_rows).to_csv(
    OUT / "validation_comparison.csv", index=False
)

config = {
    "method": "Weighted Soft Voting",
    "selection_split": "validation",
    "selection_metric": "macro_f1",
    "weight_grid_step": 0.05,
    "weights": dict(zip(NAMES, best_weights)),
    "validation_metrics": best_metrics,
    "test_used_for_selection": False
}

(OUT / "ensemble_weights.json").write_text(
    json.dumps(config, indent=4)
)

print("Selected weights:", config["weights"])
print("Validation metrics:", best_metrics)
print("Weights saved before test evaluation")

test_manifest, test_matrices = load_split("test")
y_test = test_manifest.class_id.to_numpy()

test_rows = []

for i, name in enumerate(NAMES):
    pred = test_matrices[i].argmax(axis=1)
    test_rows.append({
        "model": name,
        **metrics(y_test, pred)
    })

equal_test_pred, _ = predict(
    test_matrices, equal_weights
)

test_rows.append({
    "model": "Equal Soft Voting",
    **metrics(y_test, equal_test_pred)
})

final_pred, final_probs = predict(
    test_matrices, best_weights
)

final_metrics = metrics(y_test, final_pred)

test_rows.append({
    "model": "Selected Weighted Ensemble",
    **final_metrics
})

(OUT / "test_metrics.json").write_text(
    json.dumps(final_metrics, indent=4)
)

pd.DataFrame(test_rows).to_csv(
    OUT / "test_comparison.csv", index=False
)

pred_df = pd.DataFrame({
    "image_id": test_manifest.image_id,
    "true_label": y_test,
    "predicted_label": final_pred,
    "confidence": final_probs.max(axis=1),
    "correct": y_test == final_pred
})

pred_df.to_csv(
    OUT / "test_predictions.csv", index=False
)

pred_df[~pred_df.correct].to_csv(
    OUT / "incorrect_predictions.csv", index=False
)

report = classification_report(
    y_test, final_pred,
    labels=CLASSES,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUT / "classification_report.csv"
)

cm = confusion_matrix(
    y_test, final_pred, labels=CLASSES
)

pd.DataFrame(
    cm, index=class_names, columns=class_names
).to_csv(OUT / "confusion_matrix.csv")

pairs = [
    {
        "true_class": class_names[i],
        "predicted_class": class_names[j],
        "count": int(cm[i, j])
    }
    for i in CLASSES
    for j in CLASSES
    if i != j and cm[i, j] > 0
]

pd.DataFrame(
    pairs, columns=["true_class", "predicted_class", "count"]
).sort_values(
    "count", ascending=False
).to_csv(OUT / "most_confused_classes.csv", index=False)

plt.figure(figsize=(16, 14))
sns.heatmap(
    cm, cmap="Blues",
    xticklabels=False,
    yticklabels=False
)
plt.title("CNN Ensemble - Test Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.tight_layout()
plt.savefig(
    OUT / "figures/confusion_matrix.png", dpi=200
)
plt.close()

comparison = pd.DataFrame(test_rows)

plt.figure(figsize=(11, 6))
plt.barh(
    comparison.model,
    comparison.accuracy * 100
)
plt.xlabel("Test Accuracy (%)")
plt.title("CNN Models and Ensemble Comparison")
plt.xlim(0, 100)
plt.tight_layout()
plt.savefig(
    OUT / "figures/accuracy_comparison.png", dpi=200
)
plt.close()

print("\nFINAL TEST RESULTS")
print(comparison.to_string(index=False))
print("\nSelected weights:", config["weights"])
print("Correct:", int((y_test == final_pred).sum()))
print("Incorrect:", int((y_test != final_pred).sum()))
print("ENSEMBLE COMPLETED SUCCESSFULLY")
print("Results:", OUT)
