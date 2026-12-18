import json
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torchvision.models import googlenet
from data_loader import get_data_loaders, get_test_loader

BASE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 104

CHECKPOINT = BASE / "checkpoints/finetuning/lr_1e-04/best_model.pth"
OUTPUT = BASE / "results/ensemble"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)

model = googlenet(weights=None, aux_logits=True, init_weights=False, transform_input=True)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.aux1.fc2 = nn.Linear(model.aux1.fc2.in_features, NUM_CLASSES)
model.aux2.fc2 = nn.Linear(model.aux2.fc2.in_features, NUM_CLASSES)

checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.to(DEVICE)
model.eval()

print("Checkpoint loaded successfully")
print("Validation accuracy:", checkpoint["val_accuracy"])

_, val_loader = get_data_loaders(batch_size=16, augment=False)
test_loader = get_test_loader(batch_size=16)

def export(loader, split, expected_count):
    ids, labels, probabilities = [], [], []

    with torch.inference_mode():
        for i, (images, targets, image_ids) in enumerate(loader):
            outputs = model(images.to(DEVICE))
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            probs = torch.softmax(logits, dim=1)

            probabilities.append(probs.cpu().numpy())
            labels.extend(targets.cpu().numpy().tolist())
            ids.extend(map(str, image_ids))

            if (i + 1) % 20 == 0:
                print(split, "processed:", len(ids))

    probabilities = np.concatenate(probabilities).astype(np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    assert len(ids) == expected_count
    assert len(set(ids)) == expected_count
    assert probabilities.shape == (expected_count, NUM_CLASSES)
    assert np.isfinite(probabilities).all()
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)

    accuracy = float((probabilities.argmax(axis=1) == labels).mean())

    np.savez_compressed(
        OUTPUT / f"googlenet_{split}_probabilities.npz",
        image_ids=np.asarray(ids, dtype=str),
        labels=labels,
        probabilities=probabilities,
        class_indices=np.arange(NUM_CLASSES)
    )

    print(split, "shape:", probabilities.shape)
    print(split, "accuracy:", accuracy)
    print(split, "export completed")

    return {"samples": len(ids), "accuracy": accuracy}

results = {
    "model": "GoogLeNet",
    "num_classes": NUM_CLASSES,
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "device": str(DEVICE),
    "validation": export(val_loader, "val", 2548),
    "test": export(test_loader, "test", 3712)
}

with open(OUTPUT / "googlenet_probability_metadata.json", "w") as f:
    json.dump(results, f, indent=4)

print("ALL EXPORTS COMPLETED SUCCESSFULLY")
print("Output:", OUTPUT)
