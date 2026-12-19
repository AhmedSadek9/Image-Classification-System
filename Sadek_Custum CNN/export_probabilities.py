import sys
import json
import numpy as np
import torch
from torch import nn
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parent
SHARED = BASE.parent / "Shared_Data_Pipeline"
sys.path.insert(0, str(SHARED / "shared"))

from dataloaders import make_loader, seed_everything

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT = BASE / "results/custom_cnn/checkpoints/r3_aug_lr1e-3_best.pth"
OUTPUT = BASE / "results/custom_cnn/ensemble"
OUTPUT.mkdir(parents=True, exist_ok=True)

seed_everything(42)

class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        return self.block(x)

class CustomCNN(nn.Module):
    def __init__(self, num_classes=104, dropout=0.3,
                 widths=(32, 64, 128, 256, 512)):
        super().__init__()
        chans = (3,) + tuple(widths)
        self.features = nn.Sequential(*[
            ConvBlock(chans[i], chans[i+1])
            for i in range(len(widths))
        ])
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(widths[-1], num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

checkpoint = torch.load(
    CHECKPOINT, map_location="cpu", weights_only=True
)

cfg = checkpoint["config"]

model = CustomCNN(104, cfg["dropout"])
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model = model.to(DEVICE)
model.eval()

print("Device:", DEVICE)
print("Checkpoint loaded successfully")
print("Epoch:", checkpoint["epoch"])
print("Config:", cfg)

loader = make_loader(
    SHARED,
    "val",
    augment=False,
    batch_size=64,
    normalization="imagenet",
    image_size=cfg["image_size"],
    seed=42,
    num_workers=0,
    pin_memory=DEVICE.type == "cuda",
    return_image_id=True
)

ids, labels, probabilities = [], [], []

with torch.inference_mode():
    for i, (images, targets, image_ids) in enumerate(loader):
        logits = model(images.to(DEVICE))
        probs = torch.softmax(logits.float(), dim=1)

        probabilities.append(probs.cpu().numpy())
        labels.extend(targets.numpy().tolist())
        ids.extend(map(str, image_ids))

        if (i + 1) % 10 == 0:
            print("Processed:", len(ids))

probabilities = np.concatenate(probabilities).astype(np.float32)
labels = np.asarray(labels, dtype=np.int64)
predictions = probabilities.argmax(axis=1)

assert len(ids) == 2548
assert len(set(ids)) == 2548
assert probabilities.shape == (2548, 104)
assert np.isfinite(probabilities).all()
assert np.all(probabilities >= 0)
assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)

accuracy = accuracy_score(labels, predictions)
macro_f1 = f1_score(labels, predictions, average="macro")

np.savez_compressed(
    OUTPUT / "custom_cnn_val_probabilities.npz",
    image_ids=np.asarray(ids, dtype=str),
    labels=labels,
    probabilities=probabilities,
    class_indices=np.arange(104)
)

metadata = {
    "model": "CustomCNN",
    "selected_run": "r3_aug_lr1e-3",
    "checkpoint_epoch": int(checkpoint["epoch"]),
    "samples": len(ids),
    "num_classes": 104,
    "image_size": cfg["image_size"],
    "validation_accuracy": float(accuracy),
    "validation_macro_f1": float(macro_f1),
    "device": str(DEVICE)
}

with open(OUTPUT / "custom_cnn_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("Validation shape:", probabilities.shape)
print("Validation accuracy:", accuracy)
print("Validation macro F1:", macro_f1)
print("EXPORT COMPLETED SUCCESSFULLY")
print("Output:", OUTPUT)
