"""Load only the frozen, benchmarked checkpoints. Never download or train."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

MODEL_NAMES = ("CustomCNN", "VGG16", "ResNet50", "GoogLeNet")
ENSEMBLE = "Weighted Ensemble"
COMPARE = "Compare all CNNs"
MODEL_PATHS = {
    "CustomCNN": "Sadek_Custum CNN/results/custom_cnn/checkpoints/r3_aug_lr1e-3_best.pth",
    "VGG16": "Basmala_VGG/results/VGG_Complete_v1/EXP01_Baseline/fine_tuning/checkpoints/best_model.pth",
    "ResNet50": "Zenab_ResNet/results/resnet_notebook/best_model.pt",
    "GoogLeNet": "Toqa_GoogLeNet/checkpoints/finetuning/lr_1e-04/best_model.pth",
}
WEIGHTS = dict(zip(MODEL_NAMES, (0.35, 0.25, 0.30, 0.10)))
EPOCHS = dict(zip(MODEL_NAMES, (28, 32, 24, 5)))
SIZES = dict(zip(MODEL_NAMES, (160, 224, 224, 224)))
EXPECTED_HASH = {
    "VGG16": "569ACC65563EC90FFBB753430DC62256433E629FE0D21BAECD45948C6BF3A161",
    "ResNet50": "76B5EEBF517AD5CB8432AE29B04D1A9CA8B6493C779E4C9BA84AAD5E03E18916",
}

def locate_root(start=None):
    for base in (Path(start or Path.cwd()).resolve(), Path(__file__).resolve().parent):
        for p in (base, *base.parents):
            if (p / "Shared_Data_Pipeline/shared/idx_to_class.json").is_file():
                return p
    raise FileNotFoundError(" cannot locate the project root. Extract Flower_GUI inside Final Project, or provide its path.")

def load_labels(root):
    path = Path(root) / "Shared_Data_Pipeline/shared/idx_to_class.json"
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or set(raw) != {str(i) for i in range(104)}:
        raise ValueError("Expected exactly 104 numeric class IDs, 0–103.")
    labels = [raw[str(i)] for i in range(104)]
    if any(not isinstance(s, str) or not s.strip() for s in labels) or len(set(labels)) != 104:
        raise ValueError("Invalid or duplicated class names.")
    config = path.with_name("config.json")
    if config.is_file():
        expected = json.loads(config.read_text(encoding="utf-8-sig"))["split_sha256"].get(path.name)
        if expected and hashlib.sha256(path.read_bytes()).hexdigest().lower() != expected.lower():
            raise ValueError("Shared class mapping SHA-256 mismatch. Restore the original mapping.")
    return labels

def checkpoint_path(root, name):
    return Path(root) / MODEL_PATHS[name]

def checkpoint_stamp(root, name):
    path = checkpoint_path(root, name)
    if not path.is_file():
        raise FileNotFoundError(f"{name} checkpoint missing: {path}")
    stat = path.stat()
    if stat.st_size < 1024 * 1024:
        raise ValueError(f"{name} checkpoint is too small (possibly a Git LFS pointer): {path}")
    return stat.st_size, stat.st_mtime_ns

def verify_checkpoint(root, name):
    path = checkpoint_path(root, name)
    checkpoint_stamp(root, name)
    if name in EXPECTED_HASH:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest().upper()
        if digest != EXPECTED_HASH[name]:
            raise ValueError(f"{name} checkpoint SHA-256 does not match the benchmarked winner.")
    return path

def get_transform(root, size):
    path = Path(root) / "Shared_Data_Pipeline/shared/transforms.py"
    if not path.is_file():
        raise FileNotFoundError(f"Shared transform missing: {path}")
    # Use the same callable as the benchmark, not an independently recreated recipe.
    spec = importlib.util.spec_from_file_location("flora_shared_transforms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_transform("test", augment=False, normalization="imagenet", image_size=size)

def load_model(root, name, device):
    import torch
    from torch import nn
    from torchvision import models

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
        def forward(self, x):
            return self.block(x)

    class CustomCNN(nn.Module):
        def __init__(self, dropout):
            super().__init__()
            chans = (3, 32, 64, 128, 256, 512)
            self.features = nn.Sequential(*[ConvBlock(a, b) for a, b in zip(chans, chans[1:])])
            self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(512, 104))
        def forward(self, x):
            return self.classifier(self.features(x))

    path = verify_checkpoint(root, name)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if int(ck["epoch"]) != EPOCHS[name]:
        raise ValueError(f"{name}: expected selected epoch {EPOCHS[name]}, got {ck['epoch']}.")
    if name == "CustomCNN":
        m = CustomCNN(ck["config"]["dropout"])
    elif name == "VGG16":
        m = models.vgg16(weights=None)
        m.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        m.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(512, 104))
    elif name == "ResNet50":
        if ck["arch"] != "resnet50":
            raise ValueError("Unexpected ResNet architecture.")
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(ck["dropout"]), nn.Linear(m.fc.in_features, 104))
    elif name == "GoogLeNet":
        m = models.googlenet(weights=None, aux_logits=True, init_weights=False, transform_input=True)
        m.fc = nn.Linear(m.fc.in_features, 104)
        m.aux1.fc2 = nn.Linear(m.aux1.fc2.in_features, 104)
        m.aux2.fc2 = nn.Linear(m.aux2.fc2.in_features, 104)
    else:
        raise ValueError(f"Unknown model: {name}")
    m.load_state_dict(ck["model" if name == "ResNet50" else "model_state_dict"], strict=True)
    del ck
    return m.to(device).eval()

def requested_models(mode):
    if mode in (ENSEMBLE, COMPARE):
        return MODEL_NAMES
    if mode in MODEL_NAMES:
        return (mode,)
    raise ValueError(f"Unknown prediction mode: {mode}")
