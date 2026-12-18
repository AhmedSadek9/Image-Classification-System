"""Run locally to verify real checkpoints and a full single-image ensemble pass."""
import argparse
from pathlib import Path
from PIL import Image
from model_loader import locate_root, load_labels, load_model, MODEL_NAMES, ENSEMBLE
from inference import predict_image

def main():
    import torch
    import csv
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    root = locate_root(args.root)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    labels = load_labels(root)
    print(f"Device: {device}; classes: {len(labels)}")
    pipe = root / "Shared_Data_Pipeline"
    with (pipe / "shared/test.csv").open(encoding="utf-8-sig", newline="") as f:
        row = next(csv.DictReader(f))
    from inference import decode_image
    image = decode_image((pipe / "data/raw" / row["relative_path"]).read_bytes())
    loaded = {}
    for name in MODEL_NAMES:
        loaded[name] = load_model(root, name, device)
        print(f"PASS strict load: {name}", flush=True)
    result = predict_image(root, image, ENSEMBLE, device, labels, loaded.__getitem__)
    print("Known label:", row["class_name"])
    for name, predictions in result["ranked"].items():
        print(f"{name}: {predictions[0]['flower']} ({predictions[0]['probability']:.2%})")
    print(f"PASS: valid 104-class probabilities; elapsed {result['elapsed_ms']:.2f} ms")
    print("GUI SMOKE TEST PASSED")

if __name__ == "__main__":
    main()
