"""Read-only exploration of the original Qwen-VL final test artifact."""
import csv
from pathlib import Path
import math

def _bool(s):
    s = str(s).lower()
    if s not in ("true", "false"):
        raise ValueError("Invalid boolean field in Qwen predictions.")
    return s == "true"

def load_qwen_records(root, labels):
    root = Path(root)
    saved = root / "Hana_QwenVL/results/qwen_vl/test/test_predictions.csv"
    manifest = root / "Shared_Data_Pipeline/shared/test.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        truth = {r["image_id"]: int(r["class_id"]) for r in csv.DictReader(f)}
    if len(truth) != 3712:
        raise ValueError("Expected the original 3,712 test image IDs.")
    records = []
    seen = set()
    with saved.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            image_id = r["image_id"]
            true_id, predicted_id = int(r["true_class_id"]), int(r["predicted_class_id"])
            correct, invalid = _bool(r["correct"]), _bool(r["invalid"])
            seconds = float(r["inference_seconds"])
            if image_id in seen or truth.get(image_id) != true_id or not 0 <= true_id < 104:
                raise ValueError("Qwen test manifest mismatch.")
            if predicted_id != -1 and not 0 <= predicted_id < 104:
                raise ValueError("Qwen predicted class ID out of range.")
            expected_label = "INVALID" if predicted_id == -1 else labels[predicted_id]
            if (r["split"] != "test" or r["prompt_type"] != "class_constrained"
                or r["true_label"] != labels[true_id] or r["predicted_label"] != expected_label
                or correct != (true_id == predicted_id) or invalid != (predicted_id == -1)
                or not math.isfinite(seconds) or seconds < 0):
                raise ValueError("Qwen label, protocol or timing mismatch.")
            seen.add(image_id)
            records.append(dict(r, correct=correct, invalid=invalid, inference_seconds=seconds))
    if seen != set(truth):
        raise ValueError("Incomplete Qwen prediction artifact.")
    if qwen_summary(records) != {"samples": 3712, "correct": 1967, "invalid": 8}:
        raise ValueError("Saved Qwen metrics differ from the recorded final test.")
    return records

def qwen_summary(records):
    return {"samples": len(records), "correct": sum(r["correct"] for r in records), "invalid": sum(r["invalid"] for r in records)}
