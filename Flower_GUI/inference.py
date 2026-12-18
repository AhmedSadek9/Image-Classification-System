"""Model-independent probability utilities and live inference."""
from io import BytesIO
from time import perf_counter
import warnings
import numpy as np
from PIL import Image, ImageOps
from model_loader import MODEL_NAMES, WEIGHTS, SIZES, ENSEMBLE, COMPARE, requested_models, get_transform

MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 30_000_000

def decode_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose an image between 1 byte and 15 MB.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Image exceeds 30 megapixels.")
            return ImageOps.exif_transpose(source).convert("RGB")

def validate_probs(p):
    p = np.asarray(p, dtype=np.float64)
    if p.shape != (104,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1, atol=1e-5):
        raise ValueError("Invalid 104-class probability vector.")
    return p

def weighted_vote(probabilities):
    if set(probabilities) != set(MODEL_NAMES):
        raise ValueError("Weighted voting requires all four CNNs.")
    return validate_probs(sum(WEIGHTS[name] * validate_probs(probabilities[name]) for name in MODEL_NAMES))

def top_predictions(p, labels, k=5):
    p = validate_probs(p)
    if len(labels) != 104 or not 1 <= k <= 104:
        raise ValueError("Invalid labels or top-k.")
    ids = np.argsort(-p, kind="stable")[:k]
    return [{"class_id": int(i), "flower": labels[i], "probability": float(p[i])} for i in ids]

def predict_image(root, image, mode, device, labels, get_model):
    """Time preprocessing, transfer, FP32 forward, softmax and output transfer.
    Loading checkpoints, decoding image bytes and UI rendering are excluded.
    """
    import torch
    names = requested_models(mode)
    loaded = {name: get_model(name) for name in names}
    transforms = {size: get_transform(root, size) for size in {SIZES[n] for n in names}}
    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
    sync()
    start = perf_counter()
    probabilities, times = {}, {}
    with torch.inference_mode():
        tensors = {size: tr(image).unsqueeze(0).to(device) for size, tr in transforms.items()}
        sync()
        for name in names:
            sync()
            t = perf_counter()
            logits = loaded[name](tensors[SIZES[name]])
            if hasattr(logits, "logits"):
                logits = logits.logits
            p = torch.softmax(logits.float(), dim=1)[0]
            probabilities[name] = validate_probs(p.cpu().numpy())
            sync()
            times[name] = (perf_counter() - t) * 1000
        # Preserve the exact FP32 weighted-soft-voting arithmetic in the benchmark.
        if mode in (ENSEMBLE, COMPARE):
            vote = sum(WEIGHTS[n] * torch.from_numpy(probabilities[n].astype(np.float32)) for n in MODEL_NAMES)
            probabilities[ENSEMBLE] = validate_probs(vote.numpy())
        primary = ENSEMBLE if mode in (ENSEMBLE, COMPARE) else mode
        ranked = {name: top_predictions(p, labels) for name, p in probabilities.items()}
    sync()
    return {"primary": primary, "ranked": ranked, "forward_ms": times,
            "elapsed_ms": (perf_counter() - start) * 1000, "device": str(device)}
