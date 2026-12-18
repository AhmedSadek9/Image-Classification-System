"""Frozen reported metrics, transcribed from the team's verified records.
No metrics are recomputed or updated by this GUI.
"""
import pandas as pd

REPORTED = [
    ("CustomCNN", 82.2198, 80.1672),
    ("VGG16", 88.8470, 87.5699),
    ("ResNet50", 92.9418, 93.0268),
    ("GoogLeNet", 82.7317, 80.4638),
    ("Qwen-VL (zero-shot)", 52.9903, 32.4821),
    ("Weighted Ensemble", 93.0765, 93.5914),
]
STANDARDIZED = [
    ("CustomCNN", 82.2468, 80.2102, 2.3985, 11.2406),
    ("VGG16", 88.8470, 87.5699, 4.8721, 12.1110),
    ("ResNet50", 92.9418, 93.0268, 2.4544, 7.1853),
    ("GoogLeNet", 82.7317, 80.4638, 2.1207, 6.9048),
    ("Weighted Ensemble", 93.0765, 93.5914, 8.8583, 17.7597),
]

def reported_table():
    return pd.DataFrame(REPORTED, columns=["Model", "Accuracy (%)", "Macro F1 (%)"])

def benchmark_table():
    return pd.DataFrame(STANDARDIZED, columns=["Model", "Accuracy (%)", "Macro F1 (%)", "Compute ms/image", "Wall ms/image"])
