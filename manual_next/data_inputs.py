"""Source data paths, split validation, and shared preprocessing."""
import csv
from collections import Counter
from pathlib import Path

import torch
from torchvision.transforms import v2


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "metal_nut"


def load_public_split():
    """Load the original experiment split."""
    manifest = ROOT / "data" / "original_split_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    counts = Counter(row["split"] for row in rows)
    expected = {"train": 176, "calibration": 44, "test": 115}
    if counts != expected:
        raise ValueError(f"Unexpected image split counts: {counts}")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate paths in the source split manifest")
    return rows


TRANSFORM = v2.Compose([
    v2.Resize((256, 256), antialias=True),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
