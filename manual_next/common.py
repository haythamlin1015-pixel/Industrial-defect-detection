"""Shared experiment utilities."""
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

from data_inputs import ROOT, TRANSFORM


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("No rows to write")
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def output_dir(stage):
    path = ROOT / "results" / "manual_next" / (stage + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    path.mkdir(parents=True)
    print("Output directory:", path, flush=True)
    return path


def load_model(checkpoint_path=None):
    os.environ["HF_HOME"] = str(ROOT / "weights" / "huggingface")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(4)
    checkpoint_path = checkpoint_path or ROOT / "results/patchcore/model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = PatchcoreModel(backbone=config["backbone"], layers=config["layers"],
                           pre_trained=False, num_neighbors=config["num_neighbors"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.cuda().eval(), checkpoint


def original_threshold():
    return json.loads((ROOT / "results/patchcore/metrics.json").read_text(encoding="utf-8"))["threshold"]


def open_rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB").copy()


@torch.inference_mode()
def predict(model, image):
    prediction = model(TRANSFORM(image).unsqueeze(0).cuda())
    score = float(prediction.pred_score.item())
    heatmap = prediction.anomaly_map.squeeze().cpu().numpy()
    if not np.isfinite(score) or not np.isfinite(heatmap).all() or heatmap.shape != (256, 256):
        raise ValueError("Invalid anomaly score or heatmap")
    return score, heatmap


def metrics(rows, threshold):
    y = np.array([int(r["label"]) for r in rows])
    scores = np.array([float(r["score"]) for r in rows])
    if not np.isfinite(scores).all() or set(y) != {0, 1}:
        raise ValueError("Evaluation requires finite scores and both normal and defective images")
    pred = scores > threshold
    tp, fn = int(sum(pred & (y == 1))), int(sum(~pred & (y == 1)))
    fp, tn = int(sum(pred & (y == 0))), int(sum(~pred & (y == 0)))
    return dict(images=len(y), threshold=float(threshold), image_auroc=float(roc_auc_score(y, scores)),
                recall=tp/(tp+fn), false_positive_rate=fp/(fp+tn), TP=tp, FN=fn, FP=fp, TN=tn)
