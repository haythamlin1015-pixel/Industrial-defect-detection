"""Fit the source PatchCore bank from the pinned MVTec AD split."""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from common import metrics, open_rgb, predict, save_json, write_csv
from data_inputs import DATA, ROOT, load_public_split
from lesson18_mpdd_transfer import rebuild_bank


def main():
    os.environ.setdefault("HF_HOME", str(ROOT / "weights" / "huggingface"))
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this reproduction script")
    torch.manual_seed(42)
    torch.set_num_threads(4)
    rows = load_public_split()
    for row in rows:
        image_path = DATA / row["path"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image hash mismatch: {image_path}")
    config = dict(backbone="wide_resnet50_2", layers=["layer2", "layer3"], num_neighbors=9,
                  sampling_ratio=.01, image_size=[256, 256], seed=42)
    model = PatchcoreModel(backbone=config["backbone"], layers=config["layers"],
                           num_neighbors=config["num_neighbors"], pre_trained=True).cuda().eval()
    rebuild_bank(model, [DATA / row["path"] for row in rows if row["split"] == "train"], config)
    predictions = [
        dict(path=row["path"], split=row["split"], label=int(Path(row["path"]).parent.name != "good"),
             score=predict(model, open_rgb(DATA / row["path"]))[0])
        for row in rows if row["split"] != "train"
    ]
    calibration = [row for row in predictions if row["split"] == "calibration"]
    tested = [row for row in predictions if row["split"] == "test"]
    threshold = float(np.quantile([row["score"] for row in calibration], .95))
    out = ROOT / "results" / "patchcore"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=config, state_dict={key: value.cpu() for key, value in model.state_dict().items()}),
               out / "model.pt")
    save_json(out / "metrics.json", metrics(tested, threshold))
    write_csv(out / "scores.csv", predictions)
    print(f"Saved source bank and evaluation to {out}")


if __name__ == "__main__":
    main()
