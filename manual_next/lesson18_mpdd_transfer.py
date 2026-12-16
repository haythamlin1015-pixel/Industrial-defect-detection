"""Compare direct transfer, recalibration, and bank rebuilding on MPDD metal_plate."""
import hashlib
import json
import random
from collections import Counter

import matplotlib
import numpy as np
import torch

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import ROOT, TRANSFORM

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = ROOT / "data" / "mpdd" / "metal_plate"
SEED = 42


def target_split():
    provenance = json.loads((TARGET / "provenance.json").read_text(encoding="utf-8"))
    hashes = {r["path"]: r["sha256"] for r in provenance["files"]}
    normal = sorted((TARGET / "train" / "good").glob("*.png"))
    test = sorted((TARGET / "test").glob("*/*.png"))
    if len(normal) < 10 or {p.parent.name == "good" for p in test} != {True, False}:
        raise ValueError("MPDD is missing normal training images or a test class")
    if {p.relative_to(TARGET).as_posix() for p in normal + test} != {
        p for p in hashes if p.startswith(("train/", "test/"))
    }:
        raise ValueError("MPDD files differ from the download manifest")
    seen = {}
    for path in normal + test:
        relative = path.relative_to(TARGET).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != hashes[relative]:
            raise ValueError(f"File checksum mismatch: {relative}")
        if digest in seen:
            raise ValueError(f"Duplicate images: {relative} and {seen[digest]}")
        seen[digest] = relative
    # Freeze the held-out test set. Split only the original normal training set.
    cal = set(random.Random(SEED).sample(normal, round(len(normal) * .20)))
    return [p for p in normal if p not in cal], sorted(cal), test, hashes


def score(model, paths):
    rows = []
    for path in paths:
        value, _ = predict(model, open_rgb(path))
        rows.append(dict(path=path.relative_to(TARGET).as_posix(), defect=path.parent.name,
                         label=int(path.parent.name != "good"), score=value))
    return rows


def rebuild_bank(model, train, config, read_image=open_rgb):
    model.memory_bank = torch.empty(0, device="cuda", dtype=model.memory_bank.dtype)
    model.embedding_store.clear()
    model.train()
    model.feature_extractor.eval()
    with torch.no_grad():
        for offset in range(0, len(train), 8):
            batch = [TRANSFORM(read_image(p)) for p in train[offset:offset + 8]]
            model(torch.stack(batch).cuda())
        model.subsample_embedding(sampling_ratio=config["sampling_ratio"])
    model.eval()
    if len(model.memory_bank) < config["num_neighbors"] or not torch.isfinite(model.memory_bank).all().item():
        raise ValueError("Invalid PatchCore memory bank")


def plot_report(out, summaries, predictions, title="PatchCore transfer | MVTec AD metal nut to MPDD metal plate"):
    names = ["A Direct", "B Recalibrate", "C Rebuild"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained", sharey=True)
    for ax, result, name in zip(axes, summaries, names):
        rows = [r for r in predictions if r["condition"] == result["condition"]]
        for label, legend, color in [(0, "Normal", "#17736b"), (1, "Defect", "#b84d25")]:
            values = sorted(r["score"] for r in rows if r["label"] == label)
            ax.scatter(np.full(len(values), label) + np.linspace(-.15, .15, len(values)), values,
                       s=20, alpha=.7, color=color, label=legend)
        ax.axhline(result["threshold"], linestyle="--", color="black", label="Alarm threshold")
        normal_count = result["FP"] + result["TN"]
        defect_count = result["FN"] + result["TP"]
        ax.set(title=f"{name}\nFP {result['FP']}/{normal_count}   FN {result['FN']}/{defect_count}\nAUROC {result['image_auroc']:.3f}",
               xticks=[0, 1], xticklabels=["Normal", "Defect"], xlim=(-.35, 1.35))
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Image anomaly score")
    axes[-1].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.savefig(out / "transfer_scores.png", dpi=160)
    plt.close(fig)


def main():
    train, cal, test, hashes = target_split()
    print("MPDD counts:", len(train), len(cal), dict(Counter(p.parent.name for p in test)), flush=True)
    torch.manual_seed(SEED)
    model, checkpoint = load_model()
    source_bank_size = len(model.memory_bank)
    cal_ab = score(model, cal)
    test_ab = score(model, test)
    threshold_b = float(np.quantile([r["score"] for r in cal_ab], .95, method="linear"))
    rebuild_bank(model, train, checkpoint["config"])
    cal_c = score(model, cal)
    threshold_c = float(np.quantile([r["score"] for r in cal_c], .95, method="linear"))
    test_c = score(model, test)

    out = output_dir("lesson18_mpdd")
    summaries, predictions, by_defect = [], [], []
    for condition, rows, threshold in [
        ("A_direct", test_ab, original_threshold()),
        ("B_recalibrate", test_ab, threshold_b),
        ("C_rebuild", test_c, threshold_c),
    ]:
        summary = dict(condition=condition, **metrics(rows, threshold))
        summaries.append(summary)
        decided = [dict(r, condition=condition, threshold=threshold, alarm=int(r["score"] > threshold)) for r in rows]
        predictions.extend(decided)
        for defect in sorted({r["defect"] for r in decided}):
            group = [r for r in decided if r["defect"] == defect]
            by_defect.append(dict(condition=condition, defect=defect, images=len(group),
                                  alarms=sum(r["alarm"] for r in group), errors=sum(r["label"] != r["alarm"] for r in group)))
        print(summary)
    write_csv(out / "comparison.csv", summaries)
    write_csv(out / "test_scores.csv", predictions)
    write_csv(out / "errors_by_defect.csv", by_defect)
    write_csv(out / "calibration_scores.csv", [dict(r, bank="source") for r in cal_ab] + [dict(r, bank="target") for r in cal_c])
    manifest = []
    for split, paths in [("train", train), ("calibration", cal), ("test", test)]:
        for path in paths:
            relative = path.relative_to(TARGET).as_posix()
            manifest.append(dict(path=relative, split=split, sha256=hashes[relative]))
    write_csv(out / "target_split.csv", manifest)
    save_json(out / "protocol.json", dict(seed=SEED, quantile=.95, image_size=[256, 256], source="MVTec AD / metal_nut",
              target="MPDD / metal_plate", source_bank_size=source_bank_size, target_bank_size=len(model.memory_bank),
              sampling_ratio=checkpoint["config"]["sampling_ratio"], target_train=len(train), target_calibration=len(cal),
              target_test=len(test), target_test_original_split=True, shared_backbone=checkpoint["config"]["backbone"]))
    plot_report(out, summaries, predictions)


if __name__ == "__main__":
    main()
