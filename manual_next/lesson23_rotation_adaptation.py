"""Paired rotation experiment on the existing MVTec AD metal_nut split."""
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import DATA, load_public_split
from lesson18_mpdd_transfer import rebuild_bank, plt
from lesson21_rotation import check_defect_crops, rotate_image


BANK_ANGLES = (0, 90, 180, 270)
CAL_ANGLES = tuple(range(0, 360, 30))
TEST_ANGLES = (0, 15, 45, 75, 90, 135, 180, 225, 270, 315)
METHODS = {
    "original": "Original threshold",
    "recalibrated": "Threshold only",
    "tta_mean": "Four views: mean",
    "tta_min": "Four views: min",
    "bank_equal": "Four-view bank: same size",
    "bank_large": "Four-view bank: larger",
}


def rotate(image, angle):
    if angle % 360 == 270:
        return image.transpose(Image.Transpose.ROTATE_270)
    return rotate_image(image, angle % 360)


def four_scores(model, image):
    return [predict(model, rotate(image, angle))[0] for angle in BANK_ANGLES]


def score_source(model, split, angles):
    rows = []
    for path in split:
        image = open_rgb(DATA / path)
        category = Path(path).parent.name
        for angle in angles:
            views = four_scores(model, rotate(image, angle))
            shared = dict(path=path, defect=category, label=int(category != "good"), angle_deg=angle)
            for method, score in zip(tuple(METHODS)[:4], (views[0], views[0], np.mean(views), min(views))):
                rows.append(dict(shared, method=method, score=float(score)))
    return rows


def score_bank(model, name, split, angles):
    rows = []
    for path in split:
        image = open_rgb(DATA / path)
        category = Path(path).parent.name
        for angle in angles:
            rows.append(dict(path=path, defect=category, label=int(category != "good"), angle_deg=angle,
                             method=name, score=predict(model, rotate(image, angle))[0]))
    return rows


def benchmark(model, paths, names):
    images = [open_rgb(DATA / path) for path in paths[:40]]
    results = []
    for name in names:
        inference = four_scores if name == "tta_mean_min" else predict
        for image in images[:10]:
            inference(model, image)
        durations = []
        for image in images:
            torch.cuda.synchronize()
            start = time.perf_counter()
            values = inference(model, image)
            if name == "tta_mean_min":
                np.mean(values), min(values)
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
        results.append(dict(method=name, images=len(images), median_ms=float(np.median(durations)),
                            p95_ms=float(np.percentile(durations, 95))))
    return results


def clipping_check(paths):
    clipped = []
    for path in paths:
        relative = Path(path)
        category = relative.parent.name
        if category == "good":
            continue
        mask_path = DATA / "ground_truth" / category / f"{relative.stem}_mask.png"
        with Image.open(mask_path) as mask:
            defect = np.asarray(mask.convert("L")) > 0
        for angle in TEST_ANGLES:
            lost = check_defect_crops(defect, angle)
            if lost:
                clipped.append(dict(path=path, angle_deg=angle, mask_pixels_outside=lost))
    return clipped


def plot(out, rows):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, layout="constrained")
    order = range(len(TEST_ANGLES))
    for method, label in METHODS.items():
        points = [r for r in rows if r["method"] == method]
        for ax, metric in zip(axes, ("FP", "FN")):
            ax.plot(order, [r[metric] for r in points], marker="o", markersize=4, label=label)
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("False alarms / 22 normal images")
    axes[1].set_ylabel("Misses / 93 defect images")
    axes[1].set(xticks=order, xticklabels=[f"{angle}°" for angle in TEST_ANGLES], xlabel="Test image rotation")
    axes[0].legend(ncols=2, fontsize=8)
    fig.savefig(out / "rotation_comparison.png", dpi=155)
    plt.close(fig)


def compare_calibration_angles(out, calibration, scored):
    """Exploratory sensitivity check with two pooled, normal-only calibration ranges."""
    summaries = []
    for name in tuple(METHODS)[1:]:
        for scope, angles in [("all", CAL_ANGLES), ("right_angles", BANK_ANGLES)]:
            normal_scores = [r["score"] for r in calibration if r["method"] == name and r["angle_deg"] in angles]
            threshold = float(np.quantile(normal_scores, .95))
            for angle in TEST_ANGLES:
                subset = [r for r in scored if r["method"] == name and r["angle_deg"] == angle]
                summaries.append(dict(method=name, calibration_scope=scope, angle_deg=angle,
                                      normal_calibration_views=len(normal_scores), **metrics(subset, threshold)))
    write_csv(out / "calibration_sensitivity.csv", summaries)


def main():
    split = {name: [] for name in ("train", "calibration", "test")}
    for row in load_public_split():
        split[row["split"]].append(row["path"])
    out = output_dir("lesson23_rotation_adaptation")
    model, checkpoint = load_model()
    config = checkpoint["config"]
    bank_sizes = {name: len(model.memory_bank) for name in tuple(METHODS)[:4]}
    calibration = score_source(model, split["calibration"], CAL_ANGLES)
    scored = score_source(model, split["test"], TEST_ANGLES)
    timings = benchmark(model, split["test"], ("original", "tta_mean_min"))
    print("Original and four-view scoring complete.", flush=True)

    # Use the original bank size for one comparison and the original sampling rate for the other.
    augmented = list(product(split["train"], BANK_ANGLES))
    candidate_count = len(augmented) * 32 * 32
    same_size_ratio = (bank_sizes["original"] + .5) / candidate_count
    for name, ratio in [("bank_equal", same_size_ratio), ("bank_large", config["sampling_ratio"])]:
        torch.manual_seed(42)
        rebuild_bank(model, augmented, dict(config, sampling_ratio=ratio),
                     read_image=lambda pair: rotate(open_rgb(DATA / pair[0]), pair[1]))
        bank_sizes[name] = len(model.memory_bank)
        if name == "bank_equal" and bank_sizes[name] != bank_sizes["original"]:
            raise ValueError(f"Equal-size comparison has mismatched banks: {bank_sizes}")
        calibration.extend(score_bank(model, name, split["calibration"], CAL_ANGLES))
        scored.extend(score_bank(model, name, split["test"], TEST_ANGLES))
        timings.extend(benchmark(model, split["test"], (name,)))
        print(f"{name} complete: {bank_sizes[name]} patches.", flush=True)

    thresholds = {name: float(np.quantile([r["score"] for r in calibration if r["method"] == name], .95))
                  for name in METHODS}
    thresholds["original"] = original_threshold()
    summaries, defects = [], []
    for row in scored:
        row["alarm"] = int(row["score"] > thresholds[row["method"]])
    for name, angle in product(METHODS, TEST_ANGLES):
        subset = [r for r in scored if r["method"] == name and r["angle_deg"] == angle]
        summaries.append(dict(method=name, angle_deg=angle, **metrics(subset, thresholds[name])))
        for category in sorted({r["defect"] for r in subset if r["label"]}):
            group = [r for r in subset if r["defect"] == category]
            defects.append(dict(method=name, angle_deg=angle, defect=category, images=len(group),
                                FN=sum(not r["alarm"] for r in group)))
    clipped = clipping_check(split["test"])
    if clipped:
        write_csv(out / "defect_clipping.csv", clipped)
    write_csv(out / "comparison.csv", summaries)
    write_csv(out / "test_scores.csv", scored)
    write_csv(out / "calibration_scores.csv", calibration)
    write_csv(out / "misses_by_defect.csv", defects)
    write_csv(out / "latency.csv", timings)
    compare_calibration_angles(out, calibration, scored)
    save_json(out / "protocol.json", dict(bank_angles=BANK_ANGLES, calibration_angles=CAL_ANGLES,
              test_angles=TEST_ANGLES, bank_sizes=bank_sizes, thresholds=thresholds, seed=42,
              clipped_defect_views=len(clipped), calibration_rule="P95 pooled rotated normal scores, except saved baseline",
              latency_scope="40 predecoded images; includes four image rotations where applicable, GPU scores and map return",
              note="Repeated digital rotations of the same images. All methods use identical outer rotations."))
    plot(out, summaries)


if __name__ == "__main__":
    main()
