"""Stress-test the existing MVTec AD metal-nut baseline with in-plane rotation."""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import DATA, load_public_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANGLES = (-30, -15, 0, 15, 30)
EXACT_ANGLES = (90, 180)


def rotate_image(image, degrees):
    if degrees == 0:
        return image
    if degrees == 90:
        return image.transpose(Image.Transpose.ROTATE_90)
    if degrees == 180:
        return image.transpose(Image.Transpose.ROTATE_180)
    pixels = np.asarray(image)
    corners = [pixels[y, x].reshape(-1, 3) for y in (slice(0, 24), slice(-24, None))
               for x in (slice(0, 24), slice(-24, None))]
    fill = tuple(int(v) for v in np.median(np.concatenate(corners), axis=0))
    return image.rotate(degrees, resample=Image.Resampling.BICUBIC, fillcolor=fill)


def check_defect_crops(defect, degrees):
    """Check whether any labelled defect pixel center falls outside the rotated canvas."""
    y, x = np.nonzero(defect)
    center_x, center_y = (defect.shape[1] - 1) / 2, (defect.shape[0] - 1) / 2
    x, y = x - center_x, y - center_y
    theta = np.deg2rad(degrees)
    new_x = x * np.cos(theta) + y * np.sin(theta) + center_x
    new_y = -x * np.sin(theta) + y * np.cos(theta) + center_y
    return int(((new_x < -.5) | (new_x >= defect.shape[1] - .5)
                | (new_y < -.5) | (new_y >= defect.shape[0] - .5)).sum())


def plot_results(out, summaries, example):
    fig, ax = plt.subplots(figsize=(7.3, 4.2), layout="constrained")
    angles = [r["angle_deg"] for r in summaries]
    positions = range(len(angles))
    for key, name, color in [("FP", "False alarms / 22 normal images", "#bc4e26"),
                             ("FN", "Misses / 93 defect images", "#167468")]:
        values = [r[key] for r in summaries]
        ax.plot(positions, values, "o-", color=color, label=name)
    maximum = max(1, max(max(r["FP"], r["FN"]) for r in summaries))
    ax.set(xlabel="Digital rotation (degrees; * = exact pixel rearrangement)", ylabel="Image count", xticks=positions,
           xticklabels=[f"{angle}*" if angle in EXACT_ANGLES else str(angle) for angle in angles],
           ylim=(-.5, maximum + .8), title="PatchCore under rotation | fixed model and threshold")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.savefig(out / "rotation_metrics.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), layout="constrained")
    threshold = summaries[0]["threshold"]
    for ax, angle, value in zip(axes, (0, example["angle_deg"]), (example["baseline_score"], example["score"])):
        ax.imshow(rotate_image(open_rgb(DATA / example["path"]), angle))
        ax.set_title(f"{angle:+d} deg | score {value:.2f}\n{'Alarm' if value > threshold else 'Pass'}")
        ax.axis("off")
    fig.suptitle(f"Same normal image | {example['path']} | threshold {threshold:.2f}", fontsize=10)
    fig.savefig(out / "rotation_example.png", dpi=160)
    plt.close(fig)


def main():
    rows = [r for r in load_public_split() if r["split"] == "test"]
    model, _ = load_model()
    threshold = original_threshold()
    out = output_dir("lesson21_rotation")
    observations, summaries, clipping = [], [], []
    for row in rows:
        relative = Path(row["path"])
        category = relative.parent.name
        label = int(category != "good")
        image = open_rgb(DATA / relative)
        if label:
            mask_path = DATA / "ground_truth" / category / f"{relative.stem}_mask.png"
            with Image.open(mask_path) as mask:
                defect = np.asarray(mask.convert("L")) > 0
            if defect.shape != (image.height, image.width) or not defect.any():
                raise ValueError(f"Invalid defect mask: {mask_path}")
        baseline, _ = predict(model, image)
        for angle in ANGLES + EXACT_ANGLES:
            score = baseline if angle == 0 else predict(model, rotate_image(image, angle))[0]
            observations.append(dict(path=row["path"], defect=category, label=label, angle_deg=angle,
                                     score=score, baseline_score=baseline, score_delta=score-baseline,
                                     alarm=int(score > threshold), original_alarm=int(baseline > threshold)))
            if label:
                lost = check_defect_crops(defect, angle)
                if lost:
                    clipping.append(dict(path=row["path"], angle_deg=angle, mask_pixels_outside=lost))
    for angle in ANGLES + EXACT_ANGLES:
        subset = [r for r in observations if r["angle_deg"] == angle]
        counts = metrics(subset, threshold)
        summary = dict(angle_deg=angle, **counts,
                       newly_false_positive=sum(r["label"] == 0 and not r["original_alarm"] and r["alarm"] for r in subset),
                       resolved_false_positive=sum(r["label"] == 0 and r["original_alarm"] and not r["alarm"] for r in subset))
        summaries.append(summary)
        print(summary, flush=True)
    write_csv(out / "comparison.csv", summaries)
    write_csv(out / "scores.csv", observations)
    if clipping:
        write_csv(out / "defect_clipping.csv", clipping)
    save_json(out / "protocol.json", dict(angles=ANGLES + EXACT_ANGLES, exact_angles=EXACT_ANGLES,
              threshold=threshold, unique_images=len(rows),
              evaluations=len(observations), cropped_defect_cases=len(clipping),
              note="Paired digital rotation, positive counterclockwise, original size. Right angles use exact pixel rearrangement; "
                   "other angles use bicubic resampling and corner-median fill. "
                   "Masks used only after scoring to check cropping. No new calibration or fitting."))
    normal_rotated = [r for r in observations if r["label"] == 0 and r["angle_deg"] in EXACT_ANGLES]
    example = max(normal_rotated, key=lambda r: (not r["original_alarm"] and r["alarm"], r["score_delta"]))
    save_json(out / "example.json", example)
    plot_results(out, summaries, example)


if __name__ == "__main__":
    main()
