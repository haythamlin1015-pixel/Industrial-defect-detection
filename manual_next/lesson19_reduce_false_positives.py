"""Compare two PatchCore scoring changes on the existing metal_nut split."""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageEnhance
from scipy import ndimage

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import DATA, load_public_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FACTORS = (.70, .85, 1., 1.15, 1.30)
METHODS = {
    "patchcore": "Original PatchCore",
    "map_max": "Map max (control)",
    "roi_max": "Foreground map max",
    "top1_mean": "Top 1% map mean",
}
TOP_FRACTION = .01
ROI_PADDING = 4  # pixels at 256x256


def foreground_mask(image):
    """Find the largest bright object on the dark background, with edge padding."""
    gray = np.asarray(image.convert("L").resize((256, 256), Image.Resampling.BILINEAR))
    histogram = np.bincount(gray.ravel(), minlength=256).astype(float)
    values = np.arange(256)
    left = np.cumsum(histogram)
    right = gray.size - left
    numerator = np.square(np.cumsum(values * histogram) * gray.size - (values @ histogram) * left)
    variance = np.divide(numerator, left * right, out=np.zeros_like(left), where=(left > 0) & (right > 0))
    if not variance.any():
        raise ValueError("Foreground segmentation received a flat image")
    components, _ = ndimage.label(gray > variance.argmax())
    counts = np.bincount(components.ravel())
    counts[0] = 0
    foreground = ndimage.binary_fill_holes(components == counts.argmax())
    return ndimage.binary_dilation(foreground, iterations=ROI_PADDING)


def summarize_scores(original_score, heatmap, foreground):
    flat = heatmap.ravel()
    k = int(np.ceil(flat.size * TOP_FRACTION))
    top_values = np.partition(flat, flat.size - k)[-k:]
    return {
        "patchcore": original_score,
        "map_max": float(flat.max()),
        "roi_max": float(heatmap[foreground].max()),
        "top1_mean": float(top_values.mean()),
    }


def defect_mask(path):
    if path.parent.name == "good":
        return None
    mask_path = DATA / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
    with Image.open(mask_path) as mask:
        result = np.asarray(mask.convert("L").resize((256, 256), Image.Resampling.NEAREST)) > 0
    if not result.any():
        raise ValueError(f"Empty resized defect mask: {mask_path}")
    return result


def score_split(model, rows, factor):
    scored, coverage = [], []
    for row in rows:
        relative = Path(row["path"])
        image = open_rgb(DATA / relative)
        if factor != 1.:
            image = ImageEnhance.Brightness(image).enhance(factor)
        original, heatmap = predict(model, image)
        foreground = foreground_mask(image)
        label = int(relative.parent.name != "good")
        for method, score in summarize_scores(original, heatmap, foreground).items():
            scored.append(dict(path=row["path"], factor=factor, label=label, method=method, score=score))
        # Masks are used for diagnostics after scoring, never as prediction inputs.
        if row["split"] == "test":
            mask = defect_mask(relative)
            coverage.append(dict(path=row["path"], factor=factor, label=label, roi_fraction=float(foreground.mean()),
                                 defect_fraction_retained=float(foreground[mask].mean()) if mask is not None else ""))
    return scored, coverage


def plot_metrics(out, comparison):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for method, name in METHODS.items():
        subset = [r for r in comparison if r["method"] == method]
        for ax, key, label in zip(axes, ("FP", "FN"), ("False alarms / 22 normal images", "Misses / 93 defect images")):
            style = "--" if method == "map_max" else "-"
            ax.plot([r["factor"] for r in subset], [r[key] for r in subset], linestyle=style,
                    marker="o", label=name, alpha=.85)
            ax.set(xlabel="Digital brightness multiplier", ylabel=label, xticks=FACTORS)
            ax.yaxis.get_major_locator().set_params(integer=True)
            ax.grid(axis="y", alpha=.25)
    for ax, key in zip(axes, ("FP", "FN")):
        ax.set_ylim(-.35, max(1, max(r[key] for r in comparison)) + .45)
    if all(r["FN"] == 0 for r in comparison):
        axes[1].text(.5, .72, "All methods: zero misses", transform=axes[1].transAxes,
                     ha="center", color="#404040")
    axes[0].legend(fontsize=8)
    fig.suptitle("PatchCore scoring alternatives on MVTec AD metal nut")
    fig.savefig(out / "false_alarms_and_misses.png", dpi=160)
    plt.close(fig)


def main():
    rows = load_public_split()
    calibration = [r for r in rows if r["split"] == "calibration"]
    tests = [r for r in rows if r["split"] == "test"]
    model, _ = load_model()
    cal_scores, _ = score_split(model, calibration, 1.)
    thresholds = {method: float(np.quantile([r["score"] for r in cal_scores if r["method"] == method], .95))
                  for method in METHODS}
    original_recomputed_threshold = thresholds["patchcore"]
    thresholds["patchcore"] = original_threshold()
    out = output_dir("lesson19_false_positives")
    comparison, test_scores, coverage = [], [], []
    for factor in FACTORS:
        scored, roi = score_split(model, tests, factor)
        coverage.extend(roi)
        for r in scored:
            r["alarm"] = int(r["score"] > thresholds[r["method"]])
        test_scores.extend(scored)
        for method, threshold in thresholds.items():
            group = [r for r in scored if r["method"] == method]
            summary = dict(factor=factor, method=method, **metrics(group, threshold))
            comparison.append(summary)
            print(f"{factor:.2f} {method:12s} FP={summary['FP']:2d} FN={summary['FN']:2d} "
                  f"AUROC={summary['image_auroc']:.4f}", flush=True)
    write_csv(out / "comparison.csv", comparison)
    write_csv(out / "calibration_scores.csv", cal_scores)
    write_csv(out / "test_scores.csv", test_scores)
    write_csv(out / "roi_coverage.csv", coverage)
    save_json(out / "protocol.json", dict(calibration_images=len(calibration), test_images=len(tests),
              factors=FACTORS, thresholds=thresholds, original_recomputed_threshold=original_recomputed_threshold,
              top_fraction=TOP_FRACTION, roi_padding_px=ROI_PADDING,
              roi="grayscale Otsu, largest 4-connected bright region, fill holes, dilate", quantile=.95,
              note="Original checkpoint and split. Calibrate on unchanged normal calibration images only. "
                   "Test images repeat across factors. Existing benchmark used for exploratory comparison."))
    plot_metrics(out, comparison)


if __name__ == "__main__":
    main()
