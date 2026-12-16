"""Evaluate the MVTec AD metal-nut model on the official M2 screw Head split."""
import hashlib
import random
from collections import Counter
from functools import partial

import numpy as np
import torch
from scipy import ndimage

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import DATA, ROOT, load_public_split
from lesson18_mpdd_transfer import plot_report, plt, rebuild_bank


TARGET = ROOT / "data" / "m2_head_v2" / "HEAD"
ARCHIVE_SHA256 = "66c9cb4c5f4d19ebe59e634eb716ce85bac6c01a782866e8cb1e3d6469da3416"
DATASET_URL = "https://data.mendeley.com/datasets/2y6mcsyrpy/2"
SEED = 42
TRAIN_COUNT = 176
CALIBRATION_COUNT = 44
SEARCH = (195, 230, 425, 460)
CROP_PADDING = 19


def head_bounds(image):
    """Approximate the screw-head bounds in the fixture's central search area."""
    x0, y0, _, _ = SEARCH
    labels, count = ndimage.label(np.asarray(image.crop(SEARCH).convert("L")) > 65)
    if count == 0:
        return None
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    y, x = np.nonzero(labels == areas.argmax())
    return x0 + int(x.min()), y0 + int(y.min()), x0 + int(x.max()) + 1, y0 + int(y.max()) + 1


def fixed_crop_from_train(paths):
    bounds = [head_bounds(open_rgb(path)) for path in paths]
    if None in bounds:
        raise ValueError("Unable to establish the head location on normal training images")
    x0, y0 = min(b[0] for b in bounds), min(b[1] for b in bounds)
    x1, y1 = max(b[2] for b in bounds), max(b[3] for b in bounds)
    size = max(x1 - x0, y1 - y0) + 2 * CROP_PADDING
    left, top = (x0 + x1 - size) // 2, (y0 + y1 - size) // 2
    return left, top, left + size, top + size


def read_crop(path, crop):
    return open_rgb(path).crop(crop)


def target_split():
    original_train = sorted((TARGET / "Train" / "OK").glob("*.BMP"))
    test_ok = sorted((TARGET / "Test" / "OK").glob("*.BMP"))
    test_ng = sorted((TARGET / "Test" / "NG").glob("*.BMP"))
    if tuple(map(len, (original_train, test_ok, test_ng))) != (1000, 257, 279):
        raise ValueError("M2 Head image counts differ from the official split")
    source_hashes = {r["sha256"].lower() for r in load_public_split()}
    seen, hashes = set(), {}
    for path in original_train + test_ok + test_ng:
        image = open_rgb(path)
        if image.size != (640, 640):
            raise ValueError(f"Unexpected M2 image dimensions: {path}")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Exact duplicate M2 image: {path}")
        seen.add(digest)
        hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[path] in source_hashes:
            raise ValueError(f"Image also appears in the MVTec AD source: {path}")
    shuffled = original_train.copy()
    random.Random(SEED).shuffle(shuffled)
    return (sorted(shuffled[:TRAIN_COUNT]), sorted(shuffled[TRAIN_COUNT:TRAIN_COUNT + CALIBRATION_COUNT]),
            test_ok + test_ng, sorted(shuffled[TRAIN_COUNT + CALIBRATION_COUNT:]), hashes)


def score(model, paths, load_image):
    return [dict(path=p.relative_to(TARGET).as_posix(), label=int(p.parent.name == "NG"),
                 score=predict(model, load_image(p))[0]) for p in paths]


def quantile(scored):
    return float(np.quantile([row["score"] for row in scored], .95, method="linear"))


def plot_samples(out, test, load_image):
    normal = next(p for p in test if p.parent.name == "OK")
    defective = next(p for p in test if p.parent.name == "NG")
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.5), layout="constrained")
    for row, (source, target, label) in enumerate([
        (DATA / "test/good/000.png", normal, "Normal"),
        (DATA / "test/scratch/000.png", defective, "Defect"),
    ]):
        for ax, img, title in zip(axes[row], (open_rgb(source), open_rgb(target), load_image(target)),
                                  ("MVTec AD | Metal nut", "M2 Head | Full frame", "M2 Head | Fixed crop")):
            ax.imshow(img)
            ax.set_title(f"{title}\n{label}", fontsize=10)
            ax.axis("off")
    fig.savefig(out / "top_view_comparison.png", dpi=160)
    plt.close(fig)


def main():
    train, cal, test, unused, hashes = target_split()
    crop = fixed_crop_from_train(train)
    load_image = partial(read_crop, crop=crop)
    # An approximate bright-region check is recorded for review and never filters evaluation images.
    crop_checks = []
    for p in test:
        b = head_bounds(open_rgb(p))
        contained = b is not None and crop[0] <= b[0] and crop[1] <= b[1] and crop[2] >= b[2] and crop[3] >= b[3]
        crop_checks.append(dict(path=p.relative_to(TARGET).as_posix(), label=int(p.parent.name == "NG"),
                                bright_region_found=int(b is not None), bright_region_inside_crop=int(contained)))
    print("M2 Head split:", len(train), len(cal), dict(Counter(p.parent.name for p in test)), "crop:", crop, flush=True)

    out = output_dir("lesson22_m2_head")
    torch.manual_seed(SEED)
    model, checkpoint = load_model()
    cal_ab = score(model, cal, load_image)
    threshold_b = quantile(cal_ab)
    test_ab = score(model, test, load_image)
    print("A/B scores complete. Rebuilding the memory bank from target normals.", flush=True)
    rebuild_bank(model, train, checkpoint["config"], read_image=load_image)
    cal_c = score(model, cal, load_image)
    threshold_c = quantile(cal_c)
    test_c = score(model, test, load_image)
    summaries, predictions = [], []
    for name, rows, threshold in [
        ("A_direct", test_ab, original_threshold()),
        ("B_recalibrate", test_ab, threshold_b),
        ("C_rebuild", test_c, threshold_c),
    ]:
        summary = dict(condition=name, **metrics(rows, threshold))
        summaries.append(summary)
        predictions.extend(dict(r, condition=name, threshold=threshold, alarm=int(r["score"] > threshold)) for r in rows)
        print(summary, flush=True)
    write_csv(out / "comparison.csv", summaries)
    write_csv(out / "test_scores.csv", predictions)
    write_csv(out / "calibration_scores.csv", [dict(r, bank="source") for r in cal_ab] + [dict(r, bank="target") for r in cal_c])
    write_csv(out / "crop_checks.csv", crop_checks)
    write_csv(out / "target_split.csv", [dict(split=split, path=p.relative_to(TARGET).as_posix(), sha256=hashes[p])
                                         for split, paths in [("train", train), ("calibration", cal), ("test", test), ("unused", unused)]
                                         for p in paths])
    save_json(out / "protocol.json", dict(source="MVTec AD / metal_nut", target="M2 screw defect detection v2 / Head",
              target_url=DATASET_URL, target_doi="10.17632/2y6mcsyrpy.2", archive_sha256=ARCHIVE_SHA256,
              seed=SEED, crop_xyxy=crop, crop_basis="Selected target normal training images only",
              target_train=len(train), target_calibration=len(cal), target_test=len(test), unused_target_train=len(unused),
              quantile=.95, image_size=checkpoint["config"]["image_size"], target_bank_size=len(model.memory_bank),
              note="OK/NG image labels only. Physical identities and defect subtypes unavailable. No exact pixel duplicates."))
    plot_report(out, summaries, predictions, title="PatchCore transfer | MVTec AD metal nut to M2 screw head (top view)")
    plot_samples(out, test, load_image)


if __name__ == "__main__":
    main()
