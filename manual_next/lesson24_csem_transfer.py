"""PatchCore transfer to CSEM-MISD fasteners, grouped by physical part."""
import argparse
import hashlib
import io
import re
import tarfile
from collections import Counter
from functools import partial
from pathlib import PurePosixPath

import matplotlib
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from common import load_model, metrics, open_rgb, original_threshold, output_dir, predict, save_json, write_csv
from data_inputs import DATA, ROOT
from lesson18_mpdd_transfer import rebuild_bank

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIGHTS = (401, 404, 407, 410)
RULES = (*map(str, LIGHTS), "mean4")
MD5 = {"washer": "fb7149e17d4a7f723bc34858fef683bc", "screw": "3c2c97d986be8475877ecff1b43ddc0d"}
SEED = 42


def mask_image(payload):
    with Image.open(io.BytesIO(payload)) as image:
        full = image.convert("L")
        return np.asarray(full.resize((256, 256), Image.Resampling.NEAREST)) > 0, int(full.getextrema()[1] > 0)


def read_parts(kind, archive):
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != MD5[kind]:
        raise ValueError(f"Archive checksum mismatch: {digest}")
    members, listed = {}, set()
    with tarfile.open(archive, "r|gz") as source:
        for item in source:
            path = PurePosixPath(item.name)
            if len(path.parts) == 3 and item.isdir() and path.parts[1] in {"Train", "Test"}:
                listed.add(tuple(path.parts[1:]))
            if not item.isfile() or len(path.parts) != 4:
                continue
            group, part_id = path.parts[1:3]
            if group not in {"Train", "Test"}:
                continue
            match = re.fullmatch(fr"{kind}_{part_id}_(\d{{3}}|segmentation|mask)\.png", path.name, re.I)
            if not match:
                continue
            code = match[1].lower()
            key = int(code) if code.isdigit() else code
            if isinstance(key, int) and key not in LIGHTS:
                continue
            saved = members.setdefault((group, part_id), {})
            if key in saved:
                raise ValueError(f"Duplicate file: {path}")
            saved[key] = source.extractfile(item).read()
    if set(members) != listed or {group for group, _ in members} != {"Train", "Test"}:
        raise ValueError(f"Unexpected annotated part inventory: {Counter(group for group, _ in members)}")
    parts = {}
    for (group, part_id), images in sorted(members.items()):
        if part_id in parts or set(LIGHTS).difference(images) or "segmentation" not in images:
            raise ValueError(f"Duplicate part or missing view: {group}/{part_id}")
        foreground, _ = mask_image(images["segmentation"])
        defect, label = mask_image(images["mask"]) if "mask" in images else (np.zeros_like(foreground), 0)
        parts[part_id] = dict(group=group, images=images, foreground=foreground, defect=defect, label=label)
    if kind == "washer" and any(not part["label"] for part in parts.values()):
        raise ValueError("Mask-derived labels disagree with published counts")
    return parts


def read_view(sample, parts):
    part_id, light = sample
    with Image.open(io.BytesIO(parts[part_id]["images"][light])) as image:
        return image.convert("RGB")


def score_parts(model, parts, ids):
    rows, maps = [], {}
    for part_id in ids:
        scores, heatmaps = zip(*(predict(model, read_view((part_id, light), parts)) for light in LIGHTS), strict=True)
        for rule, score, heatmap in zip(RULES, (*scores, float(np.mean(scores))),
                                         (*heatmaps, np.mean(heatmaps, axis=0)), strict=True):
            rows.append(dict(part_id=part_id, label=parts[part_id]["label"], lighting=rule, score=score))
            maps[part_id, rule] = heatmap
    return rows, maps


def localize(parts, maps, bank):
    rows = []
    for (part_id, rule), heatmap in maps.items():
        part = parts[part_id]
        foreground = part["foreground"] | part["defect"]
        mask, scores = part["defect"][foreground], heatmap[foreground]
        if mask.any() and not mask.all():
            rows.append(dict(bank=bank, part_id=part_id, lighting=rule,
                             pixel_auroc=float(roc_auc_score(mask, scores)), peak_hit=int(mask[np.argmax(scores)])))
    return rows


def plot_examples(out, kind, parts, maps, loc, target_maps):
    fused = sorted((row for row in loc if row["lighting"] == "mean4"), key=lambda row: row["pixel_auroc"])
    chosen = [(fused[0]["part_id"], "Worst localization"), (fused[len(fused)//2]["part_id"], "Median localization")]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), layout="constrained")
    for ax, path, title in zip(axes[0], ("test/good/000.png", "test/scratch/000.png"),
                               ("MVTec nut | normal", "MVTec nut | scratch")):
        ax.imshow(open_rgb(DATA / path))
        ax.set_title(title)
    for axs, (part_id, description) in zip(axes[1:], chosen, strict=True):
        part = parts[part_id]
        for ax, light in zip(axs[:2], LIGHTS[:2], strict=True):
            ax.imshow(read_view((part_id, light), parts))
            ax.set_title(f"{kind.title()} {part_id} | light {light}")
        for ax in axs[2:]:
            ax.imshow(read_view((part_id, LIGHTS[0]), parts).resize((256, 256)))
        axs[3].imshow(maps[part_id, "mean4"], alpha=.55, cmap="magma")
        if target_maps:
            axs[2].imshow(target_maps[part_id, "mean4"], alpha=.55, cmap="magma")
        for ax in axs[2:]:
            ax.contour(part["defect"], [.5], colors="cyan", linewidths=1)
        axs[2].set_title("Target bank" if target_maps else "Defect outline")
        axs[3].set_title(f"Source bank | {description}")
    for ax in axes.flat:
        ax.axis("off")
    fig.savefig(out / "samples.png", dpi=150)
    plt.close(fig)


def plot_part_metrics(out, summaries, rows):
    selected = [r for r in summaries if r["lighting"] == "mean4"]
    fig, axes = plt.subplots(1, len(selected), figsize=(11, 4), layout="constrained", sharey=True)
    for ax, result in zip(axes, selected, strict=True):
        condition = result["condition"]
        for label, color in ((0, "#08786f"), (1, "#cb5229")):
            scores = sorted(r["score"] for r in rows if r["condition"] == condition and r["lighting"] == "mean4"
                            and r["split"] == "test" and r["label"] == label)
            ax.scatter(label + np.linspace(-.14, .14, len(scores)), scores, color=color, s=24, alpha=.8)
        ax.axhline(result["threshold"], ls="--", color="black")
        ax.set(xticks=[0, 1], xticklabels=["Normal part", "Defective part"], xlim=(-.35, 1.35),
               title=f"{condition}\nFP {result['FP']}, FN {result['FN']} | AUROC {result['image_auroc']:.3f}")
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Four-light mean anomaly score")
    fig.savefig(out / "transfer_scores.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=list(MD5))
    kind = parser.parse_args().kind
    parts = read_parts(kind, ROOT / "downloads" / f"csem_{kind}.tar.gz")
    print(f"Archive inventory: {Counter((p['group'], p['label'], 'mask' in p['images']) for p in parts.values())}", flush=True)
    test_ids = [part_id for part_id, part in parts.items() if part["group"] == "Test"]
    normal_ids = [part_id for part_id, part in parts.items() if part["group"] == "Train" and not part["label"]]
    permuted = np.random.default_rng(SEED).permutation(normal_ids).tolist()
    cal_count = max(1, round(len(normal_ids) / 3)) if normal_ids else 0
    cal_ids, bank_ids = permuted[:cal_count], permuted[cal_count:]
    if kind == "screw" and (not cal_ids or not bank_ids or {parts[i]["label"] for i in test_ids} != {0, 1}):
        raise ValueError("Test and calibration need both classes, and normals only, respectively")
    print(f"Parts: bank/cal/test={len(bank_ids)}/{len(cal_ids)}/{len(test_ids)}, test labels={Counter(parts[i]['label'] for i in test_ids)}", flush=True)
    torch.manual_seed(SEED)
    out = output_dir(f"lesson24_csem_{kind}")
    model, checkpoint = load_model()
    base_rows, base_maps = score_parts(model, parts, test_ids)
    base_cal, _ = score_parts(model, parts, cal_ids)
    source_loc = localize(parts, base_maps, "source")
    rows, summaries, loc, target_maps = [], [], source_loc.copy(), {}
    for condition in ("A_direct", "B_recalibrate", "C_rebuild"):
        if not cal_ids and condition != "A_direct":
            continue
        test, cal = base_rows, base_cal if condition != "A_direct" else []
        if condition == "C_rebuild":
            rebuild_bank(model, [(part_id, light) for part_id in bank_ids for light in LIGHTS], checkpoint["config"],
                         read_image=partial(read_view, parts=parts))
            test, target_maps = score_parts(model, parts, test_ids)
            cal, _ = score_parts(model, parts, cal_ids)
            loc.extend(localize(parts, target_maps, "target"))
        rows.extend(dict(row, condition=condition, split="calibration", threshold="", alarm="") for row in cal)
        for rule in RULES:
            cal_values = [r["score"] for r in cal if r["lighting"] == rule]
            cutoff = float(np.quantile(cal_values, .95)) if cal_values else original_threshold()
            selected = [r for r in test if r["lighting"] == rule]
            rows.extend(dict(row, condition=condition, split="test", threshold=cutoff,
                             alarm=int(row["score"] > cutoff)) for row in selected)
            if kind == "screw":
                summaries.append(dict(condition=condition, lighting=rule, **metrics(selected, cutoff)))
    if summaries:
        write_csv(out / "image_metrics.csv", summaries)
        plot_part_metrics(out, summaries, rows)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "localization_by_part.csv", loc)
    localized = []
    for bank in sorted({row["bank"] for row in loc}):
        for rule in RULES:
            subset = [row for row in loc if row["lighting"] == rule and row["bank"] == bank]
            localized.append(dict(bank=bank, lighting=rule, n_parts=len(subset),
                                  mean_pixel_auroc=float(np.mean([r["pixel_auroc"] for r in subset])),
                                  peak_hits=sum(r["peak_hit"] for r in subset)))
    write_csv(out / "localization_summary.csv", localized)
    write_csv(out / "parts.csv", [dict(part_id=i, original_split=p["group"], label=p["label"],
                                      mask_file=int("mask" in p["images"]), experiment_split="bank" if i in bank_ids
                                      else "calibration" if i in cal_ids else "test" if i in test_ids else "unused")
                                 for i, p in parts.items()])
    save_json(out / "protocol.json", dict(dataset="CSEM-MISD v0.2.0", doi="10.5281/zenodo.7410513", kind=kind,
              archive_md5=MD5[kind], seed=SEED, lights=LIGHTS, cutoff="normal calibration q95 per rule or original cutoff",
              map_metric="Equal-weight mean of per-part AUROC on foreground union defect mask; no map threshold",
              n_bank_parts=len(bank_ids), n_calibration_parts=len(cal_ids), n_test_parts=len(test_ids),
              target_bank_embeddings=len(model.memory_bank) if bank_ids else None,
              caveat="Washers are all defective; image FPR and AUROC cannot be estimated. Four photos are one part."))
    plot_examples(out, kind, parts, base_maps, source_loc, target_maps)
    for row in summaries + localized:
        print(row, flush=True)


if __name__ == "__main__":
    main()
