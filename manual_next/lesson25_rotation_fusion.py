"""Paired comparison of rotation score fusion, spatial fusion and pose alignment."""
import time
from itertools import product

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from common import load_model, metrics, open_rgb, output_dir, predict, save_json, write_csv
from data_inputs import DATA, load_public_split
from lesson18_mpdd_transfer import plt, rebuild_bank
from lesson23_rotation_adaptation import BANK_ANGLES, CAL_ANGLES, rotate

ANGLES = (0, 22, 45, 52, 82, 90)
METHODS = ("single", "score_mean", "score_median", "map_mean", "map_consensus2", "pose_align")
NAMES = ("Single", "Score mean", "Score median", "Aligned map mean", "Aligned map 2nd-highest", "Pose align")


def pose(image):
    gray = np.asarray(image.resize((192, 192)).convert("L"), dtype=float)
    edges = np.concatenate((gray[:12].ravel(), gray[-12:].ravel(), gray[:, :12].ravel(), gray[:, -12:].ravel()))
    center = np.median(edges)
    candidate = gray > center + max(12, 6 * np.median(np.abs(edges - center)))
    labels, count = ndimage.label(ndimage.binary_closing(candidate, iterations=2))
    if not count:
        return 0., 0.
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    yy, xx = np.nonzero(labels == sizes.argmax())
    if len(xx) < 500:
        return 0., 0.
    offsets = (xx - xx.mean()) - 1j * (yy - yy.mean())
    moment = np.mean(offsets**4)
    strength = abs(moment) / np.mean(np.abs(offsets)**4)
    return float(np.rad2deg(np.angle(moment)) / 4), float(strength)


def angle_delta(first, second):
    return (first - second + 45.) % 90. - 45.


def align(image, reference):
    angle, strength = pose(image)
    return rotate(image, angle_delta(reference, angle)) if strength else image


def four_views(model, image):
    return [predict(model, rotate(image, offset)) for offset in BANK_ANGLES]


def aggregate(views):
    scores = [score for score, _ in views]
    aligned = np.stack([np.rot90(heatmap, -index) for index, (_, heatmap) in enumerate(views)])
    return dict(single=scores[0], score_mean=float(np.mean(scores)), score_median=float(np.median(scores)),
                map_mean=float(aligned.mean(axis=0).max()), map_consensus2=float(np.partition(aligned, 2, axis=0)[2].max()))


def score(model, names, paths, angles, scorer):
    rows = []
    for path in paths:
        image = open_rgb(DATA / path)
        defect = path.split('/')[-2]
        for angle in angles:
            scores = scorer(model, rotate(image, angle))
            rows.extend(dict(path=path, defect=defect, label=int(defect != "good"), angle_deg=angle,
                             method=name, score=float(scores[name])) for name in names)
    return rows


def calibration_cutoffs(rows, method):
    subset = [row for row in rows if row['method'] == method]
    grouped = {}
    for row in subset:
        grouped[row['path']] = max(grouped.get(row['path'], -np.inf), row['score'])
    maxima = sorted(grouped.values())
    rank = int(np.ceil((len(maxima)+1)*.95))
    return {'pooled_q95': float(np.quantile([r['score'] for r in subset], .95)),
            'part_max_conformal_5pct': float(maxima[rank-1])}


def matched_recall(rows, required=84):
    target = sorted((r['score'] for r in rows if r['label']), reverse=True)[required-1]
    cutoff = float(np.nextafter(target, -np.inf))
    result = metrics(rows, cutoff)
    return dict(target_TP=required, diagnostic_threshold=cutoff, diagnostic_FP=result['FP'], diagnostic_TP=result['TP'])


def benchmark(model, images, runners):
    rows = []
    for name, runner in runners.items():
        for image in images[:10]:
            runner(model, image)
        elapsed = []
        for image in images:
            torch.cuda.synchronize()
            start = time.perf_counter()
            runner(model, image)
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter() - start) * 1000)
        rows.append(dict(method=name, images=len(images), median_ms=float(np.median(elapsed)), p95_ms=float(np.quantile(elapsed, .95))))
    return rows


def plot(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout='constrained')
    for name, display in zip(METHODS, NAMES, strict=True):
        points = [r for r in rows if r['method'] == name and r['policy'] == 'pooled_q95']
        axes[0].plot(ANGLES, [r['FP'] for r in points], '.-', label=display)
        axes[1].plot(ANGLES, [r['FN'] for r in points], '.-', label=display)
    for ax, title in zip(axes, ('False alarms / 22 normals', 'Misses / 93 defects'), strict=True):
        ax.set(xlabel='Digital rotation (degrees)', ylabel=title, xticks=ANGLES)
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    fig.savefig(out / 'fusion_comparison.png', dpi=150)
    plt.close(fig)


def main():
    paths = {name: [r['path'] for r in load_public_split() if r['split'] == name] for name in ('train', 'calibration', 'test')}
    out = output_dir('lesson25_rotation_fusion')
    model, checkpoint = load_model()
    first_runner = lambda detector, image: aggregate(four_views(detector, image))
    cal = score(model, METHODS[:-1], paths['calibration'], CAL_ANGLES, first_runner)
    print('Source-bank calibration complete', flush=True)
    test = score(model, METHODS[:-1], paths['test'], ANGLES, first_runner)
    print('Source-bank fusion comparison complete', flush=True)
    sample = [rotate(open_rgb(DATA/path), 45) for path in np.random.default_rng(42).permutation(paths['test'])[:40]]
    latency = benchmark(model, sample, {'single': predict, 'four_views_with_all_fusions': first_runner})
    train_poses = np.array([pose(open_rgb(DATA / path)) for path in paths['train']])
    reference = float(np.rad2deg(np.angle(np.sum(train_poses[:, 1] * np.exp(4j * np.deg2rad(train_poses[:, 0]))))) / 4)
    torch.manual_seed(42)
    rebuild_bank(model, paths['train'], checkpoint['config'], read_image=lambda path: align(open_rgb(DATA / path), reference))
    aligned_runner = lambda detector, image: dict(pose_align=predict(detector, align(image, reference))[0])
    cal += score(model, METHODS[-1:], paths['calibration'], CAL_ANGLES, aligned_runner)
    test += score(model, METHODS[-1:], paths['test'], ANGLES, aligned_runner)
    latency += benchmark(model, sample, {'pose_align': aligned_runner})
    cutoffs = {name: calibration_cutoffs(cal, name) for name in METHODS}
    summaries, diagnostic, misses = [], [], []
    for name, angle in product(METHODS, ANGLES):
        rows = [r for r in test if r['method'] == name and r['angle_deg'] == angle]
        diagnostic.append(dict(method=name, angle_deg=angle, **matched_recall(rows)))
        for policy, cutoff in cutoffs[name].items():
            summaries.append(dict(method=name, angle_deg=angle, policy=policy, **metrics(rows, cutoff)))
            misses.extend(dict(r, policy=policy, threshold=cutoff, error='FN' if r['label'] else 'FP')
                          for r in rows if (r['score'] > cutoff) != bool(r['label']))
    pose_rows = []
    for path in paths['test']:
        image = open_rgb(DATA/path)
        base, _ = pose(image)
        for angle in ANGLES:
            detected, strength = pose(rotate(image, angle))
            pose_rows.append(dict(path=path, defect=path.split('/')[-2], angle_deg=angle, strength=strength,
                                  equivariance_error_deg=abs(angle_delta(detected, base + angle))))
    for filename, data in [('test_scores', test), ('calibration_scores', cal), ('comparison', summaries),
                           ('matched_recall_diagnostic', diagnostic), ('errors', misses), ('latency', latency), ('pose', pose_rows)]:
        write_csv(out / f'{filename}.csv', data)
    save_json(out / 'protocol.json', dict(methods=METHODS, test_angles=ANGLES, calibration_angles=CAL_ANGLES,
              reference_deg=reference, aligned_bank_size=len(model.memory_bank), calibration_parts=len(paths['calibration']),
              notes='Same source bank except pose_align (aligned training normals only). Discrete matched-recall threshold uses test labels for diagnosis only. Part-max conformal controls marginal alarm probability over the calibration grid under exchangeability, not arbitrary poses.'))
    plot(out, summaries)
    for row in summaries:
        if row['angle_deg'] == 45:
            print(row, flush=True)


if __name__ == '__main__':
    main()
