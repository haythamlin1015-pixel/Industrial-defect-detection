"""Compare full-size rotation with rotation at the model's input size."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import load_model, metrics, open_rgb, output_dir, predict, read_csv, save_json, write_csv
from data_inputs import DATA, ROOT, load_public_split
from lesson18_mpdd_transfer import plt, rebuild_bank
from lesson25_rotation_fusion import ANGLES, CAL_ANGLES, aggregate, align, angle_delta, benchmark, four_views, matched_recall, pose, rotate, score

INPUT_SIZE = (256, 256)
METHOD = 'align256'
BASELINES = ('score_mean', 'pose_align')


def align_small(image, reference):
    measured, strength = pose(image)
    small = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    if not strength:
        return small
    pixels = np.asarray(small)
    sides = (slice(0, 9), slice(-9, None))
    fill = tuple(map(int, np.median(np.concatenate([pixels[y, x].reshape(-1, 3) for y, x in product(sides, repeat=2)]), axis=0)))
    return small.rotate(angle_delta(reference, measured), resample=Image.Resampling.BICUBIC, fillcolor=fill)


def old_scores(directory):
    splits = []
    for filename in ('calibration_scores.csv', 'test_scores.csv'):
        splits.append([dict(row, score=float(row['score']), angle_deg=int(row['angle_deg']), label=int(row['label']))
                       for row in read_csv(directory / filename) if row['method'] in BASELINES])
    return splits


def compare(out, calibration, tested):
    methods = (*BASELINES, METHOD)
    thresholds = {name: float(np.quantile([row['score'] for row in calibration if row['method'] == name], .95))
                  for name in methods}
    comparison, diagnoses, mistakes, category = [], [], [], []
    for method, angle in product(methods, ANGLES):
        subset = [row for row in tested if row['method'] == method and row['angle_deg'] == angle]
        if len(subset) != 115 or len({row['path'] for row in subset}) != 115:
            raise ValueError(f'Incomplete or duplicated test predictions: {method}, {angle}')
        cutoff = thresholds[method]
        comparison.append(dict(method=method, angle_deg=angle, **metrics(subset, cutoff)))
        diagnoses.append(dict(method=method, angle_deg=angle, **matched_recall(subset)))
        mistakes.extend(dict(row, threshold=cutoff, error='FN' if row['label'] else 'FP')
                        for row in subset if (row['score'] > cutoff) != bool(row['label']))
        for defect in sorted({row['defect'] for row in subset if row['label']}):
            group = [row for row in subset if row['defect'] == defect]
            category.append(dict(method=method, angle_deg=angle, defect=defect, n=len(group),
                                 FN=sum(row['score'] <= cutoff for row in group)))
    for name, rows in [('comparison', comparison), ('matched_recall_diagnostic', diagnoses), ('errors', mistakes),
                       ('by_defect', category), ('calibration_scores', calibration), ('test_scores', tested)]:
        write_csv(out / f'{name}.csv', rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for name, display in zip(methods, ('Four-view score mean', 'Align at 700', 'Align at 256'), strict=True):
        rows = [row for row in comparison if row['method'] == name]
        for ax, metric, text in zip(axes, ('FP', 'FN'), ('False alarms / 22 normals', 'Misses / 93 defects'), strict=True):
            ax.plot(ANGLES, [row[metric] for row in rows], 'o-', markersize=4, label=display)
            ax.set(xticks=ANGLES, xlabel='Digital rotation (degrees)', ylabel=text)
            ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    fig.savefig(out / 'fast_alignment_comparison.png', dpi=150)
    plt.close(fig)
    for row in comparison:
        print(row, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline_dir', type=Path)
    previous = parser.parse_args().baseline_dir.resolve()
    prior = json.loads((previous / 'protocol.json').read_text(encoding='utf-8'))
    reference = prior['reference_deg']
    paths = {name: [row['path'] for row in load_public_split() if row['split'] == name]
             for name in ('train', 'calibration', 'test')}
    calibration, tested = old_scores(previous)
    for rows, split, grid in ((calibration, 'calibration', CAL_ANGLES), (tested, 'test', ANGLES)):
        expected = {(name, path, angle) for name, path, angle in product(BASELINES, paths[split], grid)}
        if len(rows) != len(expected) or {(r['method'], r['path'], r['angle_deg']) for r in rows} != expected:
            raise ValueError(f'Baseline scores do not match current {split} split and angles')
    out = output_dir('lesson26_fast_alignment')
    model, checkpoint = load_model()
    original_size = len(model.memory_bank)
    sample = [rotate(open_rgb(DATA / path), 45) for path in np.random.default_rng(42).permutation(paths['test'])[:40]]
    raw_runners = {'single': predict, 'four_score_mean': lambda detector, image:
                   float(np.mean([value for value, _ in four_views(detector, image)]))}
    latency = benchmark(model, sample, raw_runners)
    torch.manual_seed(42)
    rebuild_bank(model, paths['train'], checkpoint['config'], read_image=lambda path: align_small(open_rgb(DATA / path), reference))
    if len(model.memory_bank) != original_size or original_size != prior['aligned_bank_size']:
        raise ValueError('Memory bank sizes do not match')
    runner = lambda detector, image: {METHOD: predict(detector, align_small(image, reference))[0]}
    calibration += score(model, (METHOD,), paths['calibration'], CAL_ANGLES, runner)
    print('256 alignment calibration complete', flush=True)
    tested += score(model, (METHOD,), paths['test'], ANGLES, runner)
    print('256 alignment test scoring complete', flush=True)
    latency += benchmark(model, sample, {'align700': lambda detector, image: predict(detector, align(image, reference)),
                                         METHOD: runner})
    write_csv(out / 'latency.csv', latency)
    compare(out, calibration, tested)
    torch.save({'memory_bank': model.memory_bank.detach().cpu(), 'reference_deg': reference, 'input_size': INPUT_SIZE},
               out / 'aligned_memory_bank.pt')
    save_json(out / 'protocol.json', dict(baseline_results=previous.relative_to(ROOT).as_posix(), angles=ANGLES,
              calibration_angles=CAL_ANGLES, threshold='pooled normal-only q95', memory_bank_size=original_size,
              reference_deg=reference, train='176 existing source normal images, align before rebuilding',
              timing='Predecoded 45-degree images, 10 warmups, 40 samples per method. Both alignment timings use the 256 bank (same shape as 700 bank).',
              checkpoint='results/patchcore/model.pt provides frozen feature extractor; replace its memory_bank with aligned_memory_bank.pt'))


if __name__ == '__main__':
    main()
