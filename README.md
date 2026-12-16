# Industrial Defect Detection with PatchCore

I used PatchCore as an engineering baseline for inspecting metal fasteners. The main question was whether I could reduce false alarms without missing more defective parts, and how much work it takes to bring the detector to a new product.

## Visual Results

![Brightness sensitivity and error counts after a 45-degree digital rotation](figures/patchcore_results.png)

The brightness sweep uses a fixed threshold. The rotation comparison reports false alarms among 22 normal images and misses among 93 defective images. [Brightness data](evidence/brightness.csv) · [Rotation data](evidence/fast_alignment.csv)

![Image AUROC for direct transfer and rebuilt normal banks](figures/patchcore_transfer.png)

The rebuilt banks were fitted on target normal parts. These results measure target adaptation and use a separate test set for each target. [M2 results](evidence/m2_transfer.csv) · [CSEM results](evidence/csem_screw_transfer.csv)

## Experiments

- **Established a baseline.** I compared PatchCore, PaDiM, EfficientAD, and SimpleNet on the same MVTec AD metal-nut split: 176 normal training images, 44 separate normal calibration images, and 115 test images. Each method used its own 95th-percentile calibration threshold.
- **Investigated false positives.** Raising digital brightness by 30% increased PatchCore false alarms from 3 to 8 out of 22 normal images at the same threshold. Restricting the heatmap score to the part region or averaging its top 1% did not improve the original-lighting baseline. These are digital brightness tests; they do not establish that physical glare caused the errors.
- **Separated direct transfer, threshold calibration, and memory-bank adaptation.** A new threshold changed the number of alarms but could not repair poor score rankings. Rebuilding the bank from target normal parts improved rankings while keeping the feature extractor frozen.
- **Tested rotation handling and measured the cost.** I compared rotated training banks, four-view score fusion, spatial heatmap fusion, and contour-based pose alignment. I then moved the alignment rotation from full resolution to model input resolution and checked which defects the faster version missed.

## MVTec AD Metal Nut Baseline

| Method | Image AUROC | False alarms / 22 | Misses / 93 | Median latency |
|---|---:|---:|---:|---:|
| PatchCore | 1.0000 | 3 | 0 | 5.89 ms |
| PaDiM | 0.9487 | 4 | 8 | 3.65 ms |
| EfficientAD | 0.9594 | 2 | 7 | 5.78 ms |
| SimpleNet | 0.9990 | 5 | 0 | 10.90 ms |

Latency is batch-one on an RTX 4070 Ti SUPER, excluding disk I/O, decoding, and model loading. EfficientAD used a 2,000-step training budget. These are results for the tested configurations on one split.

## Results

| Target | Direct transfer AUROC | Threshold-only AUROC | Rebuilt bank AUROC | Rebuilt bank false alarms / misses |
|---|---:|---:|---:|---|
| M2 top-view screw head | 0.4577 | 0.4577 | 0.9733 | 27/257 false alarms; 9/279 misses |
| CSEM top-view slotted screw | 0.0665 | 0.0665 | 0.9695 | 1/19 false alarms; 3/19 misses |

The rebuilt banks used only target normal examples for fitting and separate normals for calibration. These are **target adaptation** results on held-out samples. The CSEM screw test was split by physical part, with four lighting images scored per part. Its adapted detector ranked whole parts well, but the fused heatmap peak hit the annotated defect in only 2 of 19 defective parts. The separate washer test has no normal test parts, so it only supports reporting defect localization and alarms on defective parts.

| 45-degree digital rotation | False alarms / 22 | Misses / 93 | Scratch misses / 23 | Median latency |
|---|---:|---:|---:|---:|
| Four-view score mean | 7 | 9 | 4 | 26.57 ms |
| Full-resolution alignment and rebuilt bank | 1 | 6 | 3 | 48.90 ms |
| Input-resolution alignment and rebuilt bank | 2 | 9 | 5 | 24.76 ms |

With the same 84/93 detections, the arithmetic mean had the fewest false alarms among the tested four-view fusion rules. The 256×256 alignment pipeline cut median latency by about 49% relative to full-resolution alignment, at the cost of two additional scratch misses. The alignment table uses a separate, paired timing run on 40 predecoded rotated inputs. The rotation tests use digitally transformed images, so they do not establish on-line production performance.

## Repository Guide

- `manual_next/` contains the experiment code for brightness, scoring rules, transfer, rotation, and alignment.
- `evidence/` contains recorded metrics, protocols, and selected diagnostic tables.
- `manifests/metal_nut_split.csv` records the fitting, calibration, and test membership for the original benchmark.
- [Reproduction notes](REPRODUCE.md) explain how to supply the data and run the experiments.

I used the existing anomalib implementation of [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html). My contribution here is the experimental workflow, calibration and transfer comparisons, error analysis, and alignment variants.
