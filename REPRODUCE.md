# Reproduction

The original environment used Python 3.12, PyTorch 2.11 with CUDA 12.8, torchvision 0.26, and anomalib 2.6.2. Install the matching CUDA builds of PyTorch and torchvision from the PyTorch wheel index, then install `anomalib==2.6.2`, `numpy`, `pillow`, `scikit-learn`, `matplotlib`, and `scipy`. These scripts expect a CUDA GPU.

1. Download the [MVTec AD metal_nut category](https://www.mvtec.com/company/research/datasets/mvtec-ad) from its publisher and extract it to `data/metal_nut/`, with its `train/`, `test/`, and `ground_truth/` directories intact.
2. From the repository root, copy `manifests/metal_nut_split.csv` to `data/original_split_manifest.csv`. The pinned split keeps fitting, calibration, and test images disjoint.
3. Run `python manual_next/fit_patchcore.py`. The first run may download the pretrained Wide ResNet-50-2 backbone. It builds the normal bank, calibrates the threshold, and writes the local checkpoint and metrics.

| Experiment | Command or prerequisite |
|---|---|
| Brightness stress test | `python manual_next/lesson15_brightness.py` |
| False-positive scoring variants | `python manual_next/lesson19_reduce_false_positives.py` |
| Rotation and four-direction bank | `python manual_next/lesson23_rotation_adaptation.py` |
| Score fusion, map fusion, and pose alignment | `python manual_next/lesson25_rotation_fusion.py` |
| Input-resolution alignment | `python manual_next/lesson26_fast_alignment.py RESULTS_DIRECTORY`, replacing `RESULTS_DIRECTORY` with the directory printed by the preceding command |
| Top-view M2 screw transfer | Extract the [M2 Screw Defect Detection v2](https://data.mendeley.com/datasets/2y6mcsyrpy/2) archive so the `HEAD` folder is at `data/m2_head_v2/HEAD`, then run `python manual_next/lesson22_m2_head_transfer.py` |
| CSEM screw and washer experiments | Download `screw.tar.gz` and `washer.tar.gz` from [CSEM-MISD v0.2.0](https://zenodo.org/records/7410513). Save them as `downloads/csem_screw.tar.gz` and `downloads/csem_washer.tar.gz`. Run `python manual_next/lesson24_csem_transfer.py screw` or replace `screw` with `washer`. |

Original images, archives, and model weights are not part of this repository. The other three baseline models are represented by their recorded metrics and benchmark output. Exact GPU latency and threshold-edge decisions can vary by machine and dependency versions.
