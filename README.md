# Monocular Pseudo-Depth as a Class-Selective Cue for Greenhouse Scene Segmentation on an Edge Device

[![Python](https://img.shields.io/badge/Python-3.12-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C)](https://pytorch.org/)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.7%20FP16-76B900)](https://developer.nvidia.com/tensorrt)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Code and edge-deployment benchmarks for our paper in *Information Processing in Agriculture* (2026).

<p align="center">
  <img src="docs/assets/fig_setup.jpg" width="95%" alt="ChamDog quadruped robot and greenhouse environment"/>
  <br/>
  <em><b>Fig. 1.</b> Experimental setup and environment. (a) ChamDog quadruped robot operating between crop rows. (b) Vertical-cultivation Korean melon (chamoe) greenhouse aisle with pillars, floor-level heating pipes and bright floor covering. (c–e) Same aisle captured by (c) the Neo drone, (d) ChamDog's body camera (segmentation dataset), and (e) the ZED 2i stereo camera on ChamDog (cross-camera test set).</em>
</p>

## Overview

This repository evaluates monocular depth estimation (MDE) as an auxiliary geometric cue for 8-class semantic segmentation in a vertical-cultivation Korean melon (chamoe) greenhouse, targeting onboard perception for a quadruped robot (**ChamDog**, NVIDIA Jetson AGX Orin 64 GB).

Across 4 compact backbones and 3 fusion strategies (aisle-based 2-fold split, 10 seeds per fold), pseudo-depth improved **Pillar IoU** in all 12 fusion models by **+1.06 to +5.88 pp** (mean **+3.39 pp**; Pillar Boundary IoU up to **+10.26 pp**), while overall mIoU changed by −0.01 to +1.83 pp. Ten attribution controls and comparisons with **ESANet-adapted** and **CMX-adapted** indicate that the gain comes from image-aligned relative depth rather than added encoder capacity or a specific gating block. On 48 frames from an unseen **ZED 2i** camera on ChamDog, all 12 models improved Pillar IoU by **+3.96 to +12.99 pp** (mean **+8.16 pp**). End-to-end **TensorRT 10.7 FP16** profiling on the Jetson AGX Orin shows that depth generation (DA3-Metric, ~54.6 ms) accounts for ~84% of latency (**14.73–15.75 FPS** vs **169–199 FPS** RGB-only); lighter MDEs (**DA-V2 Small**, **ZipDepth**) raise full-pipeline speed **2.7–6.6×** (**36–93 FPS**) while retaining **35–56%** of the Pillar gain.

### Repository Scope

| Component | Status in this repo | Notes |
|---|---|---|
| Core `chamnet` package (BL, EF, SD, HD + CMF, 4 backbones) | **Included & tested** | Standalone package on unmodified `mmsegmentation` 1.2.2 (`chamnet smoke`, `pytest`) |
| Built-in controls (`nogate`, `rgb`, `shuffled`, legacy `bigate`) | **Included & tested** | 36-combination grid verified against `v1.0.0` configs (`tests/fixtures/paper/`) |
| ONNX export & TensorRT FP16 GPU benchmark harness | **Included** (`deploy/tensorrt/`) | Static 512 × 512 ONNX export, `trt.Builder` FP16 build, logit check, GPU kernel timing |
| `v1.0.0` verification & ResNet-18 seed-37 checkpoints | **Archived** (`docs/`, `verification/`) | Single-split baseline (318/91/45, seed 37); see top notice in `docs/MODEL_ZOO.md` |
| Extended 2-fold & edge paper experiments | **Paper results only** | 2-fold aisle split, 7 additional Table 6 controls, ESANet/CMX, Boundary IoU, ZED 2i, Orin 600 s host-to-host & DA-V2 Small / ZipDepth runs (conducted in the private research fork) |

---

## Architecture & Methods

Implemented as a Python package (`chamnet`) on top of an unmodified `mmsegmentation` 1.2.2, supporting 4 backbone–decoder configurations (`ResNet-18 + UPerHead`, `MiT-B0 + SegFormerHead`, `MSCAN-T + LightHamHead`, `ConvNeXt-Atto + UPerHead`) and 4 segmentation strategies:

<p align="center">
  <img src="docs/assets/fig_architecture.png" width="92%" alt="Network architecture and pseudo-depth fusion strategies"/>
  <br/>
  <em><b>Fig. 2 (Paper Fig. 3).</b> Network architecture and pseudo-depth fusion strategies. (a) RGB-only baseline (BL), early fusion (EF), soft dual (SD) and hard dual (HD). (b) Cross-modal fusion (CMF) block at stage k. (c) Four-stage depth-gated RGB encoder (H/4 to H/32) before multiscale decoding.</em>
</p>

| ID | Strategy | Input | Description |
|---|---|---|---|
| **BL** | Baseline | RGB (3ch) | RGB-only baseline. |
| **EF** | Early fusion | RGB + D (4ch) | Stem convolution widened to 4 channels, with the 4th channel initialized from the mean of pretrained RGB weights (+144 to +1,568 params). |
| **SD** | Soft dual | RGB + D (4ch) | Lightweight 4-stage depthwise-separable depth encoder fused into each RGB stage via the **cross-modal fusion (CMF)** block (`CrossModalFusion`). |
| **HD** | Hard dual | RGB + D (4ch) | Full 1-channel pretrained second backbone fused into each RGB stage via **CMF**. |

---

## Key Results (Aisle-Split 2-Fold × 10-Seed Evaluation)

### Segmentation & Cross-Camera Summary

Point estimates averaged over 2 folds × 10 seeds per fold (Pillar Boundary IoU uses a strict 0.5% image-diagonal band):

| Backbone | Test-Aisle BL Pillar | Test-Aisle Pillar Δ (HD) | Test-Aisle Boundary Δ (HD) | Test-Aisle mIoU Δ (HD) | ZED 2i Pillar Δ (HD) |
|---|---:|---:|---:|---:|---:|
| **ResNet-18** | 77.47% | +3.33 pp | +6.31 pp | +1.33 pp | +9.52 pp |
| **MiT-B0** | 74.25% | **+5.88 pp** | **+10.26 pp** | **+1.83 pp** | **+12.83 pp** |
| **MSCAN-T** | 78.60% | +2.74 pp | +6.63 pp | +0.62 pp | +4.78 pp |
| **ConvNeXt-Atto** | 77.47% | +4.24 pp | +7.59 pp | +1.06 pp | +6.87 pp |

**Attribution (ResNet-18 / MiT-B0):** Placebo controls (`RGB image`, `Grayscale RGB`, `Shuffled depth`, `Depth of another image`) yielded **−1.94 to +0.58 pp**, whereas ordinal **`Depth rank`** alone retained **~96–97%** of the HD gain (**+3.21 / +5.70 pp**). Removing the CMF gate (`+3.45 / +5.95 pp`) differed from HD by **at most 0.12 pp**, and replacing CMF with **`ESANet-adapted`** (`+3.35 pp`) or **`CMX-adapted`** (`+5.92 pp`) differed by **≤ 0.05 pp**.

### Edge Speed–Accuracy Trade-Off on Jetson AGX Orin 64 GB

TensorRT 10.7 FP16, batch size 1, 600 s sustained full-pipeline runs (host RGB → host class map; segmentation-engine FP16 drift `< 0.013 pp` Pillar IoU across 16 aisle-split engines):

| Pipeline | MDE Params | ResNet-18 (FPS / BL % or Pillar Δ) | MiT-B0 (FPS / BL % or Pillar Δ) | Retained Gain |
|---|---:|---:|---:|---:|
| **BL (RGB-only)** *(ChamDog Orin)* | — | 198.6 FPS / 77.47% | 169.0 FPS / 74.25% | — |
| **HD + DA3-Metric** *(reference)* | 334 M | 14.1 FPS / **+3.33 pp** | 13.6 FPS / **+5.88 pp** | 100% |
| **HD + DA-V2 Small** *(924 × 518 / 672 × 378)* | 24.8 M | 39.8 / 60.7 FPS, +1.65 / +1.17 pp | 36.0 / 52.5 FPS, +3.29 / +2.69 pp | 35–56% |
| **HD + ZipDepth** *(672 × 384)* | 6.1 M | 92.6 FPS / +1.35 pp | 74.7 FPS / +3.09 pp | 41–53% |

*(On ChamDog's Orin unit in the paper's Table 11, DA3-Metric fusion pipelines ran at 14.73–15.75 FPS; DA3-Metric was re-measured on the comparison Orin unit at 13.55–14.11 FPS as the Table 12 reference. Reference ONNX export, TensorRT FP16 engine-build, logit-validation, and GPU-side timing scripts are in [`deploy/tensorrt/`](deploy/tensorrt/README.md).)*

<details>
<summary><b>Full paper tables with 95% paired cluster bootstrap CIs (Tables 3, 6, 7, 10, 12)</b></summary>

#### Table 3 — Test-Aisle Segmentation (4 Backbones × 4 Strategies)

| Backbone | Strategy | Params (M) | Pillar IoU (BL % / Δ pp [95% CI]) | Pillar Boundary IoU (BL % / Δ pp [95% CI]) | mIoU (BL % / Δ pp [95% CI]) |
|---|---|---:|---:|---:|---:|
| **ResNet-18** | BL | 13.73 | 77.47% | 48.08% | 82.32% |
| | EF | 13.73 | +2.57 [1.60, 3.51] | +4.42 [2.88, 5.69] | +0.57 [0.27, 0.83] |
| | SD | 14.52 | +3.56 [2.12, 4.96] | +5.28 [3.26, 7.08] | +1.13 [0.66, 1.74] |
| | HD | 25.54 | +3.33 [1.46, 5.00] | +6.31 [4.36, 7.84] | +1.33 [0.59, 2.28] |
| **MiT-B0** | BL | 3.72 | 74.25% | 42.10% | 81.49% |
| | EF | 3.72 | +4.58 [2.82, 7.36] | +6.75 [5.22, 8.53] | +0.79 [0.44, 1.22] |
| | SD | 3.94 | +3.90 [1.10, 6.63] | +5.45 [3.73, 7.33] | +0.92 [0.26, 1.78] |
| | HD | 7.20 | **+5.88** [3.75, 8.83] | **+10.26** [8.40, 12.12] | **+1.83** [1.14, 2.86] |
| **MSCAN-T** | BL | 4.24 | 78.60% | 48.48% | 83.07% |
| | EF | 4.24 | +1.06 [0.13, 2.03] | +1.80 [0.19, 3.56] | −0.01 [−0.41, 0.42] |
| | SD | 4.46 | +1.82 [0.70, 2.84] | +2.38 [0.82, 3.93] | +0.17 [−0.41, 0.92] |
| | HD | 8.31 | +2.74 [1.16, 3.95] | +6.63 [4.98, 8.21] | +0.62 [−0.02, 1.21] |
| **ConvNeXt-Atto** | BL | 11.01 | 77.47% | 48.14% | 82.76% |
| | EF | 11.01 | +3.15 [2.23, 4.33] | +4.69 [3.27, 6.31] | +0.66 [0.33, 1.03] |
| | SD | 11.32 | +3.81 [2.14, 5.76] | +6.45 [4.54, 8.65] | +0.70 [0.16, 1.38] |
| | HD | 14.62 | +4.24 [3.17, 6.12] | +7.59 [6.05, 9.37] | +1.06 [0.53, 1.70] |

#### Tables 6 & 7 — Attribution Controls, Alternative MDEs & Published Designs

| Group | Condition (HD unless noted) | ResNet-18 (Pillar IoU Δ over BL, pp [95% CI]) | MiT-B0 (Pillar IoU Δ over BL, pp [95% CI]) |
|---|---|---:|---:|
| Reference | **Pseudo-depth, DA3-Metric (HD)** | +3.33 [1.46, 5.00] | +5.88 [3.75, 8.83] |
| Placebo controls | RGB image | +0.04 [−0.71, 0.73] | +0.33 [−0.48, 1.16] |
| | Grayscale RGB | −0.76 [−1.73, 0.18] | +0.23 [−0.77, 1.27] |
| | Shuffled depth | −0.31 [−0.98, 0.43] | +0.58 [−0.17, 1.68] |
| | Depth of another image | −1.35 [−3.11, −0.45] | −1.94 [−3.78, −0.81] |
| Depth structure | Depth edges | +1.76 [0.65, 2.72] | +3.08 [1.79, 4.82] |
| | Smoothed depth | +2.50 [1.11, 4.04] | +3.35 [1.04, 6.26] |
| | **Depth rank** | +3.21 [1.59, 4.82] | +5.70 [4.21, 7.84] |
| Other MDEs | Pseudo-depth, Depth Pro | +3.12 [1.48, 4.63] | +4.90 [2.98, 7.68] |
| | Pseudo-depth, Metric3D v2 | +2.76 [1.37, 4.35] | +4.11 [2.14, 7.62] |
| Fusion design | Pseudo-depth, DA3-Metric, without gate | +3.45 [1.62, 5.21] | +5.95 [3.98, 9.15] |
| | **ESANet-adapted** (Table 7) | +3.35 [1.17, 4.86] | — |
| | **CMX-adapted** (Table 7) | — | +5.92 [4.03, 8.63] |

#### Table 10 — Cross-Camera Transfer on ChamDog (ZED 2i, 48 Frames)

| Backbone | BL Pillar IoU (%) | EF (Δ pp [95% CI]) | SD (Δ pp [95% CI]) | HD (Δ pp [95% CI]) |
|---|---:|---:|---:|---:|
| **ResNet-18** | 54.10 | +5.78 [3.66, 8.82] | +7.19 [4.96, 9.94] | +9.52 [7.31, 12.72] |
| **MiT-B0** | 54.38 | +12.99 [6.20, 17.69] | +9.26 [3.03, 13.93] | +12.83 [6.25, 17.51] |
| **MSCAN-T** | 55.52 | +5.87 [3.61, 8.48] | +3.96 [0.19, 7.80] | +4.78 [1.53, 8.63] |
| **ConvNeXt-Atto** | 54.49 | +8.87 [7.05, 11.00] | +10.04 [7.17, 12.32] | +6.87 [3.73, 11.13] |

#### Table 12 — Lightweight MDE Comparison on Jetson AGX Orin 64 GB

| Backbone | MDE model | MDE Params | MDE Input (px) | Pillar IoU (Δ over BL, pp [95% CI]) | Full Pipeline (FPS) | Speedup |
|---|---|---:|---|---:|---:|---:|
| **ResNet-18 HD** | DA3-Metric | 334 M | 672 × 378 | +3.33 [1.46, 5.00] | 14.11 | 1.0× |
| | DA-V2 Small | 24.8 M | 924 × 518 | +1.65 [0.25, 2.40] | 39.84 | 2.8× |
| | DA-V2 Small | 24.8 M | 672 × 378 | +1.17 [−0.04, 1.96] | 60.67 | 4.3× |
| | ZipDepth | 6.1 M | 672 × 384 | +1.35 [−0.14, 3.11] | 92.64 | 6.6× |
| **MiT-B0 HD** | DA3-Metric | 334 M | 672 × 378 | +5.88 [3.75, 8.83] | 13.55 | 1.0× |
| | DA-V2 Small | 24.8 M | 924 × 518 | +3.29 [1.46, 4.84] | 36.04 | 2.7× |
| | DA-V2 Small | 24.8 M | 672 × 378 | +2.69 [0.58, 4.79] | 52.47 | 3.9× |
| | ZipDepth | 6.1 M | 672 × 384 | +3.09 [1.09, 6.06] | 74.71 | 5.5× |

</details>

---

## Qualitative Results

<p align="center">
  <img src="docs/assets/fig_qualitative_test.jpg" width="95%" alt="Qualitative comparison on held-out test aisles"/>
  <br/>
  <em><b>Fig. 3 (Paper Fig. 6).</b> ResNet-18 BL vs HD on held-out test aisles (Fold 1: seed 36; Fold 2: seed 33). (a, b) Top HD − BL Pillar IoU gains; (c) median gain; (d, e) narrow-pillar cases where HD did not improve. Columns: RGB with crop box, GT / BL / HD crops, Pillar error map, and pseudo-depth (blue = near, red = far).</em>
</p>

<p align="center">
  <img src="docs/assets/fig_robot_camera.jpg" width="95%" alt="Qualitative comparison on ZED 2i robot camera"/>
  <br/>
  <em><b>Fig. 4 (Paper Fig. 8).</b> ResNet-18 BL vs HD on the ZED 2i robot-camera test set (Fold 1: seed 36; Fold 2: seed 33), showing median-gain frames for (a) Fold 2 test aisles, (b) Fold 2 training aisles, and (c) Fold 1 training aisles.</em>
</p>

---

## Quick Start & Docker

A `Dockerfile` based on `nvcr.io/nvidia/pytorch:25.09-py3` (Python 3.12, PyTorch 2.9, `mmcv 2.1.0` compiled from source, unmodified `mmsegmentation 1.2.2`) is provided for reproducible execution:

```bash
docker build -t chamnet --build-arg TORCH_CUDA_ARCH_LIST=8.6 --build-arg MAX_JOBS=16 .
docker run --rm -w /opt/chamnet chamnet python -m pytest tests -q
```

CLI usage (works without the private dataset via `chamnet smoke`, which generates synthetic data in the documented layout):

```bash
chamnet smoke                                    # end-to-end synthetic pipeline check
chamnet list                                     # list all method x backbone x control combinations
chamnet export-config --method hd --backbone resnet18 -o hd.py
chamnet train  --method hd --backbone resnet18 --data <root> --out runs/hd
chamnet test   --method hd --backbone resnet18 --data <root> --checkpoint <file>
chamnet sweep  --methods bl,hd --backbones resnet18 --seeds 31-40 --data <root> --out runs/sweep
```

In the CLI, `--ablation` selects the built-in controls (`nogate` for without gate, `rgb` for RGB image, `shuffled` for shuffled depth, plus legacy `bigate` retained for `v1.0.0` config-equivalence tests). Note that `chamnet/recipes/paper.yaml` and `docs/DATA_FORMAT.md` correspond to the `v1.0.0` single-split training layout (318/91/45). See [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) and [`deploy/tensorrt/README.md`](deploy/tensorrt/README.md) for details.

---

## Repository Map

```text
chamnet/
  cli.py                     CLI entry point (train | test | sweep | export-config | smoke | list)
  config/                    Config builder, backbone specs, combination matrix, recipe schema
  models/
    fusion.py                Cross-modal fusion (CMF) block & lightweight DepthBranch
    backbones/               Early fusion (EF), soft dual (SD), hard dual (HD) & control variants
    depth_pretrain.py        1-channel stem weight averaging from ImageNet RGB checkpoints
    data_preprocessor.py     4-channel BGR->RGB fix over upstream SegDataPreProcessor
  datasets/                  8-class greenhouse dataset & depth/augmentation transforms
  sweep.py                   Crash-resumable multi-seed training & atomic CSV aggregation
deploy/tensorrt/             ONNX export, TensorRT FP16 engine build, FP32-vs-FP16 validation & Jetson benchmarking
docs/                        DATA_FORMAT, MODEL_ZOO, VERIFICATION, and paper figures (docs/assets/)
tools/                       replay.py, retrain_verify.py, select_seed.py
tests/                       Unit, config-equivalence, smoke, and language-policy pytest suite
verification/                Recorded verification artifacts for v1.0.0
```

All prose written for this release is English; Korean comments remain only in nine verbatim-ported modules (`tests/test_language_policy.py` enforces both rules). Every directory includes its own `README.md`.

---

## Dataset, Checkpoints & License

- **Dataset:** The greenhouse dataset is available upon reasonable request for research use (contact `shinds@sju.ac.kr`).
- **Checkpoints:** Representative ResNet-18 BL and HD checkpoints from the initial release are attached to [`v1.0.0`](https://github.com/elasmobranches/PDSG/releases/tag/v1.0.0) (see `docs/MODEL_ZOO.md`).
- **License:** Apache License 2.0 (`LICENSE`, `NOTICE`).
