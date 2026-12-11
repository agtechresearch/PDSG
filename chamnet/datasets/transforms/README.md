# `chamnet/datasets/transforms/`

Custom MMCV / MMSegmentation transforms for 4-channel RGB + pseudo-depth inputs.

## Files

| File | Role |
|---|---|
| `load_depth.py` | `LoadDepthAsChannel` (loads `.npy` pseudo-depth and concatenates it as the 4th channel) and `ShuffleDepthChannel` (per-image spatial permutation control). Ported verbatim from the research repository. |
| `augmentation.py` | `ChamNetOnlineAugmentation`: synchronized geometric and photometric augmentations (Albumentations) applied consistently across RGB, depth, and mask |
