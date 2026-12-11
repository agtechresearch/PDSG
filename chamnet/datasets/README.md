# `chamnet/datasets/`

Dataset definition and data-loading transforms for 8-class Korean melon (chamoe) greenhouse semantic segmentation.

## Contents

| Path | Role |
|---|---|
| `dataset.py` | `ChamNet` dataset class (8 classes, palette, `reduce_zero_label=False`), ported verbatim from the research repository |
| [`transforms/`](transforms/README.md) | Depth channel loading, shuffling control, and synchronized RGB+D online augmentations |

See [`docs/DATA_FORMAT.md`](../../docs/DATA_FORMAT.md) for the exact expected directory layout.
