# `chamnet/`

Core Python package for the PDSG repository, built on top of an unmodified `mmsegmentation` 1.2.2 installation.

## Layout

| Path | Role |
|---|---|
| `__init__.py` | Package version (`2.0.0`), `register_all()` / `scoped()` MMEngine registry helpers |
| `cli.py` | CLI entry point (`chamnet train \| test \| sweep \| export-config \| smoke \| list`) |
| `checkpoint.py` | Narrow safe-unpickler wrapper required for loading MMEngine checkpoints under PyTorch >= 2.6 |
| `metrics.py` | Per-class IoU and mIoU evaluation wrappers |
| `sweep.py` | Crash-resumable multi-seed training and atomic CSV aggregation |
| [`config/`](config/README.md) | Config builder, backbone specs, combination matrix, and recipe schema |
| [`datasets/`](datasets/README.md) | 8-class greenhouse dataset and RGB+D / augmentation transforms |
| [`hooks/`](hooks/README.md) | Per-iteration loss and validation metric logger (`IterLoggerHook`) |
| [`models/`](models/README.md) | Fusion modules, dual-stream / early-fusion backbones, and 4-channel preprocessor |
| [`recipes/`](recipes/README.md) | Training recipe YAML files (`paper.yaml`, `quick.yaml`) |
