# `chamnet/models/`

Custom RGB + pseudo-depth fusion modules, backbone wrappers, weight-adaptation utilities, and data preprocessor.

## Contents

| Path | Role |
|---|---|
| `fusion.py` | `CrossModalFusion` (the paper's CMF block), lightweight 4-stage `DepthBranch` (SD), and legacy `BiGateGating` |
| [`backbones/`](backbones/README.md) | Early fusion (EF), soft dual (SD), hard dual (HD), and control backbone classes across 4 backbone families |
| `depth_pretrain.py` | Initializes 1-channel depth encoders from ImageNet RGB checkpoints by averaging stem weights across input channels |
| `input_weight_adaptation.py` | Helper routines for 3-channel to 4-channel and 3-channel to 1-channel stem weight adaptation |
| `data_preprocessor.py` | `ChamNetSegDataPreProcessor`: fixes upstream MMSegmentation's `SegDataPreProcessor` skipping `BGR -> RGB` conversion when input has 4 channels (`== 3` vs `>= 3`) |
