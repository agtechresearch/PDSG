# `chamnet/config/`

Declarative configuration builder that emits complete MMSegmentation configs for every supported `(method, backbone, ablation)` combination.

## Files

| File | Role |
|---|---|
| `backbones.py` | Per-backbone architecture specs (ResNet-18, MiT-B0, MSCAN-T / `segnext_t`, ConvNeXt-Atto), decoders, and `v1.0.0` `depth_mean_std` constants |
| `combos.py` | Valid `(method, ablation)` matrix (BL, EF, SD, HD + controls `nogate`, `rgb`, `shuffled`, legacy `bigate`) and mapping to research-campaign `FLOW` names (`baseline`, `proposed`, `dual`, `dual_plus`) |
| `builder.py` | Assembles complete MMEngine/MMSegmentation `Config` dicts from a recipe YAML and combo selection |
| `schema.py` | Dataclass / validation schema for recipe YAML files |
