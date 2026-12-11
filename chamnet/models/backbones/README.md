# `chamnet/models/backbones/`

Custom backbone wrappers implementing early fusion (EF), soft dual (SD), hard dual (HD), and control arms for all four backbone families.

## Files

| File | Backbone family | Decoder in paper |
|---|---|---|
| `early_fusion.py` | 4-channel EF stems for all 4 backbones | Same as RGB baseline |
| `resnet.py` | ResNet-18 (SD, HD, and controls) | `UPerHead` |
| `mit.py` | MiT-B0 (SD, HD, and controls) | `SegFormerHead` |
| `mscan.py` | MSCAN-T / `segnext_t` (SD, HD, and controls) | `LightHamHead` (stages 0–3) |
| `convnext.py` | ConvNeXt-Atto (SD, HD, and controls) | `UPerHead` |

These five modules are ported verbatim from the research repository and verified against `tests/fixtures/paper/`.
