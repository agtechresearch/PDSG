# `chamnet/recipes/`

YAML training recipes consumed by `chamnet/config/builder.py`.

## Files

| File | Role |
|---|---|
| `paper.yaml` | `v1.0.0` single-split (318/91/45) training recipe: 512 × 512, batch size 16, AdamW, 3,760 max iterations, early stopping on validation mIoU, class-weighted CE + Dice. Pinned by `tests/test_matches_paper.py` and `tests/test_schema.py`. |
| `quick.yaml` | Lightweight short-run recipe used for fast debugging and smoke tests (`chamnet smoke`). |
