# `tests/`

`pytest` suite covering unit checks, config equivalence, end-to-end synthetic smoke execution, and language policy.

## Running tests

```bash
pytest tests -q                      # full suite (includes pretrained-weight download checks)
pytest tests -m "not network" -q     # offline suite
pytest tests/test_language_policy.py # English-only prose & verbatim-port check
```

## Contents

| File / Folder | What it tests |
|---|---|
| `test_matches_paper.py` | Config equivalence against all 36 frozen `v1.0.0` configs in [`fixtures/paper/`](fixtures/paper/README.md) |
| `test_ablation_semantics.py` | Semantic behavior of `nogate`, `bigate`, `rgb`, and `shuffled` controls |
| `test_data_preprocessor.py` | 4-channel `BGR -> RGB` fix in `ChamNetSegDataPreProcessor` |
| `test_fusion.py`, `test_combos.py`, `test_schema.py`, `test_registry.py` | Module forward passes, valid combination matrix, recipe schema, and registry wiring |
| `test_smoke.py`, `test_cli.py`, `test_sweep.py`, `test_transforms.py`, `test_hook.py` | Synthetic dataset end-to-end training/test/sweep, CLI commands, transforms, and `IterLoggerHook` |
| `test_augmentation_recipe_sync.py`, `test_retrain_artifact.py`, `test_select_seed.py` | Augmentation/recipe sync, retrain artifact verification, and validation-only representative seed selection |
| `test_language_policy.py` | Ensures all new prose is English while the nine verbatim-ported modules remain untouched |
| [`fixtures/`](fixtures/README.md) | Frozen reference config fixtures |
