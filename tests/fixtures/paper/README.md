# `tests/fixtures/paper/`

Frozen snapshots (`*.merged.py`) of the 36 merged MMEngine/MMSegmentation configs (9 arms × 4 backbones) from the `v1.0.0` single-split runs.

- Checked verbatim by `tests/test_matches_paper.py` to guarantee that `chamnet/config/builder.py` reproduces the exact training configurations.
- Exempt from `tests/test_language_policy.py` (`EXEMPT_PREFIXES = ('tests/fixtures/',)`) because these files are unmodified machine-dumped configs, not hand-written prose.
