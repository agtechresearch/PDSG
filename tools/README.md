# `tools/`

Verification and seed-selection scripts used to audit the `v1.0.0` package port against the private training server's recorded runs.

## Files

| File | Role |
|---|---|
| `replay.py` | Loads recorded `v1.0.0` checkpoints into models built by `chamnet` and checks forward-pass metric equivalence against `results_v8.csv` (output archived in `verification/replay.csv`) |
| `retrain_verify.py` | Runs end-to-end retraining checks on representative combinations to verify training-loop parity (`verification/retrain.csv`) |
| `select_seed.py` | Selects the representative seed closest to the median validation performance across configurations (validation-only, no test peeking) |

See [`docs/VERIFICATION.md`](../docs/VERIFICATION.md) for usage and archived outputs.
