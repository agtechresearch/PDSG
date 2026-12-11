# `chamnet/hooks/`

Custom MMEngine hooks registered by `chamnet.register_all()`.

## Files

| File | Role |
|---|---|
| `iter_logger.py` | `IterLoggerHook`: writes per-iteration training loss and validation mIoU / per-class IoU rows to `learning_curve.csv` inside each run directory. Ported verbatim from the research repository. |
