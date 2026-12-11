# TensorRT FP16 Edge Deployment & Benchmarking

End-to-end ONNX export, TensorRT FP16 engine compilation, numerical accuracy verification, and sustained latency profiling for the ChamDog onboard computer (**NVIDIA Jetson AGX Orin 64 GB**, MAXN power mode with fixed clocks, TensorRT 10.7, FP16, batch size 1).

## Pipeline overview

| Script | Role |
|---|---|
| `export_models.py` | Export PyTorch checkpoints (BL, EF, SD, HD) to ONNX (512 × 512) with fixed input/output bindings and artifact manifests |
| `build_engines.py` | Build serialized TensorRT FP16 engines (`trtexec` / TensorRT Python API) |
| `validate_engines.py` | Verify TensorRT FP16 predictions against PyTorch FP32 reference outputs (`< 0.013 pp` Pillar IoU and `< 0.004 pp` mIoU across 16 aisle-split engines; `< 0.10 pp` Pillar IoU end-to-end with FP16 DA3-Metric) |
| `benchmark_device.py` | Profile segmentation-engine-only and full-pipeline latency (host-memory RGB frame → host-memory class map) over a 600 s sustained run, reporting median and 99th-percentile latencies |
| `trt_common.py`, `constants.py`, `hash_artifacts.py` | Shared TensorRT runtime wrappers, model manifest constants, and SHA-256 artifact hashing |

## Full-pipeline timing scope

The measured full pipeline covers:
1. CPU preprocessing (resize, BGR → RGB)
2. CPU-to-GPU transfer & GPU RGB normalization
3. Monocular pseudo-depth inference (DA3-Metric at 672 × 378, DA-V2 Small, or ZipDepth) + resize/normalization *(EF, SD, HD only)*
4. Segmentation TensorRT FP16 engine execution (512 × 512)
5. Argmax and GPU-to-CPU class-map transfer

See the root [README](../../README.md#edge-inference-on-jetson-agx-orin) for the full Jetson AGX Orin throughput and lightweight-MDE trade-off results.
