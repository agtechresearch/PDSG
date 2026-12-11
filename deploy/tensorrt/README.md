# TensorRT FP16 Export & GPU Kernel Benchmark (`deploy/tensorrt/`)

Reference scripts for static ONNX export, TensorRT FP16 engine compilation, FP32-vs-FP16 logit validation, and GPU-side TensorRT latency measurement at 512 x 512 (batch size 1).

> **Scope note:** These scripts come from the 7-model ResNet-18 / MiT-B0 TensorRT export and GPU-side chained-engine benchmark harness (`WARMUP=50`, `ITERS=100`, reporting `mean_ms`/`std_ms`/`fps` on GPU buffers for `DA3-Metric -> resize/norm -> segmentation`). The extended 600 s end-to-end host-to-host Jetson AGX Orin harness (CPU preprocessing, H2D/D2H, median/p99 latency, peak RAM, 16 aisle-split engine IoU checks, and DA-V2 Small / ZipDepth comparisons in Tables 11, 12 and A.6 of the paper) ran in the onboard Orin benchmark environment and is not bundled here.

## Files

| File | Role |
|---|---|
| `export_models.py` | Export checkpoints listed in a manifest JSON to static 512 x 512 ONNX files with SHA-256 checksums and reference FP32 outputs |
| `build_engines.py` | Build device-local TensorRT FP16 engines via the TensorRT Python API (`trt.Builder` / `trt.OnnxParser`) |
| `validate_engines.py` | Compare TensorRT FP16 engine logits and class predictions against saved PyTorch FP32 reference outputs |
| `benchmark_device.py` | Time standalone segmentation engines and GPU-chained `DA3-Metric (672 x 378) -> segmentation (512 x 512)` execution (`WARMUP=50`, `ITERS=100`) |
| `trt_common.py` | Minimal TensorRT runtime wrapper (engine loading, CUDA buffer allocation, synchronized execution) |
| `constants.py` | Fixed 512 x 512 segmentation dimensions, default iteration counts, and manifest validation |
| `hash_artifacts.py` | SHA-256 helper for ONNX and engine provenance |
| `model_manifest.example.json` | Example manifest matching the 7-model schema expected by `load_manifest()` |

## Usage

Run from the repository root (`PYTHONPATH=.`) inside a CUDA environment with `torch`, `onnx`, and `tensorrt` (`export_models.py` also requires `mmengine`, `mmsegmentation`, and the dataset/checkpoint directory):

```bash
python -m deploy.tensorrt.export_models --manifest deploy/tensorrt/model_manifest.example.json --checkpoint-root <seed_dir> --output-root <out>
python -m deploy.tensorrt.build_engines --manifest deploy/tensorrt/model_manifest.example.json --onnx-dir <out>/onnx --engine-dir <out>/engines
python -m deploy.tensorrt.validate_engines --manifest deploy/tensorrt/model_manifest.example.json --engine-dir <out>/engines --reference-dir <out>/references --save <out>/validation.json
python -m deploy.tensorrt.benchmark_device --manifest deploy/tensorrt/model_manifest.example.json --engine-dir <out>/engines --da3-engine <da3.engine> --save-dir <out>/bench --device-label jetson_orin
```
