# `deploy/`

Edge-deployment scripts for exporting trained segmentation models and benchmarking inference latency.

## Contents

| Path | Role |
|---|---|
| [`tensorrt/`](tensorrt/README.md) | Static ONNX export, TensorRT FP16 engine compilation (`trt.Builder`), FP32-vs-FP16 logit validation, and GPU-side latency benchmarking |
