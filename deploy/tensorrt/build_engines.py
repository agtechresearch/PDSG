"""Build device-local TensorRT FP16 engines from the six portable ONNX files."""

import argparse
import json
import time
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy.fps_v12plus_512.constants import load_manifest
from deploy.fps_v12plus_512.hash_artifacts import sha256_file


def build_engine(onnx_path, engine_path, workspace_gb):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError('ONNX parse failed:\n' + '\n'.join(errors))
    if not builder.platform_has_fast_fp16:
        raise RuntimeError('TensorRT builder does not report fast FP16 support')

    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    config.set_flag(trt.BuilderFlag.FP16)
    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f'failed to build {onnx_path}')
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with engine_path.open('wb') as handle:
        handle.write(serialized)
    return time.perf_counter() - started


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default=str(package / 'model_manifest.json'))
    parser.add_argument('--onnx-dir', required=True)
    parser.add_argument('--engine-dir', required=True)
    parser.add_argument('--workspace-gb', type=int, default=4)
    parser.add_argument('--only', default='')
    parser.add_argument('--save', default='')
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.only and args.only not in manifest:
        raise SystemExit(f'unknown model: {args.only}')
    stems = [args.only] if args.only else list(manifest)

    records = {}
    for stem in stems:
        entry = manifest[stem]
        onnx_path = Path(args.onnx_dir) / entry['onnx_name']
        engine_path = Path(args.engine_dir) / entry['engine_name']
        if not onnx_path.is_file():
            raise FileNotFoundError(onnx_path)
        print(f'[{stem}] building from {onnx_path}', flush=True)
        seconds = build_engine(onnx_path, engine_path, args.workspace_gb)
        records[stem] = {
            'onnx_sha256': sha256_file(onnx_path),
            'engine_path': str(engine_path),
            'engine_sha256': sha256_file(engine_path),
            'build_seconds': round(seconds, 3),
        }
        print(f'[{stem}] built in {seconds:.1f}s', flush=True)

    save_path = Path(args.save) if args.save else Path(args.engine_dir) / 'build_manifest.json'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open('w', encoding='utf-8') as handle:
        json.dump(records, handle, indent=2)


if __name__ == '__main__':
    main()
