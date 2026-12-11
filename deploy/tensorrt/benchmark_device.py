"""Measure segmentation-only and directly chained DA3 throughput."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from deploy.fps_v12plus_512.constants import (
    DEPTH_MEAN, DEPTH_STD, ITERS, WARMUP, load_manifest)
from deploy.fps_v12plus_512.hash_artifacts import sha256_file


def normalize_depth_numpy(depth):
    return (depth - DEPTH_MEAN) / DEPTH_STD


def planned_result_rows(manifest):
    return [
        {
            'stem': stem,
            'backbone': entry['backbone'],
            'fusion': entry['fusion'],
            'mode': mode,
        }
        for stem, entry in manifest.items()
        for mode in ('segmentation', 'chained')
    ]


def _measure(function, warmup, iterations, torch):
    for _ in range(warmup):
        function()
        torch.cuda.synchronize()
    latencies = []
    for _ in range(iterations):
        started = time.perf_counter()
        function()
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - started) * 1000.0)
    values = np.asarray(latencies, dtype=np.float64)
    return {
        'mean_ms': float(values.mean()),
        'std_ms': float(values.std()),
        'fps': float(1000.0 / values.mean()),
    }


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default=str(package / 'model_manifest.json'))
    parser.add_argument('--engine-dir', required=True)
    parser.add_argument('--da3-engine', required=True)
    parser.add_argument('--save-dir', required=True)
    parser.add_argument('--device-label', required=True)
    parser.add_argument('--warmup', type=int, default=WARMUP)
    parser.add_argument('--iters', type=int, default=ITERS)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)

    import tensorrt as trt
    import torch
    import torch.nn.functional as functional

    from deploy.fps_v12plus_512.trt_common import (
        depth_output, load_engine, setup_io, single_input_output)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    stream = torch.cuda.Stream()

    da3_engine = load_engine(args.da3_engine)
    da3_context = da3_engine.create_execution_context()
    da3_tensors, da3_execute = setup_io(da3_engine, da3_context)
    da3_output_spec = depth_output(da3_tensors)
    da3_output = da3_output_spec['buf'].view(da3_output_spec['shape'])
    da3_metrics = _measure(
        lambda: da3_execute(stream), args.warmup, args.iters, torch)

    system = {
        'device_label': args.device_label,
        'gpu': torch.cuda.get_device_name(0),
        'platform': platform.platform(),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'tensorrt_version': trt.__version__,
        'precision': 'FP16',
        'batch_size': 1,
        'segmentation_input': [512, 512],
        'da3_input': [378, 672],
        'warmup': args.warmup,
        'iterations': args.iters,
        'depth_mean': DEPTH_MEAN,
        'depth_std': DEPTH_STD,
        'da3_engine_sha256': sha256_file(args.da3_engine),
        'da3': da3_metrics,
    }
    with (save_dir / 'da3_only.json').open('w', encoding='utf-8') as handle:
        json.dump({'system': system, 'metrics': da3_metrics}, handle, indent=2)

    rows = []
    for stem, entry in manifest.items():
        engine_path = Path(args.engine_dir) / entry['engine_name']
        engine = load_engine(engine_path)
        context = engine.create_execution_context()
        tensors, execute = setup_io(engine, context)
        seg_input_spec, _ = single_input_output(tensors)
        seg_input = seg_input_spec['buf'].view(seg_input_spec['shape'])
        channels = entry['input_channels']
        if tuple(seg_input.shape) != (1, channels, 512, 512):
            raise RuntimeError(f'{stem}: bad segmentation input {tuple(seg_input.shape)}')

        def segmentation_only():
            return execute(stream)

        def chained():
            da3_execute(stream)
            resized = functional.interpolate(
                da3_output.float(), size=(512, 512),
                mode='bilinear', align_corners=False)
            seg_input[:, 3:4].copy_(
                ((resized - DEPTH_MEAN) / DEPTH_STD).to(seg_input.dtype))
            return execute(stream)

        seg_metrics = _measure(
            segmentation_only, args.warmup, args.iters, torch)
        # BL consumes RGB only, so no DA3 depth is chained in front of it. Its
        # segmentation-only number stays comparable with the fusion arms; a
        # chained number would time a pipeline BL never runs.
        if channels == 4:
            chain_metrics = _measure(chained, args.warmup, args.iters, torch)
            arithmetic_ms = da3_metrics['mean_ms'] + seg_metrics['mean_ms']
            chain_metrics['arithmetic_sum_ms'] = arithmetic_ms
            chain_metrics['arithmetic_sum_fps'] = 1000.0 / arithmetic_ms
            chain_metrics['chain_minus_sum_ms'] = (
                chain_metrics['mean_ms'] - arithmetic_ms)
        else:
            chain_metrics = None

        record = {
            'system': system,
            'stem': stem,
            'backbone': entry['backbone'],
            'fusion': entry['fusion'],
            'engine_sha256': sha256_file(engine_path),
            'segmentation': seg_metrics,
            'chained': chain_metrics,
        }
        with (save_dir / f'{stem}.json').open('w', encoding='utf-8') as handle:
            json.dump(record, handle, indent=2)
        rows.append({
            'device': args.device_label,
            'stem': stem,
            'backbone': entry['backbone'],
            'fusion': entry['fusion'],
            'seg_mean_ms': seg_metrics['mean_ms'],
            'seg_std_ms': seg_metrics['std_ms'],
            'seg_fps': seg_metrics['fps'],
            'chain_mean_ms': chain_metrics['mean_ms'] if chain_metrics else '',
            'chain_std_ms': chain_metrics['std_ms'] if chain_metrics else '',
            'chain_fps': chain_metrics['fps'] if chain_metrics else '',
            'da3_mean_ms': da3_metrics['mean_ms'],
            'da3_fps': da3_metrics['fps'],
            'chain_minus_sum_ms': (
                chain_metrics['chain_minus_sum_ms'] if chain_metrics else ''),
        })
        chain_note = (f'chain={chain_metrics["fps"]:.2f} FPS'
                      if chain_metrics else 'chain=n/a (RGB-only)')
        print(f'[{stem}] seg={seg_metrics["fps"]:.2f} FPS {chain_note}',
              flush=True)

    with (save_dir / f'summary_{args.device_label}.csv').open(
            'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
