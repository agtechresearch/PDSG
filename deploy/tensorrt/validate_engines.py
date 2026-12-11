"""Numerically compare TensorRT engines with saved PyTorch references."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from deploy.fps_v12plus_512.constants import load_manifest
from deploy.fps_v12plus_512.hash_artifacts import sha256_file


# Whole-image agreement hides the failure that matters.  Background and path
# cover ~80% of the frame, so an engine that computes a different model still
# scores 97-99% overall while a thin class collapses.  Measured on the seven
# 512 engines (2026-09-08), overall vs worst-class agreement:
#
#     ef_resnet18  98.90%  ceiling  38.3%   defective
#     bl_resnet18  97.53%  heatpipe 86.0%   defective
#     hd_resnet18  99.41%  heatpipe 93.1%   defective
#     sd_resnet18  98.79%  chamoe   94.7%   defective
#     ef_mit_b0    99.99%  ceiling  97.0%   sound graph, lossy legacy export
#     hd_mit_b0    99.96%  heatpipe 99.3%   sound
#     sd_mit_b0    99.94%  heatpipe 99.8%   sound
#
# No single absolute floor separates these: 0.90 misses hd and sd, 0.98 fails
# the sound ef_mit_b0.  The spread between overall and worst class does
# separate them, so that is the primary gate.
#
# The margin is narrow and worth stating plainly:
#
#     widest spread among sound engines      ef_mit_b0    3.02pp
#     narrowest spread among defective ones  sd_resnet18  4.09pp
#
# The default sits between them.  ef_mit_b0 carries no substitution at all --
# its 3pp comes from the legacy exporter being lossy, which the dynamo export
# removes (worst class 97.0% -> 100%).  So a hit near the threshold means
# "look at this export", not necessarily "the graph is wrong".  Treat the gate
# as a tripwire, not a proof, and read per_class_agreement in the saved JSON.
CLASS_AGREEMENT_FLOOR = 0.90
MAX_CLASS_SPREAD = 0.035
MIN_CLASS_PIXELS = 1000


def per_class_agreement(reference_ids, actual_ids, num_classes):
    """Agreement restricted to the pixels the reference assigns to each class."""
    per_class = {}
    for index in range(num_classes):
        mask = reference_ids == index
        pixels = int(mask.sum())
        if pixels == 0:
            continue
        per_class[str(index)] = {
            'pixels': pixels,
            'agreement': float((actual_ids[mask] == index).mean()),
        }
    return per_class


def comparison_metrics(reference, actual):
    reference = reference.astype(np.float32, copy=False)
    actual = actual.astype(np.float32, copy=False)
    delta = actual - reference
    denominator = np.linalg.norm(reference.ravel()) * np.linalg.norm(actual.ravel())
    cosine = np.dot(reference.ravel(), actual.ravel()) / denominator
    reference_ids = np.argmax(reference, axis=1)
    actual_ids = np.argmax(actual, axis=1)
    agreement = float(np.mean(reference_ids == actual_ids))
    per_class = per_class_agreement(
        reference_ids, actual_ids, reference.shape[1])
    scored = [item['agreement'] for item in per_class.values()
              if item['pixels'] >= MIN_CLASS_PIXELS]
    worst = min(scored) if scored else agreement
    return {
        'max_abs_error': float(np.max(np.abs(delta))),
        'mean_abs_error': float(np.mean(np.abs(delta))),
        'cosine_similarity': float(cosine),
        'argmax_agreement': agreement,
        'per_class_agreement': per_class,
        'worst_class_agreement': worst,
        'class_spread': agreement - worst,
        'finite': bool(np.isfinite(actual).all()),
    }


def check_class_metrics(metrics, class_floor=CLASS_AGREEMENT_FLOOR,
                        max_spread=MAX_CLASS_SPREAD):
    """Raise if any class collapsed, even when the whole-image score looks fine."""
    weak = sorted(
        ((index, item) for index, item in metrics['per_class_agreement'].items()
         if item['pixels'] >= MIN_CLASS_PIXELS
         and item['agreement'] < class_floor),
        key=lambda pair: pair[1]['agreement'])
    if weak:
        detail = ', '.join(
            f'class {index} {item["agreement"]:.4f} ({item["pixels"]}px)'
            for index, item in weak)
        raise RuntimeError(
            f'class agreement below {class_floor}: {detail} '
            f'(overall {metrics["argmax_agreement"]:.6f})')
    if metrics['class_spread'] > max_spread:
        raise RuntimeError(
            f'overall agreement {metrics["argmax_agreement"]:.6f} but worst '
            f'class {metrics["worst_class_agreement"]:.6f} - spread '
            f'{metrics["class_spread"]:.4f} exceeds {max_spread}. The engine '
            f'likely computes a different model than the checkpoint.')


def validate_one(engine_path, reference_path, channels,
                 class_floor=CLASS_AGREEMENT_FLOOR,
                 max_spread=MAX_CLASS_SPREAD):
    import torch

    from deploy.fps_v12plus_512.trt_common import (
        load_engine, setup_io, single_input_output)

    reference = np.load(reference_path)
    engine = load_engine(engine_path)
    context = engine.create_execution_context()
    tensors, execute = setup_io(engine, context)
    input_spec, output_spec = single_input_output(tensors)
    if tuple(input_spec['shape']) != (1, channels, 512, 512):
        raise RuntimeError(f'bad engine input shape: {input_spec["shape"]}')
    if tuple(output_spec['shape']) != (1, 8, 512, 512):
        raise RuntimeError(f'bad engine output shape: {output_spec["shape"]}')

    source = torch.from_numpy(reference['input']).to(
        device='cuda', dtype=input_spec['buf'].dtype).reshape(-1)
    input_spec['buf'].copy_(source)
    stream = torch.cuda.Stream()
    execute(stream)
    torch.cuda.synchronize()
    actual = output_spec['buf'].view(output_spec['shape']).float().cpu().numpy()
    metrics = comparison_metrics(reference['output'], actual)
    if not metrics['finite']:
        raise RuntimeError(f'non-finite output from {engine_path}')
    if metrics['argmax_agreement'] < 0.95:
        raise RuntimeError(
            f'argmax agreement below 0.95: {metrics["argmax_agreement"]:.6f}')

    check_class_metrics(metrics, class_floor, max_spread)
    return metrics


def main():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default=str(package / 'model_manifest.json'))
    parser.add_argument('--engine-dir', required=True)
    parser.add_argument('--reference-dir', required=True)
    parser.add_argument('--save', required=True)
    parser.add_argument('--class-floor', type=float,
                        default=CLASS_AGREEMENT_FLOOR,
                        help='fail if any class with enough pixels drops below this')
    parser.add_argument('--max-class-spread', type=float,
                        default=MAX_CLASS_SPREAD,
                        help='fail if overall minus worst-class agreement exceeds this')
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)

    import tensorrt as trt
    import torch

    result = {
        'gpu': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
        'tensorrt_version': trt.__version__,
        'models': {},
    }
    for stem, entry in manifest.items():
        engine = Path(args.engine_dir) / entry['engine_name']
        model_result = {
            'engine_sha256': sha256_file(engine),
            'references': {},
        }
        for label in ('synthetic', 'real'):
            reference = Path(args.reference_dir) / f'{stem}_{label}.npz'
            print(f'[{stem}] validating {label}', flush=True)
            measured = validate_one(
                engine, reference, entry['input_channels'],
                args.class_floor, args.max_class_spread)
            model_result['references'][label] = measured
            print(f'[{stem}] {label}: overall '
                  f'{measured["argmax_agreement"]:.6f}, worst class '
                  f'{measured["worst_class_agreement"]:.6f}, spread '
                  f'{measured["class_spread"]:.4f}', flush=True)
        result['models'][stem] = model_result

    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    with save.open('w', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)


if __name__ == '__main__':
    main()
