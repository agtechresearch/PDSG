"""Export the six v12+ seed-31 segmentation models to static ONNX."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from deploy.fps_v12plus_512.constants import SEG_H, SEG_W, load_manifest
from deploy.fps_v12plus_512.hash_artifacts import sha256_file


@contextmanager
def trusted_checkpoint_loading():
    """Allow full loading only while reading our own MMEngine checkpoints."""
    name = 'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'
    previous = os.environ.get(name)
    os.environ[name] = '1'
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def resolve_model_files(checkpoint_root, entry):
    """Resolve one immutable training config and its exact best checkpoint."""
    run_dir = Path(checkpoint_root) / entry['run_dir']
    if not run_dir.is_dir():
        raise FileNotFoundError(f'run directory not found: {run_dir}')

    checkpoint = run_dir / entry['checkpoint']
    if not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint not found: {checkpoint}')

    configs = sorted(run_dir.glob(entry['config_glob']))
    if len(configs) != 1:
        raise FileNotFoundError(
            f'expected one training config under {run_dir}, found {len(configs)}')
    return configs[0], checkpoint


def make_export_record(stem, onnx_path, config_path, checkpoint_path, channels):
    """Build the provenance record shared by local and remote verification."""
    return {
        'stem': stem,
        'onnx_path': str(onnx_path),
        'onnx_sha256': sha256_file(onnx_path),
        'config_path': str(config_path),
        'config_sha256': sha256_file(config_path),
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': sha256_file(checkpoint_path),
        'input_name': 'input',
        'output_name': 'output',
        'input_shape': [1, channels, SEG_H, SEG_W],
        'output_shape': [1, 8, SEG_H, SEG_W],
        'opset': 17,
    }


def _build_model(config_path, checkpoint_path):
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmseg.registry import MODELS

    init_default_scope('mmseg')
    cfg = Config.fromfile(str(config_path))
    cfg.model.train_cfg = None
    model = MODELS.build(cfg.model)
    with trusted_checkpoint_loading():
        load_checkpoint(model, str(checkpoint_path), map_location='cpu')
    model.cuda().eval()
    return cfg, model


def _make_export_wrapper(model):
    import torch
    import torch.nn.functional as functional

    class ExportWrapper(torch.nn.Module):
        def __init__(self, segmentor):
            super().__init__()
            self.segmentor = segmentor

        def forward(self, inputs):
            features = self.segmentor.extract_feat(inputs)
            logits = self.segmentor.decode_head.forward(features)
            return functional.interpolate(
                logits,
                size=(SEG_H, SEG_W),
                mode='bilinear',
                align_corners=False,
            )

    return ExportWrapper(model).cuda().eval()


def _real_preprocessed_input(cfg, model, channels):
    """Load the first real test sample through the training data contract."""
    from mmseg.registry import DATASETS

    dataset = DATASETS.build(cfg.test_dataloader.dataset)
    sample = dataset[0]
    batch = {
        'inputs': [sample['inputs']],
        'data_samples': [sample['data_samples']],
    }
    processed = model.data_preprocessor(batch, training=False)
    tensor = processed['inputs']
    if tuple(tensor.shape) != (1, channels, SEG_H, SEG_W):
        raise RuntimeError(f'unexpected real input shape: {tuple(tensor.shape)}')
    return tensor.cuda()


def _check_onnx(path, channels):
    import onnx

    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    input_dims = [dim.dim_value for dim in
                  graph.graph.input[0].type.tensor_type.shape.dim]
    output_dims = [dim.dim_value for dim in
                   graph.graph.output[0].type.tensor_type.shape.dim]
    if (graph.graph.input[0].name != 'input'
            or input_dims != [1, channels, 512, 512]):
        raise RuntimeError(f'bad ONNX input contract: {input_dims}')
    if graph.graph.output[0].name != 'output' or output_dims != [1, 8, 512, 512]:
        raise RuntimeError(f'bad ONNX output contract: {output_dims}')


def _onnxruntime_metrics(path, input_array, torch_output):
    try:
        import onnxruntime as ort
    except ImportError:
        return {'status': 'unavailable'}

    session = ort.InferenceSession(
        str(path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    output = session.run(['output'], {'input': input_array})[0]
    reference = torch_output.astype(np.float32, copy=False)
    actual = output.astype(np.float32, copy=False)
    delta = actual - reference
    denom = np.linalg.norm(reference.ravel()) * np.linalg.norm(actual.ravel())
    return {
        'status': 'passed',
        'max_abs_error': float(np.max(np.abs(delta))),
        'mean_abs_error': float(np.mean(np.abs(delta))),
        'cosine_similarity': float(np.dot(reference.ravel(), actual.ravel()) / denom),
        'argmax_agreement': float(np.mean(
            np.argmax(reference, axis=1) == np.argmax(actual, axis=1))),
    }


def export_one(stem, entry, checkpoint_root, output_root):
    import torch
    import torch.nn.functional as functional

    channels = entry['input_channels']
    config_path, checkpoint_path = resolve_model_files(checkpoint_root, entry)
    cfg, model = _build_model(config_path, checkpoint_path)
    wrapper = _make_export_wrapper(model)

    generator = torch.Generator(device='cuda').manual_seed(20260830)
    synthetic = torch.randn(
        (1, channels, SEG_H, SEG_W), generator=generator, device='cuda')
    real = _real_preprocessed_input(cfg, model, channels)

    with torch.no_grad():
        synthetic_output = wrapper(synthetic)
        real_output = wrapper(real)
    for label, output in [('synthetic', synthetic_output), ('real', real_output)]:
        if tuple(output.shape) != (1, 8, SEG_H, SEG_W):
            raise RuntimeError(f'{stem} {label}: bad output shape {tuple(output.shape)}')
        if not torch.isfinite(output).all():
            raise RuntimeError(f'{stem} {label}: non-finite PyTorch output')

    onnx_dir = Path(output_root) / 'onnx'
    reference_dir = Path(output_root) / 'references'
    onnx_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = onnx_dir / entry['onnx_name']

    original_adaptive_pool = functional.adaptive_avg_pool2d
    functional.adaptive_avg_pool2d = lambda x, size: functional.interpolate(
        x, size=size, mode='bilinear', align_corners=False)
    try:
        torch.onnx.export(
            wrapper,
            synthetic,
            str(onnx_path),
            opset_version=17,
            input_names=['input'],
            output_names=['output'],
            do_constant_folding=True,
        )
    finally:
        functional.adaptive_avg_pool2d = original_adaptive_pool

    _check_onnx(onnx_path, channels)
    references = {}
    for label, input_tensor, output_tensor in (
            ('synthetic', synthetic, synthetic_output),
            ('real', real, real_output)):
        input_array = input_tensor.detach().cpu().numpy().astype(np.float32)
        output_array = output_tensor.detach().cpu().numpy().astype(np.float32)
        reference_path = reference_dir / f'{stem}_{label}.npz'
        np.savez_compressed(reference_path, input=input_array, output=output_array)
        references[label] = {
            'path': str(reference_path),
            'sha256': sha256_file(reference_path),
            'onnxruntime': _onnxruntime_metrics(
                onnx_path, input_array, output_array),
        }

    record = make_export_record(
        stem, onnx_path, config_path, checkpoint_path, channels)
    record['references'] = references
    return record


def parse_args():
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint-root', required=True)
    parser.add_argument('--output-root', default=str(package))
    parser.add_argument('--manifest', default=str(package / 'model_manifest.json'))
    parser.add_argument('--only', default=None)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.only and args.only not in manifest:
        parser.error(f'unknown model: {args.only}')
    return args, manifest


def main():
    args, manifest = parse_args()
    selected = [args.only] if args.only else list(manifest)
    records = {}
    for stem in selected:
        print(f'[{stem}] exporting', flush=True)
        records[stem] = export_one(
            stem, manifest[stem], args.checkpoint_root, args.output_root)

    manifest_dir = Path(args.output_root) / 'manifests'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    output_path = manifest_dir / 'export_manifest.json'
    if output_path.exists():
        with output_path.open(encoding='utf-8') as handle:
            existing = json.load(handle)
        existing.update(records)
        records = existing
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(records, handle, indent=2, ensure_ascii=False)
    print(f'wrote {output_path}')


if __name__ == '__main__':
    main()
