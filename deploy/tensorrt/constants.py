"""Shared constants and manifest validation for the FPS benchmark."""

import json
import math
from pathlib import Path


DEPTH_MEAN = 2.263805360189078
DEPTH_STD = 2.5188649864301693
SEG_H = 512
SEG_W = 512
WARMUP = 50
ITERS = 100

MODEL_STEMS = (
    'bl_resnet18',
    'ef_resnet18',
    'sd_resnet18',
    'hd_resnet18',
    'ef_mit_b0',
    'sd_mit_b0',
    'hd_mit_b0',
)


def load_manifest(path):
    """Load and strictly validate the deployment manifest."""
    with Path(path).open(encoding='utf-8') as handle:
        manifest = json.load(handle)

    if set(manifest) != set(MODEL_STEMS):
        raise ValueError(f'manifest must contain exactly {sorted(MODEL_STEMS)}')
    required = {
        'backbone', 'fusion', 'run_dir', 'checkpoint', 'config_glob',
        'input_channels', 'onnx_name', 'engine_name',
    }
    for stem, item in manifest.items():
        missing = required - set(item)
        if missing:
            raise ValueError(f'{stem}: missing fields {sorted(missing)}')
        if item['fusion'] not in {'BL', 'EF', 'SD', 'HD'}:
            raise ValueError(f'{stem}: unsupported fusion {item["fusion"]}')
        # BL is RGB-only; every fusion arm carries the depth channel alongside.
        # Channel count, fusion label and run directory always move together,
        # so check them against each other rather than against a literal. A
        # manifest that renames one and forgets the others is the mistake worth
        # catching -- an earlier version simply rejected the string 'baseline',
        # which excluded BL instead of validating it.
        is_baseline = item['fusion'] == 'BL'
        expected_channels = 3 if is_baseline else 4
        if item['input_channels'] != expected_channels:
            raise ValueError(
                f'{stem}: {item["fusion"]} expects {expected_channels} input '
                f'channels, got {item["input_channels"]}')
        if is_baseline != ('baseline' in item['run_dir']):
            raise ValueError(
                f'{stem}: fusion {item["fusion"]} disagrees with '
                f'run_dir {item["run_dir"]}')

    if not math.isfinite(DEPTH_MEAN):
        raise ValueError('depth mean must be finite')
    if not math.isfinite(DEPTH_STD) or DEPTH_STD <= 0:
        raise ValueError('depth standard deviation must be finite and positive')
    return manifest
