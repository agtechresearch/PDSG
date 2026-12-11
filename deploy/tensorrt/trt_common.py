"""TensorRT 8.x/10.x helpers with Torch-managed CUDA buffers."""

from pathlib import Path


def _torch_dtype(np_dtype, torch):
    import numpy as np

    return {
        np.dtype(np.float16): torch.float16,
        np.dtype(np.float32): torch.float32,
        np.dtype(np.int8): torch.int8,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.int64): torch.int64,
        np.dtype(bool): torch.bool,
    }.get(np.dtype(np_dtype), torch.float32)


def load_engine(path):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    with Path(path).open('rb') as handle, trt.Runtime(logger) as runtime:
        engine = runtime.deserialize_cuda_engine(handle.read())
    if engine is None:
        raise RuntimeError(f'failed to deserialize engine: {path}')
    return engine


def setup_io(engine, context):
    """Allocate static engine I/O and return metadata plus an execute closure."""
    import numpy as np
    import tensorrt as trt
    import torch

    tensors = {}
    if hasattr(engine, 'num_io_tensors'):
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        for name in names:
            shape = tuple(engine.get_tensor_shape(name))
            if any(dim <= 0 for dim in shape):
                raise RuntimeError(f'dynamic or invalid shape for {name}: {shape}')
            dtype = _torch_dtype(trt.nptype(engine.get_tensor_dtype(name)), torch)
            buffer = torch.zeros(int(np.prod(shape)), dtype=dtype, device='cuda')
            tensors[name] = {
                'buf': buffer,
                'shape': shape,
                'is_input': engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT,
            }
            context.set_tensor_address(name, buffer.data_ptr())

        def execute(stream):
            return context.execute_async_v3(stream_handle=stream.cuda_stream)
    else:
        bindings = []
        for index in range(engine.num_bindings):
            name = engine.get_binding_name(index)
            shape = tuple(engine.get_binding_shape(index))
            if any(dim <= 0 for dim in shape):
                raise RuntimeError(f'dynamic or invalid shape for {name}: {shape}')
            dtype = _torch_dtype(trt.nptype(engine.get_binding_dtype(index)), torch)
            buffer = torch.zeros(int(np.prod(shape)), dtype=dtype, device='cuda')
            tensors[name] = {
                'buf': buffer,
                'shape': shape,
                'is_input': engine.binding_is_input(index),
            }
            bindings.append(buffer.data_ptr())

        def execute(stream):
            return context.execute_async_v2(
                bindings=bindings, stream_handle=stream.cuda_stream)

    return tensors, execute


def single_input_output(tensors):
    inputs = [item for item in tensors.values() if item['is_input']]
    outputs = [item for item in tensors.values() if not item['is_input']]
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError(
            f'expected one input and one output, got {len(inputs)} and {len(outputs)}')
    return inputs[0], outputs[0]


def named_output(tensors, name):
    item = tensors.get(name)
    if item is None or item['is_input']:
        raise RuntimeError(f'missing output tensor: {name}')
    return item


def depth_output(tensors):
    """The depth output of a depth engine: the only output, or the one named 'depth' (the DA3 engines also output
    'sky', which the pipeline does not read; it is computed either way)."""
    outputs = [n for n, item in tensors.items() if not item['is_input']]
    return tensors[outputs[0]] if len(outputs) == 1 else named_output(tensors, 'depth')
