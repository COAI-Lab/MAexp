"""Replay a numerics artifact: python -m maexp.pretrain.debug_numerics --help."""
import argparse
import inspect
from contextlib import nullcontext
import json
from pathlib import Path

import torch

from maexp.models.checkpoint import load_tensor_file
from maexp.models.taskexp import TaskExpModel
from maexp.pretrain.numerics import tensor_stats


def tensors(value, prefix='output'):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from tensors(item, prefix + '.' + str(key))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensors(item, prefix + '.' + str(index))


def bad_tensors(value):
    return {name: tensor_stats(tensor) for name, tensor in tensors(value)
            if (tensor.is_floating_point() or tensor.is_complex())
            and not bool(torch.isfinite(tensor).all())}


def trace_forward(model, batch, precision, trace_ops=False):
    """Observe first nonfinite module/operator; always remove temporary hooks."""
    if precision not in ('fp32', 'fp16', 'bf16'):
        raise ValueError('Unknown precision: ' + precision)
    device = next(tensors(batch))[1].device
    result = dict(precision=precision, first_bad_module=None, first_bad_operation=None)
    handles, stack = [], []

    def before(name):
        def hook(module, args):
            stack.append(name)
        return hook

    def after(name):
        def hook(module, args, output):
            if result['first_bad_module'] is None:
                bad = bad_tensors(output)
                if bad:
                    result['first_bad_module'] = dict(name=name, type=type(module).__name__,
                                                     bad_outputs=bad,
                                                     inputs={k: tensor_stats(v) for k, v in tensors(args, 'input')})
            stack.pop()
        return hook

    mode = nullcontext()
    if trace_ops:
        # Optional: old training installations can still use module hooks.
        try:
            from torch.utils._python_dispatch import TorchDispatchMode
        except ImportError:
            result['operation_trace_unavailable'] = 'TorchDispatchMode is unavailable; module tracing remains enabled.'
            trace_ops = False

    if trace_ops:
        class FirstBadOperation(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                output = func(*args, **(kwargs or {}))
                if result['first_bad_operation'] is None:
                    if 'masked_fill' in str(func):
                        # Do not materialize full statistics for the intentionally
                        # masked -inf logits (large in a full training batch).
                        bad = {k: tensor_stats(v) for k, v in tensors(output)
                               if v.is_floating_point() and bool((torch.isnan(v) | torch.isposinf(v)).any())}
                    else:
                        bad = bad_tensors(output)
                    if bad:
                        result['first_bad_operation'] = dict(operation=str(func),
                            module=stack[-1] if stack else '<root>', bad_outputs=bad,
                            inputs={k: tensor_stats(v) for k, v in tensors(args, 'input')})
                return output

        mode = FirstBadOperation()
    try:
        for name, module in model.named_modules():
            handles.append(module.register_forward_pre_hook(before(name)))
            handles.append(module.register_forward_hook(after(name)))
        dtype = torch.float16 if precision == 'fp16' else torch.bfloat16
        if precision == 'fp32':
            amp = nullcontext()
        elif device.type == 'cuda':
            amp = torch.cuda.amp.autocast() if precision == 'fp16' else torch.cuda.amp.autocast(dtype=dtype)
        else:
            amp = torch.autocast(device.type, dtype=dtype)
        with torch.no_grad(), mode, amp:
            output = model(batch)
        result['bad_outputs'] = bad_tensors(output)
        result['finite'] = not result['bad_outputs']
    finally:
        for handle in handles:
            handle.remove()
    return result


def replay(artifact, device='cpu', precisions=('fp32',), trace_ops=False):
    payload = load_tensor_file(artifact)
    if payload.get('format') != 'maexp_numerics_v1' or payload.get('batch') is None:
        raise ValueError('Expected maexp_numerics_v1 artifact with a captured batch')
    options = payload['config']['pretrain']
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    batch = {k: v.to(device) for k, v in payload['batch'].items()}
    report = dict(artifact=str(artifact), context=payload['context'],
                  torch_version=str(torch.__version__), device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  batch_truncated=payload.get('batch_truncated', False), samples=payload['samples'],
                  limitation='Captured samples may not reproduce original full-batch kernels; RNG was captured after the failed forward.',
                  runs=[])
    cuda_rng_compatible = (device.type != 'cuda' or payload.get('cuda_rng') is None
                           or payload['cuda_rng'].numel() == torch.cuda.get_rng_state(device).numel())
    if not cuda_rng_compatible:
        report['rng_warning'] = 'CUDA RNG format differs from artifact; replay uses config seed, not exact saved CUDA RNG.'
    # Keep replay from changing RNG of a live training process.
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        for precision in precisions:
            if device.type == 'cuda' and precision == 'bf16' and (
                    'dtype' not in inspect.signature(torch.cuda.amp.autocast).parameters
                    or not torch.cuda.is_bf16_supported()):
                report['runs'].append(dict(precision=precision, skipped='BF16 autocast unsupported by this runtime/device'))
                continue
            model = TaskExpModel(options['decoder_depth'], options['region_threshold']).to(device)
            model.load_state_dict(payload['model'], strict=True)
            model.train(payload['context'].get('phase') == 'train')
            torch.set_rng_state(payload['torch_rng'])
            if device.type == 'cuda' and payload.get('cuda_rng') is not None:
                if cuda_rng_compatible:
                    torch.cuda.set_rng_state(payload['cuda_rng'], device)
                else:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(payload['config']['experiment']['seed'])
            report['runs'].append(trace_forward(model, batch, precision, trace_ops=trace_ops))
            del model
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precisions', nargs='+', choices=['fp16', 'bf16', 'fp32'], default=['fp16', 'bf16', 'fp32'])
    parser.add_argument('--trace-ops', action='store_true')
    args = parser.parse_args()
    report = replay(args.artifact, args.device, args.precisions, args.trace_ops)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(destination), runs=report['runs']), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
