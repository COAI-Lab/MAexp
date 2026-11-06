"""Extract the supplied RLlib actor weights without importing its training stack."""

from functools import lru_cache
from contextlib import nullcontext
import hashlib
import io
import json
from pathlib import Path
import pickle
import pickletools

import numpy as np


def resolve_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        candidates = [p for p in path.glob('checkpoint-*') if p.is_file() and '.' not in p.name]
        if len(candidates) != 1:
            raise ValueError('Checkpoint directory must contain exactly one unambiguous checkpoint-* file')
        path = candidates[0]
    if not path.is_file():
        raise ValueError('Missing model checkpoint: ' + str(path))
    if path.suffix.lower() in ('.pt', '.pth'):
        return path
    if not (path.parent / 'params.json').is_file():
        raise ValueError('Legacy checkpoint requires adjacent params.json')
    return path


class _NoFilter:
    """Placeholder for the metadata object preceding the weight dictionary."""


def _array_from_buffer(buffer, dtype, shape, order):
    return np.frombuffer(buffer, dtype=dtype).reshape(shape, order=order)


class _WeightReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'ray.rllib.utils.filter' and name == 'NoFilter':
            return _NoFilter
        if module == 'numpy' and name == 'dtype':
            return np.dtype
        if module in ('numpy.core.numeric', 'numpy._core.numeric') and name == '_frombuffer':
            return _array_from_buffer
        raise ValueError('Unsupported object before checkpoint weights: {}.{}'.format(module, name))


def _weight_prefix(worker):
    # Preserve memo references but stop with the completed weight dict on top of
    # the pickle stack. Training policy classes follow it and are never decoded.
    operations = list(pickletools.genops(worker))
    key = next((i for i, (_, arg, _) in enumerate(operations) if isinstance(arg, str) and arg == 'weights'), None)
    if key is None:
        raise ValueError('Checkpoint has no policy weights')
    start = key + 1
    while start < len(operations) and operations[start][0].name in ('MEMOIZE', 'BINPUT', 'LONG_BINPUT'):
        start += 1
    if start >= len(operations) or operations[start][0].name != 'EMPTY_DICT':
        raise ValueError('Unsupported checkpoint weight dictionary')
    depth = 0
    for end in range(start + 1, len(operations)):
        name = operations[end][0].name
        if name == 'MARK':
            depth += 1
        if name in ('APPENDS', 'SETITEMS', 'TUPLE', 'DICT', 'LIST', 'FROZENSET', 'ADDITEMS', 'POP_MARK'):
            depth -= 1
            if depth == 0 and name == 'SETITEMS':
                # FRAME sizes refer to bytes beyond our stopping point. Removing
                # framing leaves the original pickle operations/memo intact.
                return b''.join(worker[pos:operations[i+1][2]]
                                for i, (op, _, pos) in enumerate(operations[:end+1])
                                if op.name != 'FRAME') + pickle.STOP
    raise ValueError('Incomplete checkpoint weights')


def checkpoint_profile(path):
    """Validate the shared actor contract without importing PyTorch or Ray."""
    path = resolve_checkpoint(path)
    if path.suffix.lower() in ('.pt', '.pth'):
        return _tensor_checkpoint(path)[1]
    params_raw = (path.parent / 'params.json').read_bytes()
    custom = json.loads(params_raw).get('model', {}).get('custom_model_config', {})
    scene = custom.get('env_args', {}).get('scene')
    if (custom.get('model_arch_args', {}).get('core_arch') != 'vit_crossatt' or
            custom.get('num_agents') != 3 or
            custom.get('env_args', {}).get('region') != 8):
        raise ValueError('Checkpoint params must describe the three-agent vit_crossatt profile')
    return {'params_sha256': hashlib.sha256(params_raw).hexdigest(),
            'architecture': 'vit_crossatt', 'training_algorithm': custom.get('algorithm'),
            'training_num_agents': custom['num_agents'], 'training_scene': scene}


def read_checkpoint(path):
    path = resolve_checkpoint(path)
    if path.suffix.lower() in ('.pt', '.pth'):
        return _tensor_checkpoint(path)
    raw = path.read_bytes()
    worker = None
    try:
        for op, arg, _ in pickletools.genops(raw):
            if op.name in ('BINBYTES', 'BINBYTES8') and isinstance(arg, bytes) and arg.startswith(b'\x80'):
                worker = arg
                break
        if worker is None:
            raise ValueError('Expected an RLlib checkpoint containing a serialized worker')
        weights = _WeightReader(io.BytesIO(_weight_prefix(worker))).load()
    except (pickle.UnpicklingError, EOFError, IndexError, TypeError) as error:
        raise ValueError('Invalid legacy checkpoint weights: ' + str(error)) from error
    if not isinstance(weights, dict) or not weights or any(
            not isinstance(key, str) or not isinstance(value, np.ndarray) or
            value.dtype != np.float32 or not np.isfinite(value).all() for key, value in weights.items()):
        raise ValueError('Checkpoint weights must be finite float32 arrays')
    metadata = {'checkpoint_path': str(path), 'checkpoint_sha256': hashlib.sha256(raw).hexdigest(),
                'format': 'rllib_legacy'}
    metadata.update(checkpoint_profile(path))
    return weights, metadata


@lru_cache(maxsize=2)
def _load_actor(path, checkpoint_stat, params_stat, device):
    try:
        import torch
        from maexp.models.vit_crossatt import ViTCrossAttModel
    except ImportError as error:
        raise ValueError('vit_crossatt requires optional PyTorch; use a PyTorch-enabled interpreter') from error
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('policy.model.device requests CUDA, but CUDA is unavailable')
    weights, metadata = read_checkpoint(path)
    with torch.random.fork_rng(devices=[]):
        model = ViTCrossAttModel(metadata.get('region_threshold', 125.))
    ignored = model.load_actor_weights(weights)
    model.to(torch.device(device)).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    metadata.update(actor_tensor_count=len(model.state_dict()), ignored_training_keys=ignored,
                    device=device, torch_version=torch.__version__)
    return model, metadata


def load_actor(path, device='cpu'):
    if device not in ('cpu', 'cuda'):
        raise ValueError('policy.model.device supports cpu or cuda')
    path = resolve_checkpoint(path)
    params = path.parent / 'params.json'
    model, metadata = _load_actor(str(path), (path.stat().st_size, path.stat().st_mtime_ns),
                                 ((params.stat().st_size, params.stat().st_mtime_ns) if params.is_file() else None), device)
    return model, dict(metadata)


def load_tensor_file(path):
    """Load native tensor-only files; allow the Namespace in old TaskExp exports.

    PyTorch 1.9 predates weights_only: use only trusted local files there.
    """
    import argparse
    import inspect
    import torch
    kwargs={'map_location':'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        kwargs['weights_only']=True
        allowlist=getattr(torch.serialization,'safe_globals',None)
        with allowlist([argparse.Namespace]) if allowlist else nullcontext():
            return torch.load(path,**kwargs)
    return torch.load(path,**kwargs)


def _tensor_checkpoint(path):
    import torch
    from maexp.models.vit_crossatt import ViTCrossAttModel
    payload=load_tensor_file(path)
    with torch.random.fork_rng(devices=[]):
        expected_state=ViTCrossAttModel().state_dict()
    if not isinstance(payload,dict): raise ValueError('Expected a model checkpoint dictionary')
    if payload.get('format') in ('maexp_actor_v1','maexp_pretrain_v1'):
        metadata=dict(payload['metadata'])
        if metadata.get('architecture')!='vit_crossatt' or metadata.get('training_num_agents')!=3:
            raise ValueError('Unsupported native actor architecture')
        weights=payload['actor']
    elif isinstance(payload.get('model'),dict):
        weights=payload['model']
        expected=set(expected_state)
        allowed=('decoder_embed.','decoder_blocks.','decoder_norm.','decoder_pred.',
                 'critic_blocks.','critic_norm.','to_value.')
        unexpected=[key for key in weights if key not in expected and key not in ('mask_token','decoder_pos_embed') and not key.startswith(allowed)]
        if unexpected: raise ValueError('Unknown TaskExp weights: '+str(unexpected))
        weights={key:value for key,value in weights.items() if key in expected}
        metadata=dict(architecture='vit_crossatt',training_num_agents=3,training_scene=None,
                      training_algorithm='TaskExp',region_threshold=100.,input_contract={'fit_map':False})
    else:
        raise ValueError('Unsupported tensor checkpoint format')
    if not weights or any(not isinstance(value,torch.Tensor) or value.dtype!=torch.float32 or not torch.isfinite(value).all() for value in weights.values()):
        raise ValueError('Actor tensors must be finite float32')
    # Strictly validate keys/shapes now, including during config loading.
    expected=expected_state
    if set(weights)!=set(expected) or any(weights[key].shape!=expected[key].shape for key in expected):
        raise ValueError('Actor weights mismatch in tensor checkpoint')
    metadata.update(checkpoint_path=str(path),checkpoint_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                    format=payload.get('format','taskexp_legacy'))
    return {key:value.detach().cpu().numpy() for key,value in weights.items()},metadata


def actor_metadata(actor,settings):
    return dict(architecture='vit_crossatt',training_num_agents=3,training_algorithm='TaskExp',
                training_scene=settings.get('training_scene'),training_scenes=settings.get('training_scenes'),
                region_threshold=actor.region_threshold,
                input_contract={'fit_map':bool(settings['fit_map']),'model_shape':[125,125],
                                'image_shape':[3,128,128],'history':'individual','crop_reference':'rear_axle'})


def atomic_torch_save(path,payload):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    torch.save(payload,temporary);temporary.replace(path)


def export_actor(path,actor,settings):
    atomic_torch_save(path,dict(format='maexp_actor_v1',metadata=actor_metadata(actor,settings),
                              actor={key:value.detach().cpu() for key,value in actor.state_dict().items()}))
