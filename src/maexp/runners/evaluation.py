"""Sequential, reproducible evaluation using the native simulation runner."""

import inspect
import json
from pathlib import Path

import numpy as np

from maexp.core.config import ConfigError
from maexp.runners.simulation import _EpisodeMetrics, run_simulation


def _numeric_array(value, name):
    # Torch is optional: conversion operates on tensor capabilities without
    # importing it for the ordinary NumPy dataset path.
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or not np.isfinite(array).all():
        raise ConfigError(name + ' must contain finite numeric values (not booleans or strings)')
    return array


def load_testset(path, agent_count, map_names):
    """Load explicit poses and map indices; never choose maps or spawns randomly."""
    path = Path(path)
    if not isinstance(map_names, list) or not map_names or any(
            not isinstance(name, str) or not name.strip() or Path(name).name != name
            for name in map_names) or len(set(map_names)) != len(map_names):
        raise ConfigError('evaluation.map_names must contain distinct map names')
    if type(agent_count) is not int or agent_count <= 0:
        raise ConfigError('agent_count must be a positive integer')
    if path.suffix.lower() == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            if not {'text_set', 'test_id'}.issubset(archive.files):
                raise ConfigError('Testset requires text_set and test_id keys')
            states = _numeric_array(archive['text_set'], 'text_set')
            map_ids = _numeric_array(archive['test_id'], 'test_id')
    elif path.suffix.lower() == '.pt':
        try:
            import torch
        except ImportError as error:
            raise ConfigError('Loading a .pt testset requires optional PyTorch; use .npz otherwise') from error
        kwargs = {'map_location': 'cpu'}
        # PyTorch 1.9 accepts **pickle_load_args but does not support this
        # keyword. Only pass it when the public signature explicitly supports it.
        if 'weights_only' in inspect.signature(torch.load).parameters:
            kwargs['weights_only'] = True
        dataset = torch.load(str(path), **kwargs)
        if not isinstance(dataset, dict) or not {'text_set', 'test_id'}.issubset(dataset):
            raise ConfigError('Testset requires a dictionary with text_set and test_id keys')
        states = _numeric_array(dataset['text_set'], 'text_set')
        map_ids = _numeric_array(dataset['test_id'], 'test_id')
    else:
        raise ConfigError('Testset must be a .pt or .npz file')
    if states.ndim != 3 or states.shape[1:] != (agent_count, 4) or len(states) == 0:
        raise ConfigError('text_set must have nonempty shape (episodes, agent_count, 4)')
    if map_ids.shape == (len(states), 1):
        map_ids = map_ids[:, 0]
    if map_ids.shape != (len(states),):
        raise ConfigError('test_id must contain one map index per episode')
    if ((map_ids < 0).any() or (map_ids >= len(map_names)).any()
            or (map_ids != np.floor(map_ids)).any()):
        raise ConfigError('test_id must contain integral indices into evaluation.map_names')
    with np.errstate(over='ignore'):
        states = states.astype(np.float32)
    if not np.isfinite(states).all():
        raise ConfigError('text_set values must be representable as finite float32')
    return states, map_ids.astype(np.int64)


def _atomic_json(path, values):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _episode_summary(run_dir, agent_count):
    """Reduce native step records without retaining trajectories or all steps."""
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    metrics = _EpisodeMetrics(agent_count)
    with (run_dir / 'steps.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            metrics.update(record['states'], record['rewards'], record['step'], record['coverage'])
    summary.update(metrics.summary())
    return summary


def run_evaluation(config):
    """Compatibility entry point; evaluation and collection share run_batch."""
    from maexp.runners.batch import run_batch
    return run_batch(config, simulate=run_simulation)
