"""Sequential, reproducible evaluation using the native simulation runner."""

import inspect
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from maexp.core.config import ConfigError
from maexp.envs.maps import PointCloudMap
from maexp.runners.simulation import _EpisodeMetrics, _navigation_grid, run_simulation


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def evaluation_protocol(config, testset_sha256):
    """Record policy-independent conditions shared by comparable evaluations."""
    environment = deepcopy(config['environment'])
    map_root = Path(environment.pop('map_root'))
    environment.pop('map_name', None)  # The ordered testset mapping selects maps.
    agents = deepcopy(config['agents'])
    agents.pop('initial_states', None)  # Initial states come from the testset.
    settings = config['evaluation']
    maps = {name: {part: _file_sha256(map_root / environment['scene'] / (name + '_' + part + '.npy'))
                   for part in ('freespace', 'obstacles', 'boundary')}
            for name in settings['map_names']}
    params = config['policy'].get('params', {})
    conditions = dict(schema_version=2, testset_sha256=testset_sha256, map_sha256=maps,
                      map_names=settings['map_names'], start_index=settings['start_index'],
                      max_episodes=settings['max_episodes'], seed=config['experiment']['seed'],
                      environment=environment, agents=agents, local_planner=config['local_planner'],
                      global_planner=config['global_planner'], runtime=config['runtime'],
                      policy_timing={key: params.get(key) for key in ('replan_interval', 'reached_radius')})
    conditions['policy_timing']['async_replan'] = (
        params.get('async_replan', True) if config['policy']['name'] in ('voronoi', 'apf', 'rrt') else False)
    conditions['policy_timing']['navigation_reselection'] = (
        config['global_planner']['name'] == 'astar' and
        (config['policy']['name'] == 'vit_crossatt' or conditions['policy_timing']['async_replan']))
    if config['global_planner']['name'] == 'astar':
        conditions['navigation_grids'] = {}
        for name in settings['map_names']:
            map_data = PointCloudMap.load(map_root, environment['scene'], name, environment['map_resolution'])
            grid, bounds = _navigation_grid(config, map_data)
            conditions['navigation_grids'][name] = dict(
                grid=deepcopy(grid), map_bounds=None if bounds is None else bounds.tolist())
    digest = hashlib.sha256(json.dumps(conditions, sort_keys=True, separators=(',', ':'),
                                      allow_nan=False).encode()).hexdigest()
    return dict(sha256=digest, conditions=conditions)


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
