"""Collect observation-only world grids without changing the exploration policy."""

import hashlib
import json
from pathlib import Path

import numpy as np

from maexp.policies.preprocessors.pointcloud_grid import PointCloudGridPreprocessor


# Final training archives omit transition/debug fields retained during filtering.
SAMPLE_FIELDS = ('schema_version', 'map_name', 'input', 'states',
                 'communication_mask', 'collided', 'goals', 'goal_valid',
                 'step', 'training_mask')


class _CollectionPreprocessor(PointCloudGridPreprocessor):
    """Use the saved origin in float64 for every collection-only cell conversion."""
    def __init__(self, config, agent_count):
        super().__init__(config, agent_count)
        self.origin = np.asarray(config['origin'], dtype=np.float64)


def _save(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def discounted_returns(rewards, gamma):
    """Finite-horizon Return over actual sampling intervals, without bootstrap."""
    rewards = np.asarray(rewards, dtype=np.float64)
    result = np.zeros_like(rewards)
    running = np.zeros(rewards.shape[1], dtype=np.float64)
    for index in range(len(rewards)-1, -1, -1):
        running = rewards[index] + gamma * running
        result[index] = running
    return result


def _collection_canvas(map_data, preprocessing):
    """Fit this map plus one metre per side, using the configured grid lattice."""
    bounds = np.asarray(map_data.bounds, dtype=np.float64)
    lower, upper = bounds[[0, 2]], bounds[[1, 3]]
    padding = 1.
    resolution = float(preprocessing['resolution'])
    reference = np.asarray(preprocessing['origin'], dtype=np.float64)
    origin = (reference + np.floor((lower-padding-reference)/resolution)*resolution).astype(np.float32)
    # PointCloudGridPreprocessor stores float32 origins. Round outward if its
    # conversion would otherwise consume any of the requested lower margin.
    outward = np.nextafter(origin, np.full(2, -np.inf, dtype=np.float32))
    origin = np.where(origin.astype(np.float64) > lower-padding, outward, origin)
    shape = np.ceil((upper+padding-origin.astype(np.float64))/resolution).astype(np.int64)
    config = dict(preprocessing, origin=origin.tolist(), shape=shape.tolist(), sharing='none')
    metadata = {'map_bounds': bounds.tolist(), 'map_size_m': (upper-lower).tolist(),
                'canvas_padding_m': padding}
    return config, metadata


def load_sample_metadata(path):
    """Resolve compact batch metadata or the historical per-run metadata."""
    path = Path(path)
    legacy = path.parent.parent / 'metadata.json'
    if legacy.is_file():
        base = legacy.parent
        metadata = json.loads(legacy.read_text(encoding='utf-8'))
    else:
        base = path.parents[2]
        batch = json.loads((base / 'metadata.json').read_text(encoding='utf-8'))
        with np.load(path, allow_pickle=False) as archive:
            map_name = str(archive['map_name'])
        metadata = dict(batch['dataset'], **batch['maps'][map_name])
    metadata['ground_truth'] = str(base / metadata['ground_truth'])
    return metadata


def load_sample(path, metadata=None, ground_truth=None):
    """Read one joint sample and its separately stored, immutable map truth."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    version = int(result['schema_version'])
    if version not in (1, 2):
        raise ValueError('Unsupported collection schema')
    metadata = load_sample_metadata(path) if metadata is None else metadata
    if metadata.get('schema_version', version) != version:
        raise ValueError('Sample and collection metadata schema versions differ')
    if ground_truth is None:
        with np.load(metadata['ground_truth'], allow_pickle=False) as archive:
            ground_truth = {key: archive[key] for key in ('GT', 'origin', 'resolution')}
    result.update(ground_truth)
    inputs = result['input']
    shape_valid = (inputs.ndim == 3 if version == 1 else inputs.ndim == 4 and inputs.shape[1] == 3)
    if (inputs.dtype != np.uint8 or not shape_valid or result['GT'].ndim != 2
            or inputs.shape[-2:] != result['GT'].shape):
        raise ValueError('Collection input and GT must share the original world grid')
    return result


class EpisodeCollector:
    def __init__(self, config, directory, map_data, options):
        import os
        self.settings = options['settings']
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.batch_directory = Path(options['batch_directory'])
        self.batch_directory.mkdir(parents=True, exist_ok=True)
        self.pending_directory = self.directory / '.pending'
        self.pending_directory.mkdir()
        # Teacher planning may fuse maps; the dataset must preserve each source agent's history.
        preprocessing, geometry = _collection_canvas(map_data, config['policy']['preprocessor'])
        self.preprocessor = _CollectionPreprocessor(preprocessing, config['agents']['count'])
        self.grid = self.preprocessor
        self.count = config['agents']['count']
        self.interval = self.settings['sample_every_n_steps']
        self.pending = None
        self.records = []
        truth = np.zeros(self.grid.shape, dtype=np.uint8)
        # Interior obstacle samples are not boundary supervision. Keep those cells unspecified.
        self._cells(map_data.obstacles)  # Validate workspace coverage without painting interiors.
        for value, points in [(1, map_data.freespace), (2, map_data.boundary)]:
            cells = self._cells(points)
            truth[cells[:, 0], cells[:, 1]] = value
        map_directory = self.batch_directory / 'maps' / map_data.name
        map_directory.mkdir(parents=True, exist_ok=True)
        truth_path = map_directory / 'GT.npz'
        hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in map_data.files}
        map_metadata = {'schema_version': 2, 'truth_representation': 'freespace_and_boundary_only',
                        'map_name': map_data.name, 'scene': config['environment']['scene'],
                        'map_sha256': hashes, 'normalization': map_data.normalization,
                        'origin': self.grid.origin.tolist(), 'shape': list(self.grid.shape),
                        'resolution': self.grid.resolution, **geometry,
                        'ground_truth': os.path.relpath(str(truth_path), str(self.batch_directory))}
        metadata_path = self.batch_directory / 'metadata.json'
        batch_metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
        maps = batch_metadata.setdefault('maps', {})
        if truth_path.exists():
            if maps.get(map_data.name) != map_metadata:
                raise ValueError('Map or grid changed within one collection batch')
        else:
            _save(truth_path, {'schema_version': np.int32(2), 'GT': truth, 'origin': self.grid.origin,
                               'resolution': np.float64(self.grid.resolution)})
        maps[map_data.name] = map_metadata
        self.map_name = map_data.name
        self.metadata = {'schema_version': 2, 'layout': 'compact_episodes',
                         'sample_fields': list(SAMPLE_FIELDS),
                         'coordinate_frame': 'world', 'axis_order': 'agent,channel,x,y',
                         'state_reference': 'rear axle; [x(m),y(m),speed(m/s),heading(rad)]',
                         'input_channels': ['own_explored_free', 'own_observed_boundary', 'agent_locations'],
                         'input_encoding': {'free_and_boundary': {'absent': 0, 'present': 1},
                                            'agent_locations': {'absent': 0, 'communicable_neighbor': 1, 'self': 2}},
                         'ground_truth_encoding': {'unspecified': 0, 'free': 1, 'boundary': 2},
                         'ground_truth_representation': 'freespace_and_boundary_only; obstacle interiors unspecified',
                         'sharing': self.grid.sharing, 'sample_order': 'ascending agent_id',
                         'policy_sharing': config['policy']['preprocessor']['sharing'],
                         'input': 'individual own-observation history on map bounds plus 1m per side; world coordinates, configured resolution, no crop or resizing',
                         'agent_locations': 'current rear-axle cells; self plus directly communicable neighbors',
                         'training_mask': 'valid exploration goal, no start/end collision, Return > min_return',
                         'return_filter': 'finite-horizon discounted interval rewards; no bootstrap at truncation; reward and Return used only during collection',
                         'raw_pointclouds': False}
        if 'dataset' in batch_metadata and batch_metadata['dataset'] != self.metadata:
            raise ValueError('Collection format changed within one batch')
        batch_metadata['dataset'] = self.metadata
        if 'provenance' in options:
            batch_metadata.setdefault('provenance', options['provenance'])
        temporary = metadata_path.with_name('metadata.json.tmp')
        temporary.write_text(json.dumps(batch_metadata, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(metadata_path)

    def _cells(self, points):
        cells = np.floor((np.asarray(points)[:, :2] - self.grid.origin) / self.grid.resolution).astype(np.int64)
        if np.any(cells < 0) or np.any(cells >= self.grid.shape):
            raise ValueError('Observed geometry outside the map-padded collection canvas')
        return cells

    def before_step(self, observation, decision, navigation, controls):
        # Independent state: never read or mutate private policy grids/history/RNG.
        prepared = self.preprocessor.process(observation)
        if observation['step'] % self.interval:
            return
        if self.pending is not None:
            self._close(observation)
        inputs = np.zeros((self.count, 3, *self.grid.shape), dtype=np.uint8)
        positions = self._cells(prepared.states)
        links = np.asarray(observation['communication_mask'])
        for index, grid in enumerate(prepared.maps):
            inputs[index, 0] = grid.free
            inputs[index, 1] = grid.obstacles
            neighbors = positions[links[index]]
            inputs[index, 2, neighbors[:, 0], neighbors[:, 1]] = 1
            own = positions[index]
            inputs[index, 2, own[0], own[1]] = 2
        dynamic = np.zeros((self.count, *self.grid.shape), dtype=bool)
        for index, frame in enumerate(observation['agents']):
            cells = self._cells(frame.dynamic_points)
            dynamic[index, cells[:, 0], cells[:, 1]] = True
        self.pending = {'schema_version': np.int32(2), 'map_name': np.asarray(self.map_name),
                        'input': inputs, 'dynamic': dynamic,
                        'states': prepared.states, 'agent_ids': np.arange(self.count, dtype=np.int32),
                        'communication_mask': np.asarray(observation['communication_mask']).copy(),
                        'collided': ~prepared.active, 'goals': decision.values.copy(),
                        'goal_valid': decision.valid.copy(), 'controls': np.asarray(controls).copy(),
                        'step': np.int64(observation['step']), 'timestamp': np.float64(observation['timestamp']),
                        'decision_revision': np.int64(decision.revision),
                        'waypoints': np.zeros((self.count, 2), dtype=np.float32) if navigation is None else navigation.decision.values.copy(),
                        'waypoint_valid': np.zeros(self.count, dtype=bool) if navigation is None else navigation.decision.valid & decision.valid,
                        'reward': np.zeros(self.count, dtype=np.float64)}

    def after_step(self, observation, rewards, terminated, reason):
        self.pending['reward'] += rewards
        if terminated:
            self._close(observation, reason)

    def _close(self, observation, reason=None):
        sample = self.pending
        sample.update(next_state=np.asarray([frame.state for frame in observation['agents']]),
                      next_collided=np.asarray([frame.collided for frame in observation['agents']]),
                      next_step=np.int64(observation['step']), next_timestamp=np.float64(observation['timestamp']),
                      terminated=np.bool_(reason is not None and reason != 'max_steps'),
                      truncated=np.bool_(reason == 'max_steps'))
        path = self.pending_directory / ('step_{:06d}.npz'.format(int(sample['step'])))
        _save(path, sample)
        self.records.append((path, sample['reward'].copy()))
        self.pending = None

    def finish(self, coverage):
        returns = discounted_returns([reward for _, reward in self.records], self.settings['gamma'])
        keep_episode = coverage >= self.settings['min_episode_coverage']
        summary = {'candidate_samples': len(self.records), 'saved_samples': 0, 'discarded_samples': 0,
                   'saved_agent_targets': 0, 'invalid_goal_targets': 0, 'collision_targets': 0,
                   'low_return_targets': 0, 'filter_reason': None if keep_episode else 'episode_coverage'}
        saved = []
        for index, (path, _) in enumerate(self.records):
            with np.load(path, allow_pickle=False) as archive:
                sample = {key: archive[key] for key in archive.files}
            valid = sample['goal_valid']
            collision = sample['collided'] | sample['next_collided']
            good_return = returns[index] > self.settings['min_return']
            mask = valid & ~collision & good_return
            summary['invalid_goal_targets'] += int((~valid).sum())
            summary['collision_targets'] += int(collision.sum())
            summary['low_return_targets'] += int((~good_return).sum())
            if keep_episode and mask.any():
                sample['training_mask'] = mask
                output = self.directory / path.name
                _save(output, {key: sample[key] for key in SAMPLE_FIELDS})
                saved.append(output)
                summary['saved_samples'] += 1
                summary['saved_agent_targets'] += int(mask.sum())
            else:
                summary['discarded_samples'] += 1
            path.unlink()
        self.pending_directory.rmdir()
        summary['discarded_agent_targets'] = len(self.records) * self.count - summary['saved_agent_targets']
        count = self.settings['preview_samples']
        if count and saved:
            from maexp.visualization.collection import render_sample
            for path in saved[-count:]:
                render_sample(path, self.batch_directory / 'previews' / self.directory.name / (path.stem + '.png'))
        return summary
