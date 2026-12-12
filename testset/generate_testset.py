"""Generate reproducible exploration test sets using the simulator's spawn sampler."""

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import yaml

from maexp.core.config import _UniqueLoader, resolve_config
from maexp.envs.exploration import ExplorationEnv
from maexp.envs.maps import PointCloudMap, available_map_names
from maexp.runners.evaluation import load_testset


ROOT = Path(__file__).resolve().parents[1]
SCENES = ('maze', 'random', 'room', 'dungeon', 'indoor', 'outdoor')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configuration(scene, config_path=None, map_root=None, map_split=None, map_names=None):
    """Read simulation settings without requiring test sets, weights, or CUDA."""
    source = Path(config_path).expanduser().resolve() if config_path else (
        ROOT / 'configs/evaluation' / scene / 'voronoi.yaml')
    original = source.read_text(encoding='utf-8')
    values = yaml.load(original, Loader=_UniqueLoader)
    require(isinstance(values, dict) and isinstance(values.get('environment'), dict),
            'Use a simulation or evaluation YAML containing environment settings')
    settings = values['environment']
    require(settings.get('scene') == scene, '--scene must match environment.scene in the config')
    if map_root is not None:
        settings['map_root'] = str(Path(map_root).expanduser().resolve())
    if map_split is not None:
        settings['map_split'] = map_split
    root = (source.parent / Path(settings['map_root']).expanduser()).resolve()
    names = available_map_names(root, scene, settings.get('map_split'))
    selected = names if map_names is None else list(map_names)
    require(bool(selected), 'No complete maps found in the selected scene and split')
    require(len(set(selected)) == len(selected), '--map-names must not contain duplicates')
    require(all(name in names for name in selected),
            'Selected maps are missing or incomplete in this scene and split')
    settings['map_name'] = selected[0]
    values.pop('evaluation', None)
    values.pop('collection', None)
    values.setdefault('experiment', {})['mode'] = 'simulate'
    values.setdefault('agents', {})['initial_states'] = None
    # Sampling only needs the environment; policies and renderers are never run.
    values['policy'] = {'name': 'scripted', 'controls': [[0., 0.]]}
    values['local_planner'] = {'name': 'none'}
    values['global_planner'] = {'name': 'none'}
    values['runtime'] = {'simulation_device': 'cpu'}
    values['visualization'] = {'enabled': False}
    return resolve_config(values, source, original)


def map_data(config, name):
    settings = config['environment']
    return PointCloudMap.load(settings['map_root'], settings['scene'], name,
                              settings['map_resolution'], split=settings['map_split'])


def map_hashes(config, cloud):
    root = Path(config['environment']['map_root'])
    return {str(source.relative_to(root)): sha256(source) for source in cloud.files}


def verify(config, path, metadata):
    """Check hashes, seed replay, native reset, sensing, and collisions."""
    settings = config['environment']
    names = metadata['map_names']
    catalog = available_map_names(settings['map_root'], settings['scene'], settings['map_split'])
    require(all(name in catalog for name in names), 'Selected map catalog has changed')
    require(sha256(path) == metadata['npz_sha256'], 'The test set has changed')
    require(config['agents'] == metadata['agents'], 'Agent settings have changed')
    require(settings == metadata['environment'], 'Environment settings have changed')
    states, ids = load_testset(path, config['agents']['count'], names)
    require(len(states) == metadata['episodes'], 'Episode count has changed')
    require(np.all(states[:, :, 2] == 0), 'Initial speed must be zero')
    require(np.all(np.abs(states[:, :, 3]) <= np.pi), 'Invalid heading')
    counts = np.bincount(ids, minlength=len(names))
    require(counts.min() > 0 and counts.max() - counts.min() <= 1,
            'Episode counts must cover every selected map and differ by at most one')
    require(dict(zip(names, counts.tolist())) == metadata['episodes_per_map'],
            'Episode allocation has changed')
    # Equal poses on different maps represent different evaluation cases.
    cases = np.column_stack((ids, states.reshape(len(states), -1)))
    require(len(np.unique(cases, axis=0)) == len(states), 'Duplicate episodes on the same map')
    seeds = metadata['episode_seeds']
    require(len(seeds) == len(states) and len(set(seeds)) == len(states),
            'Episode seeds must be unique and match the episode count')
    hashes = {}
    for map_id, name in enumerate(names):
        cloud = map_data(config, name)
        current_hashes = map_hashes(config, cloud)
        hashes.update(current_hashes)
        require(all(metadata['map_sha256'].get(key) == digest for key, digest in current_hashes.items()),
                'The map has changed: ' + name)
        free = set(map(tuple, cloud.freespace))
        episode_config = deepcopy(config)
        episode_config['environment']['map_name'] = name
        env = ExplorationEnv(cloud, episode_config)
        for index in np.flatnonzero(ids == map_id):
            saved = states[index]
            require(all(tuple(state[:2]) in free for state in saved),
                    'Initial position is outside map freespace')
            episode_config['agents']['initial_states'] = None
            env.rng = np.random.default_rng(seeds[index])
            require(np.array_equal(env._initial_states(), saved), 'Spawn replay differs')
            episode_config['agents']['initial_states'] = saved.tolist()
            env.reset()
            require(not env.collisions.any(), 'Initial collision')
            require(np.array_equal(np.asarray([v.state for v in env.vehicles]), saved),
                    'Native reset changed the saved states')
    require(hashes == metadata['map_sha256'], 'Map source file list has changed')
    return dict(episodes=len(states), maps=len(names),
                min_episodes_per_map=int(counts.min()), max_episodes_per_map=int(counts.max()),
                all_maps_covered=True, all_positions_in_freespace=True,
                all_initial_speeds_zero=True, all_episode_states_unique=True,
                all_spawns_reproduced_from_seeds=True,
                native_reset_and_sensing_passed=len(states), initial_collisions=0)


def generate(config, path, episodes, seed=4, map_names=None):
    path = Path(path)
    manifest = path.with_suffix('.json')
    require(path.suffix.lower() == '.npz', '--output must end in .npz')
    if path.exists() or manifest.exists():
        raise FileExistsError('Outputs already exist; choose another path or use --verify-only: ' + str(path))
    require(type(episodes) is int and episodes > 0, '--episodes must be a positive integer')
    require(type(seed) is int and seed >= 0, '--seed must be a nonnegative integer')
    config = deepcopy(config)
    config['agents']['initial_states'] = None
    settings = config['environment']
    names = available_map_names(settings['map_root'], settings['scene'], settings['map_split'])
    if map_names is not None:
        require(bool(map_names) and len(set(map_names)) == len(map_names),
                '--map-names must contain distinct map names')
        require(all(name in names for name in map_names), 'Selected maps are missing or incomplete')
        names = list(map_names)
    require(0 < len(names) <= episodes,
            '--episodes must be at least the number of selected maps; use --map-names for a smaller set')
    rng = np.random.default_rng(seed)
    repeats, remainder = divmod(episodes, len(names))
    ids = np.concatenate((np.tile(np.arange(len(names)), repeats),
                          rng.permutation(len(names))[:remainder]))
    rng.shuffle(ids)
    seeds = rng.integers(0, 2**32, size=episodes, dtype=np.uint32)
    require(len(np.unique(seeds)) == episodes, 'Episode seed collision; choose a different --seed')
    states = np.empty((episodes, config['agents']['count'], 4), dtype=np.float32)
    hashes = {}
    for map_id, name in enumerate(names):
        cloud = map_data(config, name)
        episode_config = deepcopy(config)
        episode_config['environment']['map_name'] = name
        env = ExplorationEnv(cloud, episode_config)
        for index in np.flatnonzero(ids == map_id):
            env.rng = np.random.default_rng(int(seeds[index]))
            states[index] = env._initial_states()
        hashes.update(map_hashes(config, cloud))
    metadata = dict(schema_version=2, scene=settings['scene'], map_split=settings['map_split'],
                    seed=seed, episodes=episodes, sampler='ExplorationEnv._initial_states',
                    allocation='Balanced counts; seeded random extra maps and episode order',
                    state_columns=['x', 'y', 'velocity', 'theta'], map_names=names,
                    episodes_per_map=dict(zip(names, np.bincount(ids, minlength=len(names)).tolist())),
                    episode_seeds=[int(value) for value in seeds],
                    environment=settings, agents=config['agents'],
                    initial_collision_clearance=3 * settings['collision_threshold'],
                    map_sha256=hashes, generator_sha256=sha256(__file__))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Validate before publishing. Hard links prevent concurrent overwrites.
    with tempfile.TemporaryDirectory(prefix='.testset-', dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        np.savez_compressed(temporary, text_set=states, test_id=ids.astype(np.int64),
                            map_names=np.asarray(names))
        metadata['npz_sha256'] = sha256(temporary)
        metadata['validation'] = verify(config, temporary, metadata)
        temporary_manifest = temporary.with_suffix('.json')
        temporary_manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.link(temporary, path)
        try:
            os.link(temporary_manifest, manifest)
        except OSError:
            path.unlink()
            raise
    return metadata['validation']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, choices=SCENES)
    parser.add_argument('--episodes', type=int, help='Total episodes; at least one per selected map')
    parser.add_argument('--seed', type=int, default=4, help='Random seed (default: 4)')
    parser.add_argument('--config', type=Path, help='Simulation/evaluation YAML; default: scene Voronoi config')
    parser.add_argument('--map-root', type=Path, help='Override map root (relative to the working directory)')
    parser.add_argument('--map-split', choices=('seen', 'unseen', 'train', 'test'),
                        help='Override map split; default: use the config')
    parser.add_argument('--map-names', nargs='+', help='Select maps in this order; default: all maps in the split')
    parser.add_argument('--output', type=Path, help='Output NPZ; default: testset/<scene>_<split>.npz')
    parser.add_argument('--verify-only', action='store_true', help='Verify an existing NPZ and its JSON manifest')
    args = parser.parse_args(argv)
    if not args.verify_only and args.episodes is None:
        parser.error('--episodes is required when generating a test set')
    try:
        config = configuration(args.scene, args.config, args.map_root, args.map_split, args.map_names)
        split = config['environment']['map_split'] or 'all'
        path = args.output.expanduser().resolve() if args.output else ROOT / 'testset' / (args.scene + '_' + split + '.npz')
        if args.verify_only:
            metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
            # A saved subset keeps its order without repeating --map-names.
            config = configuration(args.scene, args.config, args.map_root, args.map_split,
                                   args.map_names if args.map_names is not None else metadata['map_names'])
            if args.map_names is not None:
                require(args.map_names == metadata['map_names'], 'Selected map order differs from the manifest')
            result = verify(config, path, metadata)
        else:
            result = generate(config, path, args.episodes, args.seed, args.map_names)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, 'Test set generation/verification failed: ' + str(error) + '\n')
    print(str(path) + ': ' + json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
