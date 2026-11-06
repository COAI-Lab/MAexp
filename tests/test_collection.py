from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import yaml

from helpers import write_fixture
from maexp.core.config import ConfigError, load_config
from maexp.runners.simulation import run_simulation


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = write_fixture(self.root, steps=5, visualize=False)
        self.values = yaml.safe_load(self.path.read_text())
        self.values['policy'] = {'name': 'voronoi', 'preprocessor': {
            'origin': [0., 0.], 'shape': [31, 31], 'resolution': 1., 'sharing': 'none'}}
        self.values['local_planner'] = {'name': 'dwa'}
        self.values['collection'] = {'sample_every_n_steps': 2, 'min_episode_coverage': 0.,
                                     'min_return': -1.e6, 'preview_samples': 1}

    def load(self, values=None):
        self.path.write_text(yaml.safe_dump(self.values if values is None else values))
        return load_config(self.path)

    def test_collection_block_defaults_validation_and_all_map_resources(self):
        config = self.load()
        self.assertEqual(config['collection']['map_names'], ['fixture'])
        self.assertEqual(config['collection']['episodes_per_map'], 1)
        for changes in [{'sample_every_n_steps': 0}, {'gamma': 1.1}, {'gamma': True},
                        {'target_saved_episodes': 0}, {'target_saved_episodes': True},
                        {'target_saved_episodes': 1.5},
                        {'min_return': float('nan')}, {'min_episode_coverage': -1},
                        {'map_names': []}, {'map_names': ['../fixture']},
                        {'map_names': ['fixture', 'fixture']}, {'episodes_per_map': True},
                        {'preview_samples': -1}, {'unknown': 1}, {'map_names': ['missing']}]:
            values = deepcopy(self.values)
            values['collection'].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ConfigError):
                self.load(values)
        values = deepcopy(self.values)
        values['evaluation'] = {}
        with self.assertRaises(ConfigError):
            self.load(values)
        self.assertFalse((self.root / 'results').exists())

    def test_episode_contains_only_samples_and_map_metadata_is_saved_once(self):
        from maexp.runners.batch import run_batch
        directory = run_batch(self.load())
        row = json.loads((directory / 'episodes.jsonl').read_text())
        episode = Path(row['run_dir'])
        self.assertEqual(episode.parent, directory / 'episodes')
        self.assertEqual(sorted(path.name for path in episode.iterdir()),
                         ['step_000000.npz', 'step_000002.npz', 'step_000004.npz'])
        self.assertEqual(list((directory / 'maps/fixture').iterdir()),
                         [directory / 'maps/fixture/GT.npz'])
        self.assertEqual(len(list(directory.rglob('metadata.json'))), 1)
        metadata = json.loads((directory / 'metadata.json').read_text())
        self.assertEqual(metadata['maps']['fixture']['map_size_m'], [31., 31.])
        self.assertEqual(len(list((directory / 'previews').rglob('*.png'))), 1)

    def test_target_saved_episodes_cycles_maps_and_excludes_rejected_attempts(self):
        from maexp.runners.batch import run_batch
        from maexp.core.config import ExperimentConfig
        values = deepcopy(dict(self.load()))
        values['collection'].update(target_saved_episodes=2, map_names=['first', 'second'],
                                    min_episode_coverage=float(np.nextafter(.92, np.inf)))
        seen = []
        outcomes = [(.92, 0), (.95, 0), None, (.93, 3), (.96, 2)]
        def simulate(config, collection):
            index = len(seen)
            self.assertLess(index, len(outcomes), 'Target runner failed to stop')
            seen.append((config['environment']['map_name'], config['experiment']['seed']))
            if outcomes[index] is None:
                raise RuntimeError('failed attempt')
            coverage, saved = outcomes[index]
            collection['result'].update(initial_states=[[1., 2., 0., 0.]], summary={
                'coverage': coverage, 'success_95': coverage >= .95,
                'collection': {'saved_samples': saved, 'saved_agent_targets': saved,
                               'discarded_samples': 3-saved}})
            return Path(config['experiment']['output_dir'])
        directory = run_batch(ExperimentConfig(values, self.path, self.path.read_text()), simulate=simulate)
        self.assertEqual(seen, [('first',4),('second',5),('first',6),('second',7),('first',8)])
        summary = json.loads((directory/'summary.json').read_text())
        self.assertEqual((summary['processed'], summary['saved_episodes'], summary['failed']), (5,2,1))
        self.assertEqual(summary['target_saved_episodes'], 2)
        self.assertEqual(summary['status'], 'completed')
        self.assertEqual(summary['total'], 5)
        metadata = json.loads((directory/'metadata.json').read_text())
        self.assertEqual(metadata['episode_count'], 5)
        self.assertEqual(metadata['saved_episode_count'], 2)
        self.assertEqual(metadata['status'], 'completed')

    def test_collection_can_save_only_final_global_frame(self):
        from maexp.runners.batch import run_batch
        self.values['visualization'].update(enabled=True, save_on_reset=False, save_every_n_steps=6)
        self.values['collection']['preview_samples'] = 0
        directory = run_batch(self.load())
        frames = list((directory/'visualizations').rglob('*.png'))
        self.assertEqual([p.name for p in frames], ['step_000005.png'])
        self.assertGreater(frames[0].stat().st_size, 0)

    def test_published_samples_only_store_pretraining_fields(self):
        from maexp.runners.batch import run_batch
        directory = run_batch(self.load())
        expected = {'schema_version', 'map_name', 'input', 'states',
                    'communication_mask', 'collided', 'goals', 'goal_valid',
                    'step', 'training_mask'}
        for path in directory.glob('episodes/*/step_*.npz'):
            with np.load(path, allow_pickle=False) as sample:
                self.assertEqual(set(sample.files), expected)
        metadata = json.loads((directory / 'metadata.json').read_text())['dataset']
        self.assertEqual(set(metadata['sample_fields']), expected)
        self.assertNotIn('dynamic', metadata)
        with np.load(directory / 'maps/fixture/GT.npz', allow_pickle=False) as truth:
            self.assertEqual(set(truth.files), {'schema_version', 'GT', 'origin', 'resolution'})

    def test_native_batch_saves_training_inputs_and_preserves_simulation(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        config = self.load()
        directory = run_batch(config)
        records = [json.loads(row) for row in (directory / 'episodes.jsonl').read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['status'], 'completed')
        run_dir = Path(records[0]['run_dir'])
        files = sorted(run_dir.glob('step_*.npz'))
        self.assertEqual(len(files), 3)
        samples = [load_sample(path) for path in files]
        self.assertEqual([int(s['step']) for s in samples], [0, 2, 4])
        self.assertEqual(int(samples[0]['schema_version']), 2)
        self.assertEqual(samples[0]['input'].shape, (2, 3, 34, 34))
        self.assertEqual(samples[0]['input'].dtype, np.uint8)
        self.assertEqual(samples[0]['GT'].shape, (34, 34))
        np.testing.assert_array_equal(samples[0]['origin'], [-2., -2.])
        self.assertEqual(int(samples[0]['GT'][2, 12]), 2)
        self.assertEqual(int(samples[0]['GT'][12, 12]), 1)
        self.assertEqual(int(samples[0]['input'][0, 0, 22, 22]), 0)
        self.assertEqual(int(samples[0]['input'][1, 0, 22, 22]), 1)
        for s in samples:
            self.assertFalse({'free_points', 'obstacle_points', 'dynamic_points', 'pointcloud'} & set(s))
        # Replay without collection to check dynamics, teacher decisions and filtering.
        plain = deepcopy(dict(config))
        plain.pop('collection')
        baseline_path = self.root / 'baseline.yaml'
        baseline_path.write_text(yaml.safe_dump(plain))
        baseline = run_simulation(load_config(baseline_path))
        rows = [json.loads(line) for line in (baseline / 'steps.jsonl').read_text().splitlines()]
        intervals = [(0, 2), (2, 4), (4, 5)]
        rewards = [np.sum([r['rewards'] for r in rows[start+1:end+1]], axis=0)
                   for start, end in intervals]
        returns = [rewards[0]+.6*rewards[1]+.36*rewards[2],
                   rewards[1]+.6*rewards[2], rewards[2]]
        for s, (step, end), discounted_return in zip(samples, intervals, returns):
            np.testing.assert_allclose(s['states'], rows[step]['states'])
            np.testing.assert_array_equal(s['goal_valid'], rows[step+1]['policy']['valid'])
            for agent in np.flatnonzero(s['goal_valid']):
                np.testing.assert_allclose(s['goals'][agent], rows[step+1]['policy']['goals'][agent])
            expected = (np.asarray(rows[step+1]['policy']['valid'])
                        & ~np.asarray(rows[step]['collisions'])
                        & ~np.asarray(rows[end]['collisions'])
                        & (discounted_return > config['collection']['min_return']))
            np.testing.assert_array_equal(s['training_mask'], expected)
        self.assertEqual(len(list(directory.glob('maps/*/GT.npz'))), 1)
        self.assertEqual(len(list((directory / 'previews').rglob('*.png'))), 1)
        self.assertFalse(list(directory.rglob('*.mp4')))
        self.assertFalse(list(directory.rglob('*.tmp')))
        self.assertFalse(list(directory.rglob('.pending')))

        # Live collection metrics must match reduction of the persisted evaluation log.
        from maexp.runners.evaluation import _episode_summary
        expected = _episode_summary(baseline, config['agents']['count'])
        for key, value in expected.items():
            if key != 'run_dir':
                self.assertEqual(records[0]['summary'][key], value)
        self.assertFalse((run_dir / 'steps.jsonl').exists())

    def test_episode_filter_records_reason_and_does_not_publish_samples(self):
        from maexp.runners.batch import run_batch
        self.values['collection']['min_episode_coverage'] = 1.
        directory = run_batch(self.load())
        row = json.loads((directory / 'episodes.jsonl').read_text())
        summary = row['summary']['collection']
        self.assertEqual(summary['saved_samples'], 0)
        self.assertEqual(summary['discarded_samples'], 3)
        self.assertEqual(summary['filter_reason'], 'episode_coverage')
        self.assertFalse(list(directory.glob('episodes/*/step_*.npz')))

    def test_multi_map_collection_requires_random_spawns(self):
        for path in (self.root / 'maps/maze').glob('fixture_*.npy'):
            shutil.copyfile(path, path.with_name(path.name.replace('fixture_', 'second_')))
        second_path = self.root / 'maps/maze/second_freespace.npy'
        second = np.load(second_path)
        np.save(second_path, second[~((second[:, 0] == 10) & (second[:, 1] == 10))])
        self.values['collection']['map_names'] = ['fixture', 'second']
        with self.assertRaisesRegex(ConfigError, 'initial_states'):
            self.load()
        self.values['agents']['initial_states'] = None
        config = self.load()
        from maexp.runners.batch import run_batch
        directory = run_batch(config)
        rows = [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]
        self.assertEqual([r['map_name'] for r in rows], ['fixture', 'second'])
        self.assertEqual([r['seed'] for r in rows], [4, 5])
        self.assertTrue(all(r['status'] == 'completed' for r in rows))
        from maexp.data.collection import load_sample
        samples = [load_sample(sorted(Path(row['run_dir']).glob('step_*.npz'))[0]) for row in rows]
        self.assertEqual([str(s['map_name']) for s in samples], ['fixture', 'second'])
        self.assertEqual([int(s['GT'][12, 12]) for s in samples], [1, 0])

    def test_literal_returns_and_partial_final_interval(self):
        from maexp.data.collection import discounted_returns
        np.testing.assert_array_equal(discounted_returns([[1., 10.], [2., 20.], [4., 40.]], .5),
                                      [[3., 30.], [4., 40.], [4., 40.]])
        np.testing.assert_array_equal(discounted_returns([[1., 10.], [2., 20.]], 0.), [[1., 10.], [2., 20.]])

    def test_return_filter_keeps_joint_context_but_masks_all_bad_targets(self):
        from maexp.runners.batch import run_batch
        self.values['collection']['min_return'] = 1.e12
        directory = run_batch(self.load())
        row = json.loads((directory / 'episodes.jsonl').read_text())
        summary = row['summary']['collection']
        self.assertEqual(summary['saved_samples'], 0)
        self.assertEqual(summary['low_return_targets'], 6)
        self.assertEqual(summary['discarded_agent_targets'], 6)

    def test_cli_collection_block_and_evaluation_mode_inference(self):
        self.values['experiment'].pop('mode')
        self.load()
        environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
        result = subprocess.run([sys.executable, '-m', 'maexp', '--config', str(self.path)],
                                env=environment, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('saved_samples', result.stdout)
        self.assertEqual(len(list((self.root / 'results').glob('collect_*/summary.json'))), 1)
        values = deepcopy(self.values)
        values.pop('collection')
        np.savez(self.root / 'cases.npz', text_set=[[[5., 5., 0., 0.], [20., 20., 0., 0.]]], test_id=[0])
        values['evaluation'] = {'testset': 'cases.npz', 'map_names': ['fixture']}
        self.assertEqual(self.load(values)['experiment']['mode'], 'evaluate')

    def test_sparse_truth_is_unknown_in_unspecified_cells_and_never_becomes_input(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        path = self.root / 'maps/maze/fixture_freespace.npy'
        free = np.load(path)
        np.save(path, free[~((free[:, 0] == 10) & (free[:, 1] == 10))])
        self.values['policy']['preprocessor']['sharing'] = 'connected'
        directory = run_batch(self.load())
        sample_path = sorted(directory.glob('episodes/*/step_*.npz'))[0]
        sample = load_sample(sample_path)
        self.assertEqual(int(sample['GT'][12, 12]), 0)
        self.assertEqual(int(sample['input'][0, 0, 17, 17]), 0)
        self.assertEqual(int(sample['GT'][17, 17]), 1)
        # Policy fusion stays connected; collection must retain independent histories.
        self.assertFalse(np.array_equal(sample['input'][0, :2], sample['input'][1, :2]))
        self.assertEqual(int(sample['input'][0, 0, 22, 22]), 0)
        self.assertEqual(int(sample['input'][1, 0, 22, 22]), 1)

    def test_collection_canvas_covers_map_independently_of_planner_workspace(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        # Vehicles and their observations fit, but unobserved map geometry does not.
        self.values['policy']['preprocessor']['shape'] = [28, 28]
        directory = run_batch(self.load())
        row = json.loads((directory / 'episodes.jsonl').read_text())
        self.assertEqual(row['status'], 'completed')
        sample = load_sample(sorted(directory.glob('episodes/*/step_*.npz'))[0])
        self.assertEqual(sample['GT'].shape, (34, 34))
        self.assertEqual(int(sample['GT'][32, 12]), 2)
        saved = yaml.safe_load((directory / 'config.resolved.yaml').read_text())
        self.assertEqual(saved['policy']['preprocessor']['shape'], [28, 28])

    def test_invalid_and_collided_targets_are_masked_without_dropping_joint_inputs(self):
        from dataclasses import replace
        from maexp.data.collection import EpisodeCollector, load_sample
        from maexp.envs.maps import PointCloudMap
        from maexp.envs.exploration import ExplorationEnv
        from maexp.policies.base import PolicyDecision
        self.values['agents'].update(count=3, initial_states=[[5., 5., 0., 0.], [10., 20., 0., 0.], [20., 5., 0., 0.]])
        self.values['environment']['max_steps'] = 1
        config = self.load()
        map_data = PointCloudMap.load(config['environment']['map_root'], 'maze', 'fixture', 1.)
        env = ExplorationEnv(map_data, config)
        observation = env.reset()
        run = self.root / 'manual_run/episodes/episode_000000'
        run.mkdir(parents=True)
        collector = EpisodeCollector(config, run, map_data,
                                     {'settings': config['collection'], 'batch_directory': run.parents[1]})
        decision = PolicyDecision('goals', np.array([[8., 8.], [15., 15.], [25., 25.]]),
                                  np.array([True, False, True]), 1, {})
        collector.before_step(observation, decision, None, np.zeros((3, 2)))
        following, rewards, done = env.step(np.zeros((3, 2)))
        following['agents'] = (*following['agents'][:2], replace(following['agents'][2], collided=True))
        collector.after_step(following, rewards, done, env.termination_reason)
        stats = collector.finish(env.coverage)
        sample = load_sample(next(run.glob('step_*.npz')))
        np.testing.assert_array_equal(sample['training_mask'], [True, False, False])
        self.assertEqual(sample['input'].shape[0], 3)
        self.assertEqual(stats['invalid_goal_targets'], 1)
        self.assertEqual(stats['collision_targets'], 1)
        self.assertEqual(stats['saved_agent_targets'], 1)

    def test_apf_and_rrt_use_the_same_collection_path(self):
        from maexp.runners.batch import run_batch
        for name in ['apf', 'rrt']:
            self.values['policy']['name'] = name
            config = self.load()
            directory = run_batch(config)
            summary = json.loads((directory / 'summary.json').read_text())
            self.assertEqual((summary['completed'], summary['failed']), (1, 0))
            self.assertGreater(summary['saved_samples'], 0)

    def test_repeated_map_shares_truth_but_resets_observation_history_and_sample_paths(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        self.values['environment']['max_steps'] = 100
        self.values['collection'].update(episodes_per_map=2, sample_every_n_steps=20, preview_samples=0)
        directory = run_batch(self.load())
        rows = [json.loads(line) for line in (directory / 'episodes.jsonl').read_text().splitlines()]
        self.assertEqual([row['status'] for row in rows], ['completed', 'completed'])
        starts = [Path(row['run_dir']) / 'step_000000.npz' for row in rows]
        self.assertNotEqual(starts[0], starts[1])
        np.testing.assert_array_equal(load_sample(starts[0])['input'], load_sample(starts[1])['input'])
        self.assertEqual(len(list(directory.glob('maps/*/GT.npz'))), 1)

    def test_three_channels_keep_own_history_and_only_communicable_neighbor_locations(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        self.values['policy']['preprocessor']['sharing'] = 'connected'
        for communication_range, neighbor_value in [(800., 1), (1., 0)]:
            self.values['environment']['communication_range'] = communication_range
            directory = run_batch(self.load())
            sample = load_sample(sorted(directory.glob('episodes/*/step_*.npz'))[0])
            channels = sample['input']
            self.assertEqual(channels.shape, (2, 3, 34, 34))
            self.assertEqual(int(channels[0, 0, 22, 22]), 0)
            self.assertEqual(int(channels[1, 0, 22, 22]), 1)
            self.assertEqual(int(channels[0, 2, 7, 7]), 2)
            self.assertEqual(int(channels[1, 2, 22, 22]), 2)
            self.assertEqual(int(channels[0, 2, 22, 22]), neighbor_value)
            self.assertEqual(int(channels[1, 2, 7, 7]), neighbor_value)
            saved_config = yaml.safe_load((directory / 'config.resolved.yaml').read_text())
            self.assertEqual(saved_config['policy']['preprocessor']['sharing'], 'connected')

    def test_truth_contains_boundary_but_does_not_fill_obstacle_interiors(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        maps = self.root / 'maps/maze'
        square = np.array([[x, y, 0.] for x in range(13, 18) for y in range(13, 18)])
        edge = (square[:, 0] == 13) | (square[:, 0] == 17) | (square[:, 1] == 13) | (square[:, 1] == 17)
        for part, points in [('obstacles', square), ('boundary', square[edge])]:
            path = maps / ('fixture_' + part + '.npy')
            np.save(path, np.concatenate([np.load(path), points]))
        path = maps / 'fixture_freespace.npy'
        free = np.load(path)
        np.save(path, free[~((free[:, 0] >= 13) & (free[:, 0] <= 17) & (free[:, 1] >= 13) & (free[:, 1] <= 17))])
        directory = run_batch(self.load())
        sample = load_sample(sorted(directory.glob('episodes/*/step_*.npz'))[0])
        self.assertEqual(int(sample['GT'][15, 17]), 2)
        self.assertEqual(int(sample['GT'][17, 17]), 0)
        self.assertEqual(int(sample['GT'][14, 17]), 1)
        self.assertEqual(np.count_nonzero(sample['GT'][16:19, 16:19]), 0)

    def test_map_size_and_canvas_metadata_include_one_meter_on_every_side(self):
        from maexp.runners.batch import run_batch
        directory = run_batch(self.load())
        map_metadata = json.loads((directory / 'metadata.json').read_text())['maps']['fixture']
        self.assertEqual(map_metadata['map_size_m'], [31., 31.])
        self.assertEqual(map_metadata['map_bounds'], [-.5, 30.5, -.5, 30.5])
        self.assertEqual(map_metadata['canvas_padding_m'], 1.)
        self.assertEqual(map_metadata['origin'], [-2., -2.])
        self.assertEqual(map_metadata['shape'], [34, 34])

    def test_rectangular_negative_coordinate_map_uses_its_own_canvas(self):
        from maexp.runners.batch import run_batch
        for path in (self.root / 'maps/maze').glob('fixture_*.npy'):
            points = np.load(path)
            points[:, 0] -= 40.
            points[:, 1] = points[:, 1] * 2. + 7.
            np.save(path, points)
        self.values['agents']['initial_states'] = [[-35., 17., 0., 0.], [-20., 47., 0., 0.]]
        self.values['policy']['preprocessor'].update(origin=[-40., 7.], shape=[31, 61])
        directory = run_batch(self.load())
        map_metadata = json.loads((directory / 'metadata.json').read_text())['maps']['fixture']
        self.assertEqual(map_metadata['map_size_m'], [31., 61.])
        self.assertEqual(map_metadata['origin'], [-42., 5.])
        self.assertEqual(map_metadata['shape'], [34, 64])
        # This stretched fixture has sparse, disconnected free rows, so it may
        # have no imitation target. Its truth export must still be complete.
        with np.load(next(directory.glob('maps/*/GT.npz')), allow_pickle=False) as archive:
            self.assertEqual(archive['GT'].shape, (34, 64))
            self.assertEqual(int(archive['GT'][2, 2]), 2)
            self.assertEqual(int(archive['GT'][7, 12]), 1)

    def test_legacy_layout_and_both_schemas_remain_readable_without_semantic_conversion(self):
        from maexp.data.collection import load_sample
        data = self.root / 'legacy/data'
        (data / 'samples').mkdir(parents=True)
        truth = np.array([[0, 1], [2, 0]], dtype=np.uint8)
        for version in (1, 2):
            values = np.stack([truth, truth]) if version == 1 else np.zeros((2, 3, 2, 2), dtype=np.uint8)
            np.savez_compressed(data / 'samples/step_000000.npz', schema_version=np.int32(version), input=values)
            np.savez_compressed(data / 'GT.npz', GT=truth, origin=[0., 0.], resolution=1.)
            (data / 'metadata.json').write_text(json.dumps({'schema_version': version, 'ground_truth': 'GT.npz'}))
            sample = load_sample(data / 'samples/step_000000.npz')
            self.assertEqual(int(sample['schema_version']), version)
            np.testing.assert_array_equal(sample['input'], values)
            np.testing.assert_array_equal(sample['GT'], truth)

    def test_compact_batch_can_be_moved_without_losing_map_truth(self):
        from maexp.runners.batch import run_batch
        from maexp.data.collection import load_sample
        directory = run_batch(self.load())
        original = sorted(directory.glob('episodes/*/step_*.npz'))[0]
        expected = load_sample(original)
        moved = self.root / 'moved_batch'
        directory.rename(moved)
        actual = load_sample(moved / original.relative_to(directory))
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])

    def test_fractional_canvas_uses_saved_geometry_for_history_truth_dynamic_and_positions(self):
        from cloud_helpers import cloud_batch
        from maexp.data.collection import EpisodeCollector, load_sample
        from maexp.envs.maps import PointCloudMap
        from maexp.policies.base import PolicyDecision
        grid = np.array([[x / 10., y / 10., 0.] for x in range(101) for y in range(101)])
        edge = (grid[:, 0] == 0) | (grid[:, 0] == 10) | (grid[:, 1] == 0) | (grid[:, 1] == 10)
        for part, points in [('freespace', grid[~edge]), ('obstacles', grid[edge]), ('boundary', grid[edge])]:
            np.save(self.root / 'maps/maze' / ('fixture_' + part + '.npy'), points)
        self.values['environment']['map_resolution'] = .1
        self.values['policy']['preprocessor'].update(resolution=.1, shape=[101, 101])
        config = self.load()
        map_data = PointCloudMap.load(config['environment']['map_root'], 'maze', 'fixture', .1)
        run = self.root / 'fractional/episodes/episode_000000'
        run.mkdir(parents=True)
        collector = EpisodeCollector(config, run, map_data,
                                     {'settings': config['collection'], 'batch_directory': run.parents[1]})
        observation = cloud_batch([[[1., 1.], [1.5, 1.5], [2., 2.]], [[5., 5.]]],
                                  obstacle_sets=[[[0., 1.]], []], dynamic_sets=[[[1.5, 1.]], []],
                                  positions=[[1., 1., 0., 0.], [5., 5., 0., 0.]], links=[[0, 1], [1, 0]])
        decision = PolicyDecision('goals', np.array([[2., 2.], [6., 6.]]), np.ones(2, dtype=bool), 1, {})
        collector.before_step(observation, decision, None, np.zeros((2, 2)))
        following = dict(observation, step=1, timestamp=.1)
        collector.after_step(following, np.zeros(2), True, 'max_steps')
        collector.finish(1.)
        sample = load_sample(next(run.glob('step_*.npz')))
        # Saved origin is about -1.10000002384; float64 floor gives these cells.
        for index in [21, 26, 31]:
            self.assertEqual(int(sample['input'][0, 0, index, index]), 1)
            self.assertEqual(int(sample['GT'][index, index]), 1)
        self.assertEqual(int(sample['input'][0, 1, 11, 21]), 1)
        self.assertEqual(int(sample['GT'][11, 21]), 2)
        self.assertNotIn('dynamic', sample)
        self.assertEqual(int(sample['input'][0, 2, 21, 21]), 2)
        self.assertEqual(int(sample['input'][0, 2, 61, 61]), 1)


if __name__ == '__main__':
    unittest.main()
